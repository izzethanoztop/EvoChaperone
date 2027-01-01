"""Verified client for the local ``nimcode science`` CLI (NVIDIA NIM BioNeMo).

Design rules
------------
* Every request body is canonicalised and keyed by its SHA256; responses are
  cached under ``<NIM_CACHE_DIR>/<tool>/<sha>.json`` so a rerun
  never spends an API call on an identical request.
* The CLI is invoked directly through ``node nimcode.js`` (no shell), so JSON
  paths are never re-quoted.
* Transient failures (HTTP 429/5xx, timeouts, connection errors) are retried
  with exponential backoff. Schema errors (HTTP 4xx) fail fast.
* Responses are validated before they are cached: Boltz-2 coordinates must be
  finite, MolMIM/GenMol SMILES must parse with RDKit and at least one valid
  molecule must remain, ProteinMPNN scores must be finite, MSA must contain a
  query row.
* Every call (including cache hits) is appended to
  ``data/manifests/nim_calls.jsonl`` with the request hash, response hash and
  status. API keys never enter this log.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from evochaperone.config import MANIFEST_DIR, NIM_CACHE_DIR, NIMCODE_JS as CONFIG_NIMCODE_JS

NIM_CACHE = NIM_CACHE_DIR
NIM_LOG = MANIFEST_DIR / "nim_calls.jsonl"
NIMCODE_JS = CONFIG_NIMCODE_JS
NODE = shutil.which("node") or "node"

TRANSIENT_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
SUPPORTED = {
    "boltz2",
    "diffdock",
    "msa",
    "proteinmpnn",
    "molmim",
    "genmol",
    "evo2",
    "evo2forward",
    "openfold2",
    "openfold3",
    "rfdiffusion",
    "rfd4",
}


def is_hosted_allowed(allow_hosted: bool = False) -> bool:
    """Return True only when hosted dispatch is explicitly authorized for public data."""
    return bool(allow_hosted) or os.environ.get("NIMCODE_ALLOW_HOSTED") == "1"


class NimError(RuntimeError):
    """Raised when a NIM call fails or its response fails validation."""


@dataclass
class NimResult:
    tool: str
    request_sha256: str
    response: dict[str, Any]
    cache_hit: bool
    attempts: int
    elapsed_ms: int
    response_sha256: str = ""
    warnings: list[str] = field(default_factory=list)
    path: Path | None = None


def canonical_json(body: dict[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_key(tool: str, body: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(tool.encode())
    h.update(b"\0")
    h.update(canonical_json(body).encode())
    return h.hexdigest()


_LOG_LOCK = threading.Lock()
_KEY_PATTERN = re.compile(r"nvapi-[A-Za-z0-9_\-]+")
_TOOL_DEFAULT_POLL: dict[str, tuple[int, int, int]] = {
    # (timeout_s, poll_s, retries)
    "boltz2": (450, 300, 3),
    "diffdock": (450, 300, 3),
    "openfold2": (180, 120, 2),
    "openfold3": (180, 120, 2),
    "msa": (300, 180, 3),
    "rfd4": (300, 180, 3),
    "rfdiffusion": (300, 180, 3),
}


def _redact_secrets(text: str) -> str:
    return _KEY_PATTERN.sub("<REDACTED_KEY>", str(text or ""))


def _load_nimcode_pool_keys() -> list[str]:
    """Read enabled NimCode pool keys in-memory only; never log or persist values."""
    app = os.environ.get("APPDATA")
    candidates = []
    if os.environ.get("NIMCODE_ROOT"):
        candidates.append(Path(os.environ["NIMCODE_ROOT"]) / "data" / "keys.json")
    if app:
        candidates.append(Path(app) / "NimCode" / "data" / "keys.json")
    candidates.append(Path.home() / "AppData" / "Roaming" / "NimCode" / "data" / "keys.json")
    for kp in candidates:
        if not kp.exists():
            continue
        try:
            data = json.loads(kp.read_text(encoding="utf-8"))
            pools = data.get("pools") if isinstance(data, dict) else None
            arr = (pools.get("nim") if isinstance(pools, dict) else None) or data.get("keys") or []
            out = [
                str(k["value"]).strip()
                for k in arr
                if isinstance(k, dict)
                and k.get("enabled", True) is not False
                and not k.get("invalid")
                and str(k.get("value", "")).strip()
            ]
            if out:
                return out
        except Exception:
            continue
    return []


def pool_status() -> dict[str, Any]:
    """Return safe key-pool metadata (count only; never exposes key values or prefixes)."""
    keys = _load_nimcode_pool_keys()
    return {
        "key_pool_available": len(keys) > 0,
        "n_active_keys": len(keys),
        "nimcode_cli_present": bool(NIMCODE_JS is not None and Path(NIMCODE_JS).exists()),
        "hosted_env_enabled": os.environ.get("NIMCODE_ALLOW_HOSTED") == "1",
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    with _LOG_LOCK:
        try:
            tmp.write_text(text, encoding="utf-8")
            for attempt in range(6):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 5:
                        if path.exists():
                            return
                        raise
                    time.sleep(0.05)
        finally:
            tmp.unlink(missing_ok=True)


def _log(entry: dict[str, Any]) -> None:
    safe_entry = json.loads(_redact_secrets(json.dumps(entry, sort_keys=True)))
    with _LOG_LOCK:
        NIM_LOG.parent.mkdir(parents=True, exist_ok=True)
        with NIM_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(safe_entry, sort_keys=True) + "\n")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


# ---------------------------------------------------------------------------
# Response validators
# ---------------------------------------------------------------------------
def _validate_boltz2(resp: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    from Bio.PDB import MMCIFParser
    import io
    import numpy as np

    structures = resp.get("structures")
    if not structures:
        raise NimError("Boltz-2 response has no structures")
    warnings: list[str] = []
    parser = MMCIFParser(QUIET=True)
    for idx, item in enumerate(structures):
        cif = item.get("structure") if isinstance(item, dict) else item
        if not isinstance(cif, str) or "_atom_site" not in cif:
            raise NimError(f"Boltz-2 structure {idx} is not mmCIF text")
        st = parser.get_structure(f"s{idx}", io.StringIO(cif))
        coords = np.array([a.get_coord() for a in st.get_atoms()], dtype=float)
        if coords.size == 0 or not np.isfinite(coords).all():
            raise NimError(f"Boltz-2 structure {idx} has non-finite coordinates")
        n_chains = len(list(st[0].get_chains()))
        if n_chains == 0:
            raise NimError(f"Boltz-2 structure {idx} has no chains")
    for key in ("iptm_scores", "ptm_scores", "complex_plddt_scores"):
        vals = resp.get(key) or []
        for v in vals:
            if not _finite(v):
                raise NimError(f"Boltz-2 {key} contains a non-finite value")
    aff = resp.get("affinities") or {}
    if aff:
        seen_finite = False

        def _check_aff(obj: Any, key: str = "") -> bool:
            nonlocal seen_finite
            if isinstance(obj, dict):
                return all(_check_aff(val, str(k)) for k, val in obj.items())
            if isinstance(obj, list):
                return all(_check_aff(val, key) for val in obj)
            if obj is None and "embedding" in key.lower():
                return True
            ok = _finite(obj)
            if ok:
                seen_finite = True
            return ok

        if not _check_aff(aff) or not seen_finite:
            raise NimError("Boltz-2 affinities contain non-finite values")
    return resp, warnings


_SMILES_OK = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$:/\\.%]+$")


def _smiles_valid(smiles: str) -> bool:
    if not isinstance(smiles, str) or not smiles or not _SMILES_OK.match(smiles):
        return False
    try:
        from rdkit import Chem
        return Chem.MolFromSmiles(smiles) is not None
    except Exception:
        return False


def _filter_smiles(resp: dict[str, Any], key: str) -> tuple[dict[str, Any], list[str]]:
    mols = resp.get("molecules")
    if isinstance(mols, str):
        try:
            mols = json.loads(mols)
        except json.JSONDecodeError as exc:
            raise NimError(f"molecule payload is not valid JSON: {exc}") from exc
    if not isinstance(mols, list) or not mols:
        raise NimError("molecule response has no molecules")
    good, bad = [], 0
    for m in mols:
        smi = m.get(key) if isinstance(m, dict) else None
        if _smiles_valid(smi):
            good.append(m)
        else:
            bad += 1
    if not good:
        raise NimError("no generated molecule has a valid SMILES")
    out = dict(resp)
    out["molecules"] = good
    warnings = [f"{bad} invalid SMILES dropped"] if bad else []
    return out, warnings


def _validate_proteinmpnn(resp: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(resp.get("mfasta"), str) or not resp["mfasta"].strip():
        raise NimError("ProteinMPNN response has no mfasta")
    scores = resp.get("scores") or []
    if not scores or not all(_finite(s) for s in scores):
        raise NimError("ProteinMPNN scores are missing or non-finite")
    return resp, []


def _validate_msa(resp: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    aln = resp.get("alignments")
    if not isinstance(aln, dict) or not aln:
        raise NimError("MSA response has no alignments")
    text = json.dumps(aln)
    if ">Query" not in text and "query" not in text.lower():
        raise NimError("MSA response has no query row")
    return resp, []


def _validate_structure_text(text: str, label: str) -> None:
    from Bio.PDB import MMCIFParser, PDBParser
    import numpy as np

    if not isinstance(text, str) or not text.strip():
        raise NimError(f"{label} structure payload is empty")
    if "_atom_site" in text:
        st = MMCIFParser(QUIET=True).get_structure(label, io.StringIO(text))
    elif "ATOM" in text or "HETATM" in text:
        st = PDBParser(QUIET=True).get_structure(label, io.StringIO(text))
    else:
        raise NimError(f"{label} structure is neither PDB nor mmCIF text")
    coords = np.array([a.get_coord() for a in st.get_atoms()], dtype=float)
    if coords.size == 0 or not np.isfinite(coords).all():
        raise NimError(f"{label} structure has missing or non-finite coordinates")
    if len(list(st[0].get_chains())) == 0:
        raise NimError(f"{label} structure has no chains")


def _extract_structure_texts(resp: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("output_pdb", "pdb", "structure", "predicted_structure", "cif", "mmcif"):
        val = resp.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
        elif isinstance(val, dict):
            for nested_k in ("content", "cif", "mmcif", "pdb", "structure"):
                nv = val.get(nested_k)
                if isinstance(nv, str) and nv.strip():
                    texts.append(nv)
    for list_key in ("structures", "structures_with_scores", "outputs", "predictions", "designs"):
        items = resp.get(list_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str) and item.strip():
                    texts.append(item)
                elif isinstance(item, dict):
                    for sk in ("structure", "pdb", "output_pdb", "cif", "mmcif", "structure_text", "content"):
                        sv = item.get(sk)
                        if isinstance(sv, str) and sv.strip():
                            texts.append(sv)
                        elif isinstance(sv, dict):
                            for nested_k in ("content", "cif", "mmcif", "pdb", "structure"):
                                nv = sv.get(nested_k)
                                if isinstance(nv, str) and nv.strip():
                                    texts.append(nv)
    if not texts and isinstance(resp.get("raw_text"), str):
        raw = resp["raw_text"]
        if "_atom_site" in raw or "ATOM  " in raw:
            texts.append(raw)
    return texts


def _validate_openfold(resp: dict[str, Any], label: str) -> tuple[dict[str, Any], list[str]]:
    texts = _extract_structure_texts(resp)
    if not texts:
        raise NimError(f"{label} response contains no PDB/mmCIF structures")
    for idx, txt in enumerate(texts):
        _validate_structure_text(txt, f"{label}[{idx}]")
    for key in ("plddt", "ptm", "iptm", "complex_plddt_scores", "iptm_scores", "ptm_scores"):
        val = resp.get(key)
        if isinstance(val, list):
            for x in val:
                if x is not None and not _finite(x):
                    raise NimError(f"{label} {key} contains non-finite value")
        elif val is not None and not _finite(val):
            raise NimError(f"{label} {key} contains non-finite value")
    return resp, []


def _validate_rfdiffusion(resp: dict[str, Any], label: str) -> tuple[dict[str, Any], list[str]]:
    texts = _extract_structure_texts(resp)
    if not texts:
        raise NimError(f"{label} response contains no designed PDB/mmCIF structure")
    for idx, txt in enumerate(texts):
        _validate_structure_text(txt, f"{label}[{idx}]")
    return resp, []


def _validate_diffdock(resp: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    import numpy as np

    lig_pos = resp.get("ligand_positions") or resp.get("poses") or resp.get("sdf")
    if isinstance(lig_pos, str):
        lig_list = [lig_pos]
    elif isinstance(lig_pos, list):
        lig_list = [x if isinstance(x, str) else json.dumps(x) for x in lig_pos]
    else:
        lig_list = []
    if not lig_list:
        raise NimError("DiffDock response contains no ligand_positions / poses")
    for conf_key in ("position_confidence", "confidence", "confidences"):
        cvals = resp.get(conf_key)
        if isinstance(cvals, list) and not all(_finite(x) for x in cvals):
            raise NimError(f"DiffDock {conf_key} contains non-finite values")
    try:
        from rdkit import Chem
        valid = 0
        for block in lig_list:
            mol = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
            if mol is not None and mol.GetNumConformers() > 0:
                pos = mol.GetConformer().GetPositions()
                if np.isfinite(pos).all():
                    valid += 1
        if valid == 0 and any("V2000" in b or "V3000" in b or "M  END" in b for b in lig_list):
            raise NimError("DiffDock SDF block has invalid/non-finite 3D coordinates")
    except ImportError:
        pass
    return resp, []


def _validate_evo2(resp: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    probs = resp.get("sampled_probs") or []
    if probs and not all(_finite(p) for p in probs):
        raise NimError("Evo2 sampled_probs contain non-finite values")
    return resp, []


def _validate_evo2forward(resp: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    import numpy as np

    npz_b64 = resp.get("data") or resp.get("npz_base64")
    if isinstance(npz_b64, str) and npz_b64.strip():
        try:
            raw_bytes = base64.b64decode(npz_b64, validate=False)
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
                keys = list(npz.files)
                if not keys:
                    raise NimError("Evo2-forward NPZ archive has no arrays")
                for k in keys:
                    arr = np.asarray(npz[k])
                    if np.issubdtype(arr.dtype, np.number) and not np.isfinite(arr).all():
                        raise NimError(f"Evo2-forward array {k} has non-finite values")
                return resp, []
        except NimError:
            raise
        except Exception as exc:
            raise NimError(f"Evo2-forward base64 NPZ decode failed: {exc}") from exc
    if resp.get("format") == "npz" and isinstance(resp.get("keys"), list) and resp["keys"]:
        return resp, []
    if isinstance(resp.get("layers"), dict) and resp["layers"]:
        return resp, []
    raise NimError("Evo2-forward response has no valid NPZ payload or layer activations")


VALIDATORS: dict[str, Callable[[dict[str, Any]], tuple[dict[str, Any], list[str]]]] = {
    "boltz2": _validate_boltz2,
    "diffdock": _validate_diffdock,
    "proteinmpnn": _validate_proteinmpnn,
    "molmim": lambda r: _filter_smiles(r, "sample"),
    "genmol": lambda r: _filter_smiles(r, "smiles"),
    "msa": _validate_msa,
    "evo2": _validate_evo2,
    "evo2forward": _validate_evo2forward,
    "openfold2": lambda r: _validate_openfold(r, "OpenFold2"),
    "openfold3": lambda r: _validate_openfold(r, "OpenFold3"),
    "rfdiffusion": lambda r: _validate_rfdiffusion(r, "RFdiffusion"),
    "rfd4": lambda r: _validate_rfdiffusion(r, "RFD4"),
}


# ---------------------------------------------------------------------------
# CLI invocation
# ---------------------------------------------------------------------------
def _run_cli(
    tool: str,
    request_path: Path,
    out_path: Path,
    timeout_s: int,
    poll_s: int,
    *,
    allow_hosted: bool = False,
    key_slot: int | None = None,
) -> tuple[int, str]:
    if not is_hosted_allowed(allow_hosted):
        raise NimError(
            "Hosted NVIDIA NIM dispatch refused: pass allow_hosted=True (--allow-hosted) "
            "or set NIMCODE_ALLOW_HOSTED=1 after confirming sequences are public."
        )
    if NIMCODE_JS is None or not Path(NIMCODE_JS).exists():
        raise NimError(
            "nimcode CLI not found; set NIMCODE_JS or place nimcode on PATH"
        )
    cmd = [
        NODE,
        str(NIMCODE_JS),
        "science",
        tool,
        "--input",
        str(request_path),
        "--out",
        str(out_path),
        "--timeout",
        str(timeout_s * 1000),
        "--poll",
        str(poll_s),
        "--allow-hosted",
    ]
    pool = _load_nimcode_pool_keys() if key_slot is not None else []
    tmp_root_ctx = tempfile.TemporaryDirectory() if pool else None
    try:
        env = dict(os.environ)
        env["NIMCODE_NO_START"] = "1"
        if pool and tmp_root_ctx is not None:
            env["NIMCODE_ROOT"] = tmp_root_ctx.name
            env["NVIDIA_API_KEY"] = pool[int(key_slot) % len(pool)]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s + 120,
                encoding="utf-8",
                errors="replace",
            )
        except TypeError:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s + 120,
                encoding="utf-8",
                errors="replace",
            )
    except subprocess.TimeoutExpired as exc:
        raise NimError(f"CLI timeout after {timeout_s + 120}s") from exc
    finally:
        if tmp_root_ctx is not None:
            tmp_root_ctx.cleanup()
    return proc.returncode, _redact_secrets((proc.stdout or "") + (proc.stderr or ""))


def _decode_raw_output(tool: str, tmp_out: Path, resp_path: Path) -> tuple[dict[str, Any], str]:
    raw_bytes = tmp_out.read_bytes()
    if raw_bytes.startswith(b"PK\x03\x04"):
        import numpy as np

        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
            keys = list(npz.files)
            shapes = {k: list(npz[k].shape) for k in keys}
            for k in keys:
                arr = np.asarray(npz[k])
                if np.issubdtype(arr.dtype, np.number) and not np.isfinite(arr).all():
                    raise NimError(f"{tool} NPZ array {k} has non-finite values")
        npz_path = resp_path.with_suffix(".npz")
        npz_path.write_bytes(raw_bytes)
        resp = {
            "format": "npz",
            "npz_file": npz_path.name,
            "keys": keys,
            "shapes": shapes,
        }
        return resp, canonical_json(resp)
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            parsed = {"data": parsed}
        return parsed, raw_text
    except json.JSONDecodeError as exc:
        if "_atom_site" in raw_text or "ATOM  " in raw_text:
            wrapped = {"raw_text": raw_text}
            return wrapped, canonical_json(wrapped)
        raise exc


def _http_status(message: str) -> int | None:
    m = re.search(r"HTTP\s+(\d{3})", message)
    return int(m.group(1)) if m else None


def call(
    tool: str,
    body: dict[str, Any],
    *,
    timeout_s: int | None = None,
    poll_s: int | None = None,
    retries: int | None = None,
    backoff_s: float = 4.0,
    use_cache: bool = True,
    validate: bool = True,
    allow_hosted: bool = False,
    key_slot_start: int | None = None,
) -> NimResult:
    """Call a NIM tool with explicit hosted consent, SHA-256 atomic caching, retries and validation."""
    if tool not in SUPPORTED:
        raise ValueError(f"unsupported NIM tool: {tool}")
    def_t, def_p, def_r = _TOOL_DEFAULT_POLL.get(tool, (450, 300, 3))
    eff_timeout = int(timeout_s) if timeout_s is not None else def_t
    eff_poll = int(poll_s) if poll_s is not None else def_p
    eff_retries = int(retries) if retries is not None else def_r

    tool_dir = NIM_CACHE / tool
    tool_dir.mkdir(parents=True, exist_ok=True)
    key = request_key(tool, body)
    resp_path = tool_dir / f"{key}.json"
    req_path = tool_dir / f"{key}.request.json"
    started = time.time()

    if use_cache and resp_path.exists():
        raw = resp_path.read_text(encoding="utf-8")
        resp = json.loads(raw)
        if validate:
            resp, warnings = VALIDATORS[tool](resp)
        else:
            warnings = []
        out = NimResult(tool, key, resp, True, 0, 0,
                        hashlib.sha256(raw.encode()).hexdigest(), warnings, resp_path)
        _log({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "tool": tool, "request_sha256": key, "cache_hit": True,
              "status": "ok", "response_sha256": out.response_sha256,
              "elapsed_ms": 0, "warnings": warnings})
        return out

    if not is_hosted_allowed(allow_hosted):
        raise NimError(
            f"Refusing uncached hosted NIM call for '{tool}' without allow_hosted=True "
            "(or NIMCODE_ALLOW_HOSTED=1). Confirm public sequences before enabling hosted dispatch."
        )

    _atomic_write_text(req_path, json.dumps(body, indent=2, ensure_ascii=False))
    last_err = ""
    pool_n = len(_load_nimcode_pool_keys())
    base_slot = key_slot_start if key_slot_start is not None else (int(key[:8], 16) % pool_n if pool_n else None)
    for attempt in range(1, eff_retries + 1):
        slot = ((base_slot + attempt - 1) % pool_n) if (pool_n and base_slot is not None) else None
        tmp_out = tool_dir / f"{key}.{os.getpid()}.{threading.get_ident()}.partial"
        tmp_out.unlink(missing_ok=True)
        try:
            code, message = _run_cli(
                tool,
                req_path,
                tmp_out,
                eff_timeout,
                eff_poll,
                allow_hosted=is_hosted_allowed(allow_hosted),
                key_slot=slot,
            )
        except TypeError:
            try:
                code, message = _run_cli(
                    tool,
                    req_path,
                    tmp_out,
                    eff_timeout,
                    eff_poll,
                    allow_hosted=is_hosted_allowed(allow_hosted),
                )
            except TypeError:
                code, message = _run_cli(tool, req_path, tmp_out, eff_timeout, eff_poll)
        if code == 0 and tmp_out.exists():
            try:
                resp, raw_text = _decode_raw_output(tool, tmp_out, resp_path)
            except json.JSONDecodeError as exc:
                last_err = f"invalid JSON: {exc}"
                tmp_out.unlink(missing_ok=True)
            else:
                warnings: list[str] = []
                if validate:
                    try:
                        resp, warnings = VALIDATORS[tool](resp)
                    except NimError:
                        tmp_out.unlink(missing_ok=True)
                        raise
                payload_txt = canonical_json(resp) if raw_text != json.dumps(resp) else raw_text
                _atomic_write_text(resp_path, payload_txt)
                tmp_out.unlink(missing_ok=True)
                elapsed = int((time.time() - started) * 1000)
                raw_bytes = resp_path.read_bytes()
                out = NimResult(tool, key, resp, False, attempt, elapsed,
                                hashlib.sha256(raw_bytes).hexdigest(), warnings,
                                resp_path)
                _log({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "tool": tool, "request_sha256": key, "cache_hit": False,
                      "status": "ok", "attempts": attempt,
                      "response_sha256": out.response_sha256,
                      "bytes": len(raw_bytes), "elapsed_ms": elapsed,
                      "warnings": warnings})
                return out
        else:
            last_err = _redact_secrets(message.strip()[-1200:])
            tmp_out.unlink(missing_ok=True)
        status = _http_status(last_err)
        transient = status is None or status in TRANSIENT_CODES
        if not transient or attempt == eff_retries:
            _log({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "tool": tool, "request_sha256": key, "cache_hit": False,
                  "status": "error", "attempts": attempt,
                  "http_status": status, "error": last_err[-500:]})
            raise NimError(f"{tool} failed after {attempt} attempt(s): {last_err}")
        time.sleep(backoff_s * (2 ** (attempt - 1)))
    raise NimError(f"{tool} failed: {last_err}")


def call_batch(
    tool: str,
    bodies: Sequence[dict[str, Any]],
    *,
    allow_hosted: bool = False,
    max_workers: int = 5,
    timeout_s: int | None = None,
    poll_s: int | None = None,
    retries: int | None = None,
    backoff_s: float = 2.0,
    use_cache: bool = True,
    validate: bool = True,
    fail_fast: bool = False,
) -> list[NimResult | NimError]:
    """Execute a batch of NIM requests in parallel across the NimCode key pool with SHA-256 caching.

    Returns results in the exact input order; if ``fail_fast=False`` (default), individual
    failures are returned as ``NimError`` instances rather than aborting the batch.
    """
    if tool not in SUPPORTED:
        raise ValueError(f"unsupported NIM tool: {tool}")
    if not bodies:
        return []
    workers = max(1, min(int(max_workers), len(bodies)))
    results: list[NimResult | NimError | None] = [None] * len(bodies)

    def _exec(idx: int, body: dict[str, Any]) -> tuple[int, NimResult | NimError]:
        try:
            res = call(
                tool,
                body,
                timeout_s=timeout_s,
                poll_s=poll_s,
                retries=retries,
                backoff_s=backoff_s,
                use_cache=use_cache,
                validate=validate,
                allow_hosted=allow_hosted,
                key_slot_start=idx,
            )
            return idx, res
        except NimError as exc:
            if fail_fast:
                raise
            return idx, exc

    if workers == 1:
        for i, b in enumerate(bodies):
            _, out = _exec(i, b)
            results[i] = out
        return results  # type: ignore[return-value]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_exec, i, b) for i, b in enumerate(bodies)]
        for fut in as_completed(futs):
            idx, out = fut.result()
            results[idx] = out
    return results  # type: ignore[return-value]
