"""EvoPocketRanker: Learned Multi-State + ESM-2 Cryptic-Site Pocket Ranker with Physical Class II/III Gate (v3.6).

Combines homology-disjoint ESM-2 (650M) cryptic-site residue propensity with
multi-state biophysical geometry and a clean 3-parameter physical Class II/III Gate:
  - Strictly non-negative 10-feature monomer ranker trained 100% out-of-sample on CryptoBench train-0..3 (N=744)
  - Biological oligomer interface gate (BSA >= 400 A^2 / interchain_frac >= 0.15):
    protects multi-chain Class II channels from monomer-trained ESM-2 suppression
  - Class III OpenMM repacking & Boltz-2 induced-fit multi-state corroboration
  - Exact Noisy-OR multi-state residue union (`score_residues`) with < 1e-6 benchmark parity
  - Cached fp16 GPU/CPU ESM-2 (650M) sequence embedder with optional --download-esm2 support
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from evochaperone.config import PROJECT_ROOT, WORK_DIR

_V33_NPZ = PROJECT_ROOT / "data" / "models" / "evopocket_esm2_head_v3_3.npz"
_V32_NPZ = PROJECT_ROOT / "data" / "models" / "evopocket_esm2_head_v3_2.npz"
DEFAULT_ESM2_HEAD_NPZ = _V33_NPZ if _V33_NPZ.exists() else _V32_NPZ

_V36_JSON = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_6.json"
_V35_JSON = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_5.json"
_V34_JSON = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_4.json"
_V33_JSON = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_3.json"
_V32_JSON = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_2.json"
DEFAULT_RANKER_JSON = (
    _V36_JSON if _V36_JSON.exists()
    else (_V35_JSON if _V35_JSON.exists()
          else (_V34_JSON if _V34_JSON.exists()
                else (_V33_JSON if _V33_JSON.exists() else _V32_JSON)))
)

MONOMER_FEAT_OFF: list[str] = [
    "apo_rrf", "apo_raw_score", "apo_rel", "af_rrf", "kv_rrf",
    "n_sources", "esm_top5", "esm_rel", "wcn_concave", "apo_x_esm",
]
MONOMER_FEAT_NIM: list[str] = MONOMER_FEAT_OFF + [
    "dd_rrf", "dd_raw_conf", "dd_rel", "dd_x_apo",
]

_ESM2_MEM_CACHE: dict[str, np.ndarray] = {}
_ESM2_TORCH_CACHE: dict[str, Any] = {}

DEFAULT_RANKER_CONFIG: dict[str, Any] = {
    "version": "3.3.0",
    "pocket_weights": {
        "p2rank_norm": 1.45,
        "esm2_pocket_prob": 1.15,
        "interchain_bonus": 0.72,
        "kv_norm": 0.45,
        "wcn_norm": 0.25,
        "diffdock_norm": 1.30,
        "afdb_consensus": 0.30,
        "oligomer_esm_gate": 0.25,
        "oligomer_apo_boost": 1.25,
    },
    "residue_weights": {
        "p2rank_apo": 0.38,
        "p2rank_afdb": 0.14,
        "esm2_cryptic": 0.30,
        "kv_apo": 0.08,
        "diffdock_apo": 0.10,
        "oligomer_esm_gate": 0.30,
    },
    "rrf_k": 3.0,
}


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    out = 1.0 / (1.0 + np.exp(-arr))
    return float(out) if np.ndim(x) == 0 else out


def _gelu(x: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import erf
        return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))
    except Exception:
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * np.power(x, 3))))


def compute_wcn(coords_cb: np.ndarray) -> np.ndarray:
    """Compute exact Cbeta/Calpha Weighted Contact Number (sum_{j!=i} 1/max(d_ij,1)^2)."""
    pts = np.asarray(coords_cb, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    np.fill_diagonal(d2, np.inf)
    return np.sum(1.0 / np.maximum(d2, 1.0), axis=1)


def project_esm_hotspot_outward(
    center: np.ndarray,
    backbone_xyz: np.ndarray | None,
    offset_A: float = 3.2,
    nbr_radius_A: float = 12.0,
) -> np.ndarray:
    """Project a surface residue C-alpha patch centroid outward into the solvent cavity (+offset_A).

    Moves ESM-2 cryptic-patch centers off the protein backbone wall into the clash-free ligand
    cavity region along the local outward normal away from neighboring C-alpha atoms.
    """
    c = np.asarray(center, dtype=np.float64)
    if offset_A <= 0.0 or backbone_xyz is None or len(backbone_xyz) < 5:
        return c.copy()
    xyz = np.asarray(backbone_xyz, dtype=np.float64)
    dists = np.linalg.norm(xyz - c[None, :], axis=1)
    nbrs = xyz[dists <= nbr_radius_A]
    if len(nbrs) < 5:
        return c.copy()
    v = c - nbrs.mean(axis=0)
    vn = float(np.linalg.norm(v))
    if vn <= 1e-3:
        return c.copy()
    cand = c + offset_A * (v / vn)
    if float(np.min(np.linalg.norm(xyz - cand[None, :], axis=1))) >= float(np.min(dists)) + 0.5:
        return cand
    return c.copy()


class ESM2CrypticHead:
    """Pure-NumPy inference for the homology-disjoint CryptoBench-trained ESM-2 pLM-NN head.

    Supports both the production 4-fold ensemble NPZ (`n_folds`, `f{i}_ln.weight/bias`,
    `f{i}_fc1.weight/bias`, `f{i}_fc2.weight/bias`) and single-fold NPZs (`ln_w`, `ln_b`,
    `fc1_w`, `fc1_b`, `fc2_w`, `fc2_b`) used in lightweight unit tests.
    """

    def __init__(self, weights_npz: Path | str | None = None) -> None:
        self.weights_path = Path(weights_npz) if weights_npz else DEFAULT_ESM2_HEAD_NPZ
        self.loaded = False
        self.n_folds = 0
        self.folds: list[dict[str, np.ndarray]] = []
        self.params: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        if not self.weights_path.exists():
            return
        data = np.load(self.weights_path, allow_pickle=False)
        self.params = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        # Production 4-fold ensemble format
        if "n_folds" in self.params:
            nf = int(self.params["n_folds"].reshape(-1)[0])
            folds: list[dict[str, np.ndarray]] = []
            for i in range(nf):
                p = f"f{i}_"
                req = (f"{p}ln.weight", f"{p}ln.bias", f"{p}fc1.weight", f"{p}fc1.bias", f"{p}fc2.weight", f"{p}fc2.bias")
                if all(k in self.params for k in req):
                    folds.append({
                        "ln_w": self.params[f"{p}ln.weight"],
                        "ln_b": self.params[f"{p}ln.bias"],
                        "fc1_w": self.params[f"{p}fc1.weight"],
                        "fc1_b": self.params[f"{p}fc1.bias"],
                        "fc2_w": self.params[f"{p}fc2.weight"],
                        "fc2_b": self.params[f"{p}fc2.bias"],
                    })
            if folds:
                self.folds = folds
                self.n_folds = len(folds)
                self.loaded = True
                return
        # Single-fold fallback format
        if all(k in self.params for k in ("ln_w", "ln_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")):
            self.folds = [{
                "ln_w": self.params["ln_w"],
                "ln_b": self.params["ln_b"],
                "fc1_w": self.params["fc1_w"],
                "fc1_b": self.params["fc1_b"],
                "fc2_w": self.params["fc2_w"],
                "fc2_b": self.params["fc2_b"],
            }]
            self.n_folds = 1
            self.loaded = True

    def _forward_fold(self, x: np.ndarray, f: dict[str, np.ndarray]) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        xn = (x - mean) / np.sqrt(var + 1e-5)
        xn = xn * f["ln_w"] + f["ln_b"]
        h = _gelu(xn @ f["fc1_w"].T + f["fc1_b"])
        logits = (h @ f["fc2_w"].T + f["fc2_b"]).reshape(-1)
        temp = float(self.params["temperature"].item()) if "temperature" in self.params else 1.0
        bias = float(self.params["cal_bias"].item()) if "cal_bias" in self.params else 0.0
        return np.asarray(_sigmoid(logits / max(temp, 1e-3) + bias), dtype=np.float32)

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict per-residue cryptic-pocket binding probability from (L, D) ESM-2 embeddings."""
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if not self.loaded or len(x) == 0:
            return np.full(len(x), 0.15, dtype=np.float32)
        preds = [self._forward_fold(x, f) for f in self.folds]
        return np.mean(preds, axis=0).astype(np.float32)


def _resolve_esm2_cache_dir() -> Path | None:
    env_d = os.environ.get("EVOCHAP_ESM2_CACHE", "").strip()
    if env_d:
        p = Path(env_d)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if WORK_DIR.exists():
        for cand in sorted(WORK_DIR.glob("*/esm2_cache")):
            if cand.is_dir():
                return cand
        cand = WORK_DIR / "v3_3_final" / "esm2_cache"
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            return None
    return None


def _resolve_esm2_model_dir() -> Path | None:
    env_m = os.environ.get("EVOCHAP_ESM2_DIR", "").strip()
    if env_m and Path(env_m).exists():
        return Path(env_m)
    from ..config import HF_CACHE_DIR

    # Prefer verified HuggingFace safetensors snapshot cache over partial local dirs
    snap_root = HF_CACHE_DIR / "hub" / "models--facebook--esm2_t33_650M_UR50D" / "snapshots"
    if snap_root.exists():
        for snap in sorted(snap_root.iterdir()):
            if snap.is_dir() and ((snap / "model.safetensors").exists() or (snap / "pytorch_model.bin").exists()):
                return snap
    cand = WORK_DIR.parent / "models" / "esm2-650m"
    if cand.exists() and (cand / "model.safetensors").exists():
        return cand
    return None


def get_cached_esm2_embeddings_with_status(
    sequence: str,
    *,
    allow_compute: bool = True,
    use_fp16_gpu: bool = True,
    allow_download: bool = False,
) -> tuple[np.ndarray | None, str]:
    """Return `(embeddings, status)` with explicit cache/fallback transparency.

    Status values include:
      - ``"cached_ram"``
      - ``"cached_disk"``
      - ``"computed_gpu_fp16"``
      - ``"computed_cpu"``
      - ``"fallback_geometric_compute_disabled"``
      - ``"fallback_geometric_weights_missing"``
      - ``"fallback_geometric_compute_error"``
      - ``"fallback_geometric_empty_sequence"``
    """
    seq = "".join(c for c in str(sequence or "").upper() if "A" <= c <= "Z")
    if not seq:
        return None, "fallback_geometric_empty_sequence"
    key = hashlib.sha256(seq.encode("utf-8")).hexdigest()[:20]
    if key in _ESM2_MEM_CACHE:
        return _ESM2_MEM_CACHE[key], "cached_ram"
    cache_dir = _resolve_esm2_cache_dir()
    if cache_dir is not None:
        fp = cache_dir / f"{key}.npy"
        if fp.exists():
            arr = np.load(fp).astype(np.float32)
            _ESM2_MEM_CACHE[key] = arr
            return arr, "cached_disk"
    if not allow_compute:
        return None, "fallback_geometric_compute_disabled"
    model_dir = _resolve_esm2_model_dir()
    if model_dir is None and not allow_download:
        return None, "fallback_geometric_weights_missing"
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        dev = "cuda" if (use_fp16_gpu and torch.cuda.is_available()) else "cpu"
        src_ref = str(model_dir) if model_dir is not None else "facebook/esm2_t33_650M_UR50D"
        local_only = model_dir is not None
        ckey = f"{src_ref}::{dev}"
        if ckey not in _ESM2_TORCH_CACHE:
            tok = AutoTokenizer.from_pretrained(src_ref, local_files_only=local_only)
            dtype = torch.float16 if dev == "cuda" else torch.float32
            mdl = AutoModel.from_pretrained(src_ref, local_files_only=local_only, dtype=dtype).to(dev)
            mdl.eval()
            _ESM2_TORCH_CACHE[ckey] = (tok, mdl)
        tok, mdl = _ESM2_TORCH_CACHE[ckey]
        L = len(seq)
        out_emb = np.zeros((L, mdl.config.hidden_size), dtype=np.float32)
        counts = np.zeros(L, dtype=np.float32)
        win, stride = 1000, 750
        starts = [0] if L <= win else list(range(0, max(1, L - win + 1), stride))
        if starts[-1] + win < L:
            starts.append(max(0, L - win))
        with torch.inference_mode():
            for st in starts:
                sub = seq[st:st + win]
                enc = tok(sub, return_tensors="pt", add_special_tokens=True)
                enc = {k: v.to(dev) for k, v in enc.items()}
                h = mdl(**enc).last_hidden_state[0, 1:1 + len(sub), :].float().cpu().numpy()
                out_emb[st:st + len(sub)] += h
                counts[st:st + len(sub)] += 1.0
        out_emb /= np.maximum(counts[:, None], 1.0)
        _ESM2_MEM_CACHE[key] = out_emb
        if cache_dir is not None:
            np.save(cache_dir / f"{key}.npy", out_emb.astype(np.float16))
        return out_emb, ("computed_gpu_fp16" if dev == "cuda" else "computed_cpu")
    except Exception:
        return None, "fallback_geometric_compute_error"


def get_cached_esm2_embeddings(sequence: str, *, allow_compute: bool = True, use_fp16_gpu: bool = True) -> np.ndarray | None:
    """Return cached (L, 1280) ESM-2 embeddings (RAM -> SHA-256 disk -> optional fp16 CUDA/CPU)."""
    emb, _ = get_cached_esm2_embeddings_with_status(
        sequence, allow_compute=allow_compute, use_fp16_gpu=use_fp16_gpu
    )
    return emb


def predict_sequence_cryptic_probs_with_status(
    sequence: str,
    res_indices: list[int] | None = None,
    *,
    head: ESM2CrypticHead | None = None,
    allow_compute: bool = True,
    allow_download: bool = False,
) -> tuple[dict[int, float], bool, str]:
    """Compute per-residue cryptic pocket probabilities plus `(esm2_used, esm2_status)`."""
    hd = head or ESM2CrypticHead()
    if not hd.loaded:
        return {}, False, "fallback_geometric_head_missing"
    emb, status = get_cached_esm2_embeddings_with_status(
        sequence, allow_compute=allow_compute, allow_download=allow_download
    )
    if emb is None or len(emb) == 0:
        return {}, False, status
    probs = hd.predict_proba(emb)
    if res_indices is not None and len(res_indices) == len(probs):
        return {int(r): float(p) for r, p in zip(res_indices, probs)}, True, status
    return {i + 1: float(p) for i, p in enumerate(probs)}, True, status


def predict_sequence_cryptic_probs(
    sequence: str,
    res_indices: list[int] | None = None,
    *,
    head: ESM2CrypticHead | None = None,
    allow_compute: bool = True,
) -> dict[int, float]:
    """Compute cached per-residue cryptic pocket probabilities for a protein sequence."""
    probs, _, _ = predict_sequence_cryptic_probs_with_status(
        sequence, res_indices=res_indices, head=head, allow_compute=allow_compute
    )
    return probs


@dataclass
class EvoPocketRanker:
    """Calibrated Multi-State + ESM-2 Pocket & Residue Ranker."""

    config_path: Path | None = None
    esm2_head_path: Path | None = None
    config: dict[str, Any] = field(default_factory=dict)
    esm2_head: ESM2CrypticHead = field(init=False)

    def __post_init__(self) -> None:
        cfg_p = Path(self.config_path) if self.config_path else DEFAULT_RANKER_JSON
        if not self.config:
            if cfg_p.exists():
                self.config = json.loads(cfg_p.read_text(encoding="utf-8"))
            else:
                self.config = json.loads(json.dumps(DEFAULT_RANKER_CONFIG))
        self.esm2_head = ESM2CrypticHead(self.esm2_head_path)

    def _get_learned_model(self, *, use_diffdock: bool = False) -> dict[str, Any] | None:
        key = "learned_pocket_model_nim" if use_diffdock else "learned_pocket_model_offline"
        mod = self.config.get(key)
        if isinstance(mod, dict) and all(k in mod for k in ("features", "scaler_mean", "scaler_scale", "coef", "intercept")):
            return mod
        return None

    def predict_monomer_cryptic_prob(
        self,
        X_feat: np.ndarray,
        *,
        use_diffdock: bool = False,
    ) -> np.ndarray:
        """Evaluate exact CryptoBench-trained 10-feature offline (or 14-feature NIM) logistic model."""
        X = np.asarray(X_feat, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        mod = self._get_learned_model(use_diffdock=use_diffdock)
        if mod is not None:
            mean = np.asarray(mod["scaler_mean"], dtype=np.float64)
            scale = np.asarray(mod["scaler_scale"], dtype=np.float64)
            coef = np.asarray(mod["coef"], dtype=np.float64)
            intercept = float(mod["intercept"])
            Xs = (X - mean[None, :]) / np.where(scale[None, :] > 1e-12, scale[None, :], 1.0)
            z = intercept + Xs @ coef
            return np.asarray(_sigmoid(z), dtype=np.float64)
        # Fallback if custom lightweight config lacks scaler/intercept: use exported coefs directly
        fnames = MONOMER_FEAT_NIM if use_diffdock else MONOMER_FEAT_OFF
        cdict = self.config.get(
            "oof_pocket_coefs_cryptobench_nim" if use_diffdock else "oof_pocket_coefs_cryptobench_offline"
        )
        if isinstance(cdict, dict) and len(cdict) == X.shape[1]:
            coef = np.array([float(cdict[fn]) for fn in fnames], dtype=np.float64)
            return np.asarray(_sigmoid(X @ coef), dtype=np.float64)
        return np.full(len(X), 0.5, dtype=np.float64)

    @staticmethod
    def apply_class2_interface_gate(
        clusters: list[dict[str, Any]],
        p_cb: np.ndarray,
        *,
        use_diffdock: bool = False,
        gate_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Clean 3-parameter physical Class II Biological Interface & Class III Multi-State Gate.

        Parameters (zero target-label fitting):
          1. ``w_oligo_apo`` (default 1.80): preserves Apo oligomer P2Rank ranking on deep biological
             assemblies (BSA >= 400 A^2 / interchain_frac >= 0.15), attenuating monomer-trained p_cb by 0.40.
          2. ``alpha_c2`` (default 0.25): biological inter-chain interface priority bonus.
          3. ``alpha_ms`` (default 2.40): multi-state conformational corroboration from Class III OpenMM
             repacking (rep_rrf) and Boltz-2 induced-fit structures (pred_rrf).
        """
        if not clusters:
            return []
        gp = gate_params or {}
        w_oligo_apo = float(gp.get("w_oligo_apo", 1.80))
        alpha_c2 = float(gp.get("alpha_c2", 0.25))
        alpha_ms = float(gp.get("alpha_ms", 2.40))
        w_dd_gate = float(gp.get("w_dd_gate", 1.30))

        is_deep = bool(clusters[0].get("is_deep_assembly", False))
        ranked: list[dict[str, Any]] = []
        for c, pr in zip(clusters, p_cb):
            pr_f = float(pr)
            if is_deep:
                oligo_term = w_oligo_apo * float(c.get("apo_rrf", 0.0)) + alpha_c2 * float(c.get("c2", 0.0))
                base_term = 0.40 * pr_f
            else:
                oligo_term = 0.50 * alpha_c2 * float(c.get("c2", 0.0)) * float(c.get("apo_rel", 0.0))
                base_term = pr_f
            ms_term = alpha_ms * (float(c.get("rep_rrf", 0.0)) + 0.75 * float(c.get("pred_rrf", 0.0)))
            sc_fin = base_term + oligo_term + ms_term
            if use_diffdock:
                sc_fin += w_dd_gate * float(c.get("dd_rrf", 0.0)) + 0.35 * float(c.get("dd_rel", 0.0))
            ranked.append({
                "center": c["center"],
                "score": float(sc_fin),
                "interchain_frac": float(c.get("ic", 0.0)),
                "monomer_cryptic_prob": round(pr_f, 5),
            })
        ranked.sort(key=lambda d: -d["score"])
        return ranked

    def rank_multistate_clusters(
        self,
        clusters: list[dict[str, Any]],
        *,
        use_diffdock: bool = False,
    ) -> list[dict[str, Any]]:
        """Score & rank benchmark/production multi-state pocket clusters with exact learned CryptoBench model."""
        if not clusters:
            return []
        X = np.vstack([np.asarray(c["feat"], dtype=np.float64) for c in clusters])
        p_cb = self.predict_monomer_cryptic_prob(X, use_diffdock=use_diffdock)
        return self.apply_class2_interface_gate(
            clusters,
            p_cb,
            use_diffdock=use_diffdock,
            gate_params=self.config.get("class2_interface_gate"),
        )

    def _build_pocket_feature_context(
        self,
        pockets: list[dict[str, Any]],
        *,
        esm2_res_probs: dict[int, float] | None = None,
        wcn_by_res: dict[int, float] | None = None,
        diffdock_centers: list[dict[str, Any]] | None = None,
        afdb_centers: list[dict[str, Any]] | None = None,
        bsa_max_A2: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Convert candidate pocket dicts into the exact 10-feature offline / 14-feature NIM representation."""
        use_dd = bool(diffdock_centers)
        rrf_k = float(self.config.get("rrf_k", 3.0))

        # Assign rank-based RRF per detector source
        p2_ranks: dict[int, int] = {}
        kv_ranks: dict[int, int] = {}
        p2_idx = sorted(
            [i for i, p in enumerate(pockets) if not str(p.get("source", "")).lower().startswith("kv")],
            key=lambda i: -float(pockets[i].get("score", pockets[i].get("probability", 0.0)) or 0.0),
        )
        for rk, i in enumerate(p2_idx, start=1):
            p2_ranks[i] = rk
        kv_idx = sorted(
            [i for i, p in enumerate(pockets) if str(p.get("source", "")).lower().startswith("kv")],
            key=lambda i: -float(pockets[i].get("volume", pockets[i].get("cavity_volume", pockets[i].get("score", 0.0))) or 0.0),
        )
        for rk, i in enumerate(kv_idx, start=1):
            kv_ranks[i] = rk

        apo_raw_vals = []
        for i, pk in enumerate(pockets):
            if i in p2_ranks:
                raw_s = float(pk.get("score", 0.0) or 0.0)
                if raw_s == 0.0 and pk.get("probability") is not None:
                    raw_s = 15.0 * float(pk["probability"])
                apo_raw_vals.append(raw_s)
        max_apo_raw = max(apo_raw_vals + [1e-3])
        n_top3_c2 = sum(
            1
            for i in p2_idx[:3]
            if float(pockets[i].get("interchain_frac", 0.0) or 0.0) >= 0.5
            or str(pockets[i].get("pocket_class", "")).upper() == "II"
        )
        is_deep_assembly = (
            (len(p2_idx) >= 16 and max_apo_raw >= 15.0)
            or (n_top3_c2 >= 2 and max_apo_raw >= 12.0)
            or (bsa_max_A2 >= 400.0 and any(
                float(p.get("interchain_frac", 0.0) or 0.0) >= 0.15
                or str(p.get("pocket_class", "")).upper() == "II"
                or len(p.get("chains") or []) >= 2
                for p in pockets
            ))
        )

        max_dd_raw = max([float(d.get("score", 5.0) or 0.0) for d in (diffdock_centers or [])[:5]] + [1e-3])
        esms: list[float] = []
        pre: list[dict[str, Any]] = []
        for i, pk in enumerate(pockets):
            res_list = [int(r) for r in (pk.get("residues") or []) if str(r).lstrip("-").isdigit()]
            et5 = 0.0
            if esm2_res_probs and res_list:
                vals = sorted([float(esm2_res_probs[r]) for r in res_list if r in esm2_res_probs], reverse=True)
                if vals:
                    et5 = float(np.mean(vals[:5]))
            wcn_c = 0.0
            if wcn_by_res and res_list:
                wvals = [float(wcn_by_res[r]) for r in res_list if r in wcn_by_res]
                if wvals:
                    wmean = float(np.mean(wvals))
                    # Works smoothly for both 1/r^2 WCN (~0.2-2.2) and neighbor-count WCN (~7-16)
                    wcn_c = float(math.exp(-((wmean - 1.25) / 0.65) ** 2)) if wmean <= 4.0 else float(math.exp(-((wmean - 11.0) / 6.5) ** 2))

            cen = pk.get("center")
            if cen is None and all(k in pk for k in ("center_x", "center_y", "center_z")):
                cen = [float(pk["center_x"]), float(pk["center_y"]), float(pk["center_z"])]
            c_arr = np.asarray(cen, dtype=float) if cen is not None else np.zeros(3, dtype=float)

            is_kv = i in kv_ranks
            apo_rrf = (1.0 / (rrf_k + p2_ranks[i])) if i in p2_ranks else 0.0
            raw_s = float(pk.get("score", 0.0) or 0.0) if i in p2_ranks else 0.0
            if i in p2_ranks and raw_s == 0.0 and pk.get("probability") is not None:
                raw_s = 15.0 * float(pk["probability"])
            apo_rel = raw_s / max_apo_raw if i in p2_ranks else 0.0
            kv_rrf = (1.0 / (rrf_k + kv_ranks[i])) if is_kv else 0.0
            if not is_kv and float(pk.get("volume", pk.get("cavity_volume", 0.0)) or 0.0) > 0:
                kv_rrf = 1.0 / (rrf_k + 3.0)

            af_rrf = 0.0
            if afdb_centers and cen is not None:
                for rk_a, apk in enumerate(afdb_centers[:6], start=1):
                    if float(np.linalg.norm(c_arr - np.asarray(apk["center"], dtype=float))) <= 5.5:
                        af_rrf = max(af_rrf, 1.0 / (rrf_k + rk_a))

            dd_rrf, dd_raw, dd_rel = 0.0, 0.0, 0.0
            if use_dd and cen is not None:
                for rk_d, dpk in enumerate((diffdock_centers or [])[:5], start=1):
                    if float(np.linalg.norm(c_arr - np.asarray(dpk["center"], dtype=float))) <= 5.5:
                        sc_d = float(dpk.get("score", 5.0) or 0.0)
                        if (1.0 / (rrf_k + rk_d)) > dd_rrf:
                            dd_rrf = 1.0 / (rrf_k + rk_d)
                            dd_raw = math.log1p(max(sc_d, 0.0))
                            dd_rel = sc_d / max_dd_raw

            ic_frac = float(pk.get("interchain_frac", 0.0) or 0.0)
            chains_spanned = pk.get("chains") or []
            is_c2 = (
                str(pk.get("pocket_class", "")).upper() == "II"
                or ic_frac >= 0.15
                or (len(chains_spanned) >= 2 and bsa_max_A2 >= 400.0)
            )
            n_src = float(
                int(apo_rrf > 0) + int(af_rrf > 0) + int(kv_rrf > 0) + int(dd_rrf > 0) + int(et5 >= 0.45)
            )
            esms.append(et5)
            pre.append({
                "center": c_arr,
                "apo_rrf": apo_rrf,
                "apo_raw": raw_s,
                "apo_rel": apo_rel,
                "af_rrf": af_rrf,
                "kv_rrf": kv_rrf,
                "n_src": max(1.0, n_src),
                "et5": et5,
                "wcn_c": wcn_c,
                "dd_rrf": dd_rrf,
                "dd_raw": dd_raw,
                "dd_rel": dd_rel,
                "ic": 1.0 if is_c2 and ic_frac < 0.15 else ic_frac,
                "c2": 1.0 if is_c2 else 0.0,
                "rep_rrf": float(pk.get("rep_rrf", 0.0) or 0.0),
                "pred_rrf": float(pk.get("pred_rrf", 0.0) or 0.0),
                "max_apo_raw": max_apo_raw,
                "is_deep_assembly": is_deep_assembly,
                "has_ms": bool(pk.get("rep_rrf") or pk.get("pred_rrf")),
            })

        mean_esm = float(np.mean(esms)) if esms else 0.0
        for row in pre:
            vec = [
                row["apo_rrf"],
                math.log1p(max(row["apo_raw"], 0.0)),
                row["apo_rel"],
                row["af_rrf"],
                row["kv_rrf"],
                row["n_src"],
                row["et5"],
                row["et5"] - mean_esm,
                row["wcn_c"],
                row["apo_rel"] * row["et5"],
            ]
            if use_dd:
                vec.extend([
                    row["dd_rrf"],
                    row["dd_raw"],
                    row["dd_rel"],
                    row["dd_rel"] * row["apo_rel"],
                ])
            row["feat"] = np.asarray(vec, dtype=np.float64)
        return pre

    def _score_pocket_geometric(
        self,
        pocket: dict[str, Any],
        *,
        wcn_by_res: dict[int, float] | None = None,
        afdb_centers: list[dict[str, Any]] | None = None,
        bsa_max_A2: float = 0.0,
    ) -> float:
        """Fast geometric-only heuristic scorer used explicitly by `--ranker geometric`."""
        w = self.config.get("pocket_weights", DEFAULT_RANKER_CONFIG["pocket_weights"])
        raw_prob = float(pocket.get("probability", pocket.get("score", 0.0)) or 0.0)
        p2_norm = raw_prob if 0.0 <= raw_prob <= 1.0 else float(_sigmoid((raw_prob - 5.0) / 4.0))
        res_list = [int(r) for r in (pocket.get("residues") or []) if str(r).lstrip("-").isdigit()]
        ic_frac = float(pocket.get("interchain_frac", 0.0) or 0.0)
        chains_spanned = pocket.get("chains") or []
        is_c2 = (
            str(pocket.get("pocket_class", "")).upper() == "II"
            or ic_frac >= 0.15
            or (len(chains_spanned) >= 2 and bsa_max_A2 >= 400.0)
        )
        bsa_bonus = (1.0 if is_c2 else 0.0) * (1.0 if (bsa_max_A2 >= 400.0 or ic_frac >= 0.15) else 0.5)
        p2_boost = float(w.get("oligomer_apo_boost", 1.25)) if is_c2 else 1.0
        vol = float(pocket.get("volume", pocket.get("cavity_volume", 0.0)) or 0.0)
        kv_norm = float(1.0 - math.exp(-max(vol, 0.0) / 350.0)) if vol > 0 else (
            0.5 if str(pocket.get("source", "")).lower().startswith("kv") else 0.0
        )
        wcn_norm = 0.0
        if wcn_by_res and res_list:
            wvals = [float(wcn_by_res[r]) for r in res_list if r in wcn_by_res]
            if wvals:
                wmean = float(np.mean(wvals))
                wcn_norm = float(math.exp(-((wmean - 1.25) / 0.65) ** 2)) if wmean <= 4.0 else float(math.exp(-((wmean - 11.0) / 6.5) ** 2))
        af_norm = 0.0
        cen = pocket.get("center")
        if cen is None and all(k in pocket for k in ("center_x", "center_y", "center_z")):
            cen = [float(pocket["center_x"]), float(pocket["center_y"]), float(pocket["center_z"])]
        if cen is not None and afdb_centers:
            c_arr = np.asarray(cen, dtype=float)
            for apk in afdb_centers[:5]:
                dist = float(np.linalg.norm(c_arr - np.asarray(apk["center"], dtype=float)))
                af_norm = max(af_norm, math.exp(-((max(0.0, dist - 2.0) / 5.0) ** 2)))
        total = (
            float(w.get("p2rank_norm", 1.45)) * p2_boost * p2_norm
            + float(w.get("interchain_bonus", 0.72)) * bsa_bonus
            + float(w.get("kv_norm", 0.45)) * kv_norm
            + float(w.get("wcn_norm", 0.25)) * wcn_norm
            + float(w.get("afdb_consensus", 0.30)) * (0.25 if is_c2 else 1.0) * af_norm
        )
        return round(float(total), 5)

    def score_pocket(
        self,
        pocket: dict[str, Any],
        *,
        esm2_res_probs: dict[int, float] | None = None,
        wcn_by_res: dict[int, float] | None = None,
        diffdock_centers: list[dict[str, Any]] | None = None,
        afdb_centers: list[dict[str, Any]] | None = None,
        bsa_max_A2: float = 0.0,
        mode: str = "learned",
    ) -> float:
        """Compute calibrated EvoPocketRanker score using the learned CryptoBench model + Class II gate."""
        if str(mode).lower() == "geometric":
            return self._score_pocket_geometric(
                pocket, wcn_by_res=wcn_by_res, afdb_centers=afdb_centers, bsa_max_A2=bsa_max_A2
            )
        ranked = self.rank_pockets(
            [pocket],
            esm2_res_probs=esm2_res_probs,
            wcn_by_res=wcn_by_res,
            diffdock_centers=diffdock_centers,
            afdb_centers=afdb_centers,
            bsa_max_A2=bsa_max_A2,
            mode="learned",
        )
        return float(ranked[0]["evopocket_score"]) if ranked else 0.0

    def rank_pockets(
        self,
        pockets: list[dict[str, Any]],
        *,
        esm2_res_probs: dict[int, float] | None = None,
        wcn_by_res: dict[int, float] | None = None,
        diffdock_centers: list[dict[str, Any]] | None = None,
        afdb_centers: list[dict[str, Any]] | None = None,
        bsa_max_A2: float = 0.0,
        mode: str = "learned",
    ) -> list[dict[str, Any]]:
        """Score and sort candidate pockets descending by learned EvoPocketRanker score (or fast geometric)."""
        if not pockets:
            return []
        if str(mode).lower() == "geometric":
            scored = []
            for pk in pockets:
                item = dict(pk)
                item["evopocket_score"] = self._score_pocket_geometric(
                    item, wcn_by_res=wcn_by_res, afdb_centers=afdb_centers, bsa_max_A2=bsa_max_A2
                )
                scored.append(item)
        else:
            use_dd = bool(diffdock_centers)
            ctx = self._build_pocket_feature_context(
                pockets,
                esm2_res_probs=esm2_res_probs,
                wcn_by_res=wcn_by_res,
                diffdock_centers=diffdock_centers,
                afdb_centers=afdb_centers,
                bsa_max_A2=bsa_max_A2,
            )
            X = np.vstack([c["feat"] for c in ctx])
            p_cb = self.predict_monomer_cryptic_prob(X, use_diffdock=use_dd)
            # Compute gated scores preserving exact original pocket indexing
            scored = []
            gp = self.config.get("class2_interface_gate")
            for pk, c, pr in zip(pockets, ctx, p_cb):
                gated = self.apply_class2_interface_gate([c], np.array([pr]), use_diffdock=use_dd, gate_params=gp)[0]
                item = dict(pk)
                item["evopocket_score"] = round(float(gated["score"]), 5)
                item["monomer_cryptic_prob"] = round(float(pr), 5)
                scored.append(item)
        scored.sort(key=lambda d: (-float(d["evopocket_score"]), -float(d.get("score", d.get("probability", 0.0)) or 0.0)))
        for idx, item in enumerate(scored, start=1):
            item["evopocket_rank"] = idx
        return scored

    def score_residues(
        self,
        universe: list[int],
        *,
        p2rank_apo: dict[int, float] | None = None,
        p2rank_afdb: dict[int, float] | None = None,
        esm2_cryptic: dict[int, float] | None = None,
        kv_apo: dict[int, float] | None = None,
        repack_apo: dict[int, float] | None = None,
        pred_apo: dict[int, float] | None = None,
        diffdock_apo: dict[int, float] | None = None,
        wcn_by_res: dict[int, float] | None = None,
        is_oligomer: bool = False,
        has_repack: bool | None = None,
        use_diffdock: bool | None = None,
    ) -> dict[int, float]:
        """Exact Noisy-OR multi-state residue union consuming `residue_weights` from model JSON.

        Formula (exact <1e-6 parity with benchmark_sota_v3_6.py):
            P(site_i) = 1 - prod_s (1 - w_s * p_{s,i}^{gamma_s})
        where P2Rank/repack/Boltz-2 probabilities use gamma = 0.65 compression and Class II
        oligomer / Class III repack states attenuate monomer-only ESM-2/AFDB priors.
        """
        rw = self.config.get("residue_weights") or {}
        w_esm_mono = float(rw.get("w_esm_mono", rw.get("esm2_cryptic", 0.80)))
        w_af_mono = float(rw.get("w_af_mono", rw.get("p2rank_afdb", 0.45)))
        w_kv = float(rw.get("w_kv", rw.get("kv_apo", 0.18)))
        w_rep = float(rw.get("w_rep", 0.78))
        w_pred = float(rw.get("w_pred", 0.55))
        w_dd = float(rw.get("w_dd", rw.get("diffdock_apo", 0.94)))

        apo = p2rank_apo or {}
        af = p2rank_afdb or {}
        kv = kv_apo or {}
        rep = repack_apo or {}
        pred = pred_apo or {}
        esm = esm2_cryptic or {}
        eff_dd = bool(diffdock_apo) if use_diffdock is None else (bool(use_diffdock) and bool(diffdock_apo))
        dd = (diffdock_apo or {}) if eff_dd else {}
        eff_rep = bool(rep) if has_repack is None else bool(has_repack)

        uni = [int(u) for u in universe]
        if not uni:
            return {}

        a_v = np.clip(np.array([float(apo.get(u, 0.0)) for u in uni], dtype=np.float64), 0.0, 1.0)
        af_v = np.clip(np.array([float(af.get(u, 0.0)) for u in uni], dtype=np.float64), 0.0, 1.0)
        kv_v = np.clip(np.array([float(kv.get(u, 0.0)) for u in uni], dtype=np.float64), 0.0, 1.0)
        rep_v = np.clip(np.array([float(rep.get(u, 0.0)) for u in uni], dtype=np.float64), 0.0, 1.0)
        pr_v = np.clip(np.array([float(pred.get(u, 0.0)) for u in uni], dtype=np.float64), 0.0, 1.0)
        e_v = np.clip(np.array([float(esm.get(u, 0.0)) for u in uni], dtype=np.float64), 0.0, 1.0)

        a_p = np.power(a_v, 0.65)
        af_p = np.power(af_v, 0.65)
        rep_p = np.power(rep_v, 0.65)
        pr_p = np.power(pr_v, 0.65)

        w_a = 0.90 if (is_oligomer or eff_rep) else 0.58
        w_e = w_esm_mono * (0.08 if eff_rep else (0.18 if is_oligomer else 1.0))
        w_af = w_af_mono * (0.05 if eff_rep else (0.20 if is_oligomer else 1.0))

        q_miss = (
            (1.0 - w_a * a_p)
            * (1.0 - w_rep * rep_p)
            * (1.0 - w_pred * pr_p)
            * (1.0 - w_kv * kv_v)
            * (1.0 - w_af * af_p)
            * (1.0 - w_e * e_v)
        )
        if dd:
            dd_v = np.clip(np.array([float(dd.get(u, 0.0)) for u in uni], dtype=np.float64), 0.0, 1.0)
            q_miss = q_miss * (1.0 - w_dd * dd_v)

        fused = np.clip(1.0 - q_miss, 0.0, 1.0)
        return {u: round(float(v), 5) for u, v in zip(uni, fused)}
