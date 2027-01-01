"""Environment smoke test. Checks core Python modules and optional external tools."""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from evochaperone.config import (  # noqa: E402
    EVOCHAP_ROOT,
    JAVA_HOME,
    LIGPREP_PYTHON,
    NIMCODE_JS,
    P2RANK_HOME,
    TECTONIC_BIN,
    THERMOMPNN_DIR,
    VINA_BIN,
)

CHECKS: dict[str, dict] = {}


def check_module(name: str, label: str | None = None):
    try:
        m = importlib.import_module(name)
        CHECKS[label or name] = {"ok": True, "version": getattr(m, "__version__", "unknown")}
    except Exception as exc:
        CHECKS[label or name] = {"ok": False, "error": str(exc)}


def main() -> int:
    for mod in [
        "numpy", "pandas", "scipy", "Bio", "pyKVFinder",
        "streamlit", "py3Dmol", "statsmodels",
    ]:
        check_module(mod)

    for opt_mod in ["torch", "transformers", "openmm", "rdkit", "meeko"]:
        check_module(opt_mod)

    try:
        import torch
        CHECKS["torch.cuda"] = {
            "ok": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        CHECKS["torch.cuda"] = {"ok": False, "error": str(exc)}

    exe_prank = "prank.bat" if os.name == "nt" else "prank"
    CHECKS["p2rank"] = {
        "ok": (P2RANK_HOME / exe_prank).exists() or (P2RANK_HOME / "prank").exists(),
        "path": str(P2RANK_HOME),
    }

    java = shutil.which("java") or (
        str(JAVA_HOME / "bin" / ("java.exe" if os.name == "nt" else "java"))
        if JAVA_HOME and JAVA_HOME.exists()
        else None
    )
    CHECKS["java"] = {"ok": java is not None, "path": java}
    CHECKS["thermompnn_d"] = {"ok": (THERMOMPNN_DIR / "model_weights").exists(), "path": str(THERMOMPNN_DIR)}

    vina = Path(VINA_BIN)
    if vina.exists():
        try:
            r = subprocess.run([str(vina), "--version"], capture_output=True, text=True, timeout=30)
            CHECKS["vina"] = {
                "ok": r.returncode == 0 and "vina" in (r.stdout + r.stderr).lower(),
                "path": str(vina),
                "version": (r.stdout or r.stderr).strip().splitlines()[:1],
            }
        except Exception as exc:
            CHECKS["vina"] = {"ok": False, "error": str(exc)}
    else:
        CHECKS["vina"] = {"ok": False, "error": "missing", "path": str(vina)}

    CHECKS["tectonic"] = {"ok": Path(TECTONIC_BIN).exists(), "path": TECTONIC_BIN}
    CHECKS["nimcode_cli"] = {
        "ok": NIMCODE_JS is not None and Path(NIMCODE_JS).exists() and shutil.which("node") is not None,
        "path": str(NIMCODE_JS),
    }

    ligprep = Path(LIGPREP_PYTHON)
    if ligprep.exists():
        try:
            r = subprocess.run(
                [str(ligprep), "-c", "import openff.toolkit, openmm; print('ok')"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            CHECKS["openff_ligprep"] = {"ok": r.returncode == 0 and "ok" in r.stdout, "path": str(ligprep)}
        except Exception as exc:
            CHECKS["openff_ligprep"] = {"ok": False, "error": str(exc)}
    else:
        CHECKS["openff_ligprep"] = {"ok": False, "error": "missing", "path": str(ligprep)}

    disk_target = EVOCHAP_ROOT if EVOCHAP_ROOT.exists() else Path.cwd()
    disk = shutil.disk_usage(disk_target)
    CHECKS["disk"] = {"ok": disk.free / 1e9 > 5, "free_GB": round(disk.free / 1e9, 1), "path": str(disk_target)}

    print(json.dumps(CHECKS, indent=2))
    core_ok = all(CHECKS[k]["ok"] for k in ("numpy", "pandas", "scipy", "Bio", "pyKVFinder", "statsmodels"))
    return 0 if core_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
