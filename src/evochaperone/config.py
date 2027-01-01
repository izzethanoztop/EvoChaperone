"""Central configuration for EvoChaperone.

All external data, cache, tool, and working-directory paths are resolved from
environment variables with safe cross-platform fallbacks. Nothing here triggers
disk errors on import if external drives are absent or read-only.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_evochap_root() -> Path:
    env = os.environ.get("EVOCHAP_ROOT")
    if env:
        return Path(env)
    candidate = PROJECT_ROOT / ".evochaperone_data"
    try:
        if os.access(PROJECT_ROOT, os.W_OK):
            return candidate
    except OSError:
        pass
    cwd_cand = Path.cwd() / ".evochaperone_data"
    try:
        if os.access(Path.cwd(), os.W_OK):
            return cwd_cand
    except OSError:
        pass
    return Path(tempfile.gettempdir()) / "evochaperone_data"


def ensure_dir(path: Path) -> Path:
    """Create directory if possible without failing on read-only mounts."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


def _resolve_path(env_var: str, default: Path) -> Path:
    val = os.environ.get(env_var)
    return Path(val) if val else default


EVOCHAP_ROOT = _default_evochap_root()
DATA_DIR = _resolve_path("DATA_DIR", EVOCHAP_ROOT / "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = _resolve_path("EVOCHAP_CACHE_DIR", EVOCHAP_ROOT / "cache")
WORK_DIR = _resolve_path("EVOCHAP_WORK_DIR", EVOCHAP_ROOT / "work")
TOOLS_DIR = _resolve_path("EVOCHAP_TOOLS", EVOCHAP_ROOT / "tools")

RESULTS_DIR = _resolve_path("EVOCHAP_RESULTS_DIR", PROJECT_ROOT / "results")
REPORTS_DIR = _resolve_path("EVOCHAP_REPORTS_DIR", PROJECT_ROOT / "reports")
FIGURES_DIR = _resolve_path("EVOCHAP_FIGURES_DIR", PROJECT_ROOT / "figures")
MANIFEST_DIR = _resolve_path("EVOCHAP_MANIFEST_DIR", PROJECT_ROOT / "data" / "manifests")
EXAMPLES_DIR = PROJECT_ROOT / "examples"

# Sub-workspace paths resolved dynamically (never hardcoded to drive letters)
DOCK_V5_DIR = _resolve_path("EVOCHAP_DOCK_DIR", WORK_DIR / "dock_v5")
CLASS3_V5_DIR = _resolve_path("EVOCHAP_CLASS3_DIR", WORK_DIR / "class3_v5")
MD_V6_DIR = _resolve_path("EVOCHAP_MD_DIR", WORK_DIR / "md_v6")
BSA_WORK_DIR = WORK_DIR / "bsa"

# External bioinformatics/simulation tool binaries & model caches
def _resolve_p2rank_home() -> Path:
    if os.environ.get("P2RANK_HOME"):
        return Path(os.environ["P2RANK_HOME"])
    for cand in (TOOLS_DIR / "p2rank_2.5.1", TOOLS_DIR / "p2rank", Path("/opt/p2rank")):
        if cand.exists():
            return cand
    return TOOLS_DIR / "p2rank_2.5.1"


def _resolve_java_home() -> Path | None:
    if os.environ.get("JAVA_HOME"):
        return Path(os.environ["JAVA_HOME"])
    for cand in (TOOLS_DIR / "jre", Path("/opt/java")):
        if cand.exists():
            return cand
    java_exe = shutil.which("java")
    if java_exe:
        return Path(java_exe).resolve().parent.parent
    return None


def _resolve_esm2_model() -> str:
    if os.environ.get("ESM2_MODEL_PATH"):
        return os.environ["ESM2_MODEL_PATH"]
    hf_hub = HF_CACHE_DIR / "hub" / "models--facebook--esm2_t33_650M_UR50D" / "snapshots"
    if hf_hub.exists():
        snaps = sorted(p for p in hf_hub.iterdir() if p.is_dir())
        if snaps:
            return str(snaps[-1])
    return "facebook/esm2_t33_650M_UR50D"


HF_CACHE_DIR = _resolve_path("HF_HOME", CACHE_DIR / "huggingface")
P2RANK_HOME = _resolve_p2rank_home()
JAVA_HOME = _resolve_java_home()
THERMOMPNN_DIR = _resolve_path("THERMOMPNN_DIR", TOOLS_DIR / "ThermoMPNN-D")
VINA_BIN = os.environ.get("VINA_BIN") or shutil.which("vina") or str(
    TOOLS_DIR / "vina" / ("vina.exe" if os.name == "nt" else "vina")
)
TECTONIC_BIN = os.environ.get("TECTONIC_BIN") or shutil.which("tectonic") or str(
    TOOLS_DIR / "tectonic" / ("tectonic.exe" if os.name == "nt" else "tectonic")
)
LIGPREP_PYTHON = os.environ.get("EVOCHAP_LIGPREP_PYTHON") or str(
    EVOCHAP_ROOT / "envs" / "ligprep" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)
PYMOL_BIN = os.environ.get("PYMOL_BIN") or shutil.which("pymol") or str(
    TOOLS_DIR / ("pymol.cmd" if os.name == "nt" else "pymol")
)
ESM2_MODEL_PATH = _resolve_esm2_model()
NIM_CACHE_DIR = _resolve_path("EVOCHAPERONE_NIM_CACHE", CACHE_DIR / "nim")
_nim_env = os.environ.get("NIMCODE_JS")
if _nim_env:
    NIMCODE_JS: Path | None = Path(_nim_env)
else:
    _nim_bin = shutil.which("nimcode")
    if _nim_bin:
        NIMCODE_JS = Path(_nim_bin).resolve().parent / "nimcode.js"
    else:
        _local_app = os.environ.get("LOCALAPPDATA")
        _nim_candidates = [
            *([Path(_local_app) / "Programs" / "NimCode" / "bin" / "nimcode.js"] if _local_app else []),
            Path.home() / "AppData" / "Local" / "Programs" / "NimCode" / "bin" / "nimcode.js",
            Path("/usr/local/lib/nimcode/nimcode.js"),
        ]
        NIMCODE_JS = next((c for c in _nim_candidates if c.exists()), None)

# Ensure lightweight project metadata directories exist only when writable
for _d in (RESULTS_DIR, REPORTS_DIR, FIGURES_DIR, MANIFEST_DIR):
    ensure_dir(_d)

# ---------------------------------------------------------------------------
# Phase 0 pilot panel (mission-specified, 20 genes)
# ---------------------------------------------------------------------------
CHAPERONE_PANEL = ["CFTR", "TTR", "TP53", "GLA", "PAH", "GBA"]
DIVERSE_PANEL = ["LDLR", "F8", "G6PD", "PMM2", "MMUT", "CBS", "ASS1",
                 "ATP7B", "NPC1", "IDUA", "GAA", "BTD", "ACADM", "OTC"]
PILOT_GENES = CHAPERONE_PANEL + DIVERSE_PANEL

# ---------------------------------------------------------------------------
# ClinVar review status -> star rating (official ClinVar mapping)
# ---------------------------------------------------------------------------
REVIEW_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, single submitter": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no classifications from unflagged records": 0,
    "flagged submission": 0,
}

PATHOGENIC_TERMS = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic",
                    "likely pathogenic/pathogenic"}
BENIGN_TERMS = {"benign", "likely benign", "benign/likely benign",
                "likely benign/benign"}

# ---------------------------------------------------------------------------
# Structural / scoring constants (fixed a priori; no fitting on benchmarks)
# ---------------------------------------------------------------------------
MIN_PLDDT = 70.0
POCKET_CONTACT_A = 10.0          # CPD <-> compensatory residue contact
STRUCT_COUPLING_A = 8.0          # pocket <-> CPD coupling distance
ACTIVE_SITE_RADIUS_A = 8.0       # Class IV threshold
MIN_ORTHOLOG_COVERAGE = 0.60
MIN_ORTHOLOG_IDENTITY = 0.40
MAX_GAP_FRACTION = 0.30
MIN_INDEPENDENT_TRANSITIONS = 2

DRS_WEIGHTS = {                  # equal-weight rank aggregation, fixed a priori
    "pocket_druggability": 0.25,
    "rescue_strength": 0.25,
    "structural_coupling": 0.25,
    "pharmacophore_match": 0.25,
}

RANDOM_SEED = 20261129
