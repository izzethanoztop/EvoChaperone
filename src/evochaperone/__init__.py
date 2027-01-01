"""EvoChaperone: Multi-State Structural Atlas and Pharmacological Chaperone Platform."""
from __future__ import annotations

__version__ = "3.6.2"
__atlas_version__ = "v3.6"

from .config import PROJECT_ROOT, RESULTS_DIR

try:
    from .tri import score_variant_tri
except ImportError:  # pragma: no cover - minimal MD/ligprep environments without biopython
    score_variant_tri = None  # type: ignore[assignment]

__all__ = ["__version__", "__atlas_version__", "PROJECT_ROOT", "RESULTS_DIR", "score_variant_tri"]
