"""driftcheck: detect dataset shift between a reference dataset and new data."""

from driftcheck.core.analysis import DriftReport, run_analysis
from driftcheck.core.settings import Settings

__version__ = "0.1.0"
__all__ = ["DriftReport", "Settings", "run_analysis", "__version__"]
