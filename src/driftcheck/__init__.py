"""driftcheck: checks whether new data has drifted away from the data a model was trained on."""

from driftcheck.engine import check_drift                     # so users can write: from driftcheck import check_drift

__version__ = "0.3.1"
__all__ = ["check_drift", "__version__"]
