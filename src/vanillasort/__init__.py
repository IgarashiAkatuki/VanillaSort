"""VanillaSort extracellular spike sorting."""

__version__ = "0.4.0"

from .api import sort, sort_recording
from .diagnostics import self_test

__all__ = ["sort", "sort_recording", "self_test", "__version__"]
