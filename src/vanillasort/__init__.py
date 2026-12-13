"""VanillaSort extracellular spike sorting."""

__version__ = "0.3.0"

from .api import sort, sort_recording

__all__ = ["sort", "sort_recording", "__version__"]
