"""Full recording sorters and their SpikeInterface adapter."""

__all__ = ["sort_recording"]


def __getattr__(name):
    if name == "sort_recording":
        from .pipeline import sort_recording

        return sort_recording
    raise AttributeError(name)
