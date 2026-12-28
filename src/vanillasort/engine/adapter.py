"""Route the 0.3.0 full-engine API and scope all per-recording resources."""

from __future__ import annotations

from dataclasses import fields
from functools import wraps

import numpy as np

from ..checkpoints import resolve_model
from .recording import TraceSource
from .results import as_sorting
from .settings import SortConfig

_CONFIG_FIELDS = frozenset(f.name for f in fields(SortConfig))
_INTERFACE = {"model", "model_path", "gmm_seed", "detector_base", "detector_direct", "detector_batch", "progress"}


def select_engine(classic):
    """Keep the original engine signature and its stage_workers alias."""

    @wraps(classic)
    def sort_recording(recording, work_folder, **kwargs):
        return run_segment(recording, work_folder, kwargs)

    return sort_recording


def _uses_classic(recording, options):
    # Classic-only controls must keep their original meaning. Do not silently
    # consume a GMM, tracking, callback or event-policy option in the new path.
    if options.keys() - _CONFIG_FIELDS - _INTERFACE:
        return True
    if options.get("detector_mode", "distilled") not in {"distilled", "vanilladet", "threshold"}:
        return True
    if options.get("progress") not in (None, False, True, "verbose"):
        return True
    return abs(recording.get_sampling_frequency() - 30000.0) > 1e-6


def _settings(options):
    import torch

    values = {k: v for k, v in options.items() if k in _CONFIG_FIELDS}
    values.setdefault("seed", options.get("gmm_seed", 0))
    values.setdefault("verbose", False)
    if options.get("progress") in (True, "verbose"):
        values["verbose"] = True
    for original, field in (("detector_base", "vanilladet_prob_thresh"), ("detector_direct", "det_direct_keep")):
        if options.get(original) is not None:
            values.setdefault(field, float(options[original]))
    target = values.get("device", "auto")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if target == "auto" else target)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices are cpu and cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use device='cpu'")
    values["device"] = str(device)
    return SortConfig(**values), device


def supports_model(config):
    """The evaluated detector and denoiser require the standard checkpoint layout."""
    return (
        config.get("chunk_len") == 2500
        and config.get("detector_architecture", {}).get("d_model") == 256
        and config.get("huidurep_architecture", {}).get("embedding_dim") == 64
    )


def run_segment(recording, work_folder, options, *, resolved=None, details=True):
    """Dispatch one segment without loading the classic pipeline on the default path."""
    classic = _uses_classic(recording, options)
    if not classic and resolved is None:
        resolved, _ = resolve_model(options.get("model", "default"), options.get("model_path"))
    if classic or not supports_model(resolved):
        from .pipeline import _sort_classic

        return _sort_classic(recording, work_folder, **options)

    from .runtime import segment_runtime
    from .sorter import run_sorter

    source = TraceSource(recording)
    config, device = _settings(options)
    batch = options.get("detector_batch", 4)
    if not isinstance(batch, (int, np.integer)) or isinstance(batch, bool) or batch < 1:
        raise ValueError("detector_batch must be an integer >= 1")
    # The published batch of four chunks corresponds to 128 teacher patches.
    with segment_runtime(work_folder, device):
        result = run_sorter(source, config, resolved, teacher_batch=32 * int(batch))
    return as_sorting(result, source, config, details=details)
