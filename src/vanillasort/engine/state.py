"""Typed inputs and results passed between full-engine stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from .buffers import CompactF16Array
from .progress import SortProgress
from .recording import TraceSource
from .settings import SortConfig

if TYPE_CHECKING:
    from .denoising import AdaptedHuiduBackbone
    from .windows import _VerifierWindows


@dataclass(slots=True)
class CurationCounts:
    """Unit and event changes accumulated over the two passes."""

    pre_merges: int = 0
    first_shadows: int = 0
    splits: int = 0
    added: int = 0
    shadows: int = 0
    merges: int = 0
    isofit_dropped: int = 0
    recordfit_splits: int = 0
    rescued: int = 0


@dataclass(slots=True)
class RunContext:
    """Parameters, logging and timing for one segment. No process-wide state."""

    source: TraceSource
    cfg: SortConfig
    checkpoints: dict
    log: SortProgress
    teacher_batch: int
    on_stage: Callable | None
    device: torch.device = field(init=False)
    start: float = field(init=False)
    disks_before: dict = field(init=False)
    budgets: dict = field(init=False)
    timings: dict[str, float] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)
    io: dict = field(default_factory=dict)
    counts: CurationCounts = field(default_factory=CurationCounts)


@dataclass(slots=True)
class Traces:
    """Registered and original signals and the detector projection."""

    zca: np.ndarray | CompactF16Array | None = None
    path: str | None = None
    raw: np.ndarray | CompactF16Array | None = None
    raw_path: str | None = None
    projection: np.ndarray | None = None
    bias: np.ndarray | None = None


@dataclass(slots=True)
class Motion:
    """Drift estimates and their discretization for template matching."""

    info: dict = field(default_factory=dict)
    pitch: float = 0.0
    active: bool = False
    states: int = 1
    segments: list = field(default_factory=list)
    edges: np.ndarray | None = None
    bins: np.ndarray | None = None
    centers: np.ndarray | None = None
    use_raw: bool = False
    rigid: np.ndarray | None = None
    band_centers: np.ndarray | None = None
    band_trajectories: np.ndarray | None = None


@dataclass(slots=True)
class Features:
    """Per-recording models and waveform projections shared with residual recovery."""

    detector: torch.nn.Module | None = None
    pretrained: torch.nn.Module | None = None
    backbone: AdaptedHuiduBackbone | None = None
    use_student: bool = False
    student: torch.nn.Module | None = None
    projection: np.ndarray | None = None
    bias: np.ndarray | None = None
    times: np.ndarray | None = None
    temporal: np.ndarray | None = None
    basis: np.ndarray | None = None
    embedding: np.ndarray | None = None


@dataclass(slots=True)
class Templates:
    """The current template bank. Rows follow unit IDs after each curation step."""

    waveforms: np.ndarray = field(init=False)
    channels: np.ndarray = field(init=False)
    peaks: np.ndarray = field(init=False)
    norms: np.ndarray | None = None
    initial_bank: np.ndarray | None = None
    bank: np.ndarray | None = None


@dataclass(slots=True)
class Matching:
    """Parameters and verification evidence reused between matching passes."""

    components: int = 0
    amp_prior: float = 0.0
    use_verifier: bool = False
    cache_gib: float = 0.0
    window_size: int = 0
    drift_args: tuple | None = None
    windows: _VerifierWindows | None = None
    initial_count: int = 0
    mean_probability: np.ndarray | None = None
    keep_fraction: np.ndarray | None = None
    verifier: torch.nn.Module | None = None
    selective: bool = False
    dirty: np.ndarray | None = None
    use_gate: bool = False


@dataclass(slots=True)
class Spikes:
    """Time-aligned spike arrays. Labels index rows of the current template bank."""

    times: np.ndarray = field(init=False)
    labels: np.ndarray = field(init=False)
    amplitudes: np.ndarray = field(init=False)
