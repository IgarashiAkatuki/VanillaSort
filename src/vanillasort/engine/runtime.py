"""Scope random generators, thread counts and buffers to one recording."""

from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .buffers import temporary_buffers


def seed_torch(seed: int, device: torch.device) -> None:
    """Seed only the generators saved by segment_runtime."""
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


@contextmanager
def segment_runtime(work_folder, device):
    """Restore caller state and close temporary mappings even on failure."""

    if work_folder is not None:
        Path(work_folder).mkdir(exist_ok=True, parents=True)
    cuda = device.type == "cuda"
    state = np.random.get_state()
    try:
        with (
            torch.cuda.device(device) if cuda else nullcontext(),
            torch.random.fork_rng(devices=[device] if cuda else []),
            temporary_buffers(work_folder),
            threadpool_limits(limits=1),
        ):
            yield
    finally:
        np.random.set_state(state)
