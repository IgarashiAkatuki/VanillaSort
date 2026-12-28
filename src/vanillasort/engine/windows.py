"""Select and cache verifier windows."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from .bank import assign_spike_drift_states
from .streaming import disk_source, record_io, zca_blocks
from .subtraction import (
    _apply_clean_peel_gpu,
    _prepare_clean_peel_gpu,
    prepare_deriv_templates,
)

_PAD = 40
_HALF = 20  # The 41-sample templates used by the verifier.


def core_columns(bank, channels, window, count):
    energy = np.sum(bank[:, :, window, :].astype(np.float64) ** 2, axis=2)
    loc = np.argsort(-energy, axis=2)[:, :, :count].astype(np.int32)
    values = np.take_along_axis(energy, loc, axis=2)
    cols = np.take_along_axis(np.broadcast_to(channels[None, :, :], energy.shape), loc, axis=2)
    return loc, values, cols.astype(np.int32)


def _identity(t, u, a, states, selected):
    # Compare every event in the halo too. A changed unscored neighbour can
    # affect both the template subtraction and the derivative correction.
    return (t.tobytes(), u.tobytes(), a.tobytes(), states.tobytes(), selected.tobytes())


def _bounds(times, left, right):
    return slice(
        int(np.searchsorted(times, left - _HALF)),
        int(np.searchsorted(times, right + _HALF, "right")),
    )


def make_windows(
    zca,
    budget_gib,
    device,
    width,
    templates,
    channels,
    drift,
    *,
    base=None,
    unit_map=None,
):
    """Allocate only on request, and only for the native on-disk CUDA path."""
    if not (budget_gib > 0 and np.isfinite(budget_gib)) or device.type != "cuda" or disk_source(zca) is None:
        return None
    if templates.shape[-2] != 41 or not templates.size or width <= 0:
        return None
    if base is not None and np.any(base[0][1:] < base[0][:-1]):
        return None
    try:
        import psutil

        free = int(psutil.virtual_memory().available)
        limit = int(min(budget_gib * (1 << 30), free // 4, free - (12 << 30)))
        if limit <= templates.nbytes + channels.nbytes:
            return None
        return _VerifierWindows(zca, limit, device, width, templates, channels, drift, base, unit_map)
    except (ImportError, OSError, MemoryError, AttributeError, NotImplementedError):
        return None


class _VerifierWindows:
    def __init__(self, zca, limit, device, width, templates, channels, drift, base, unit_map):
        self.zca = zca
        self.n = len(zca)
        self.device = device
        self.width = width
        self.bank = templates if templates.ndim == 4 else templates[None]
        self.channels = channels
        self.drift = drift if templates.ndim == 4 else None
        self.base = base
        self.unit_map = unit_map
        self.limit = limit
        self.snapshot = (self.bank.tobytes(), channels.tobytes())
        self.used = sum(map(len, self.snapshot))
        self.cursor = self.covered = 0
        self.parts = deque()
        self.windows = {}
        self.cp = self.cols = self.offsets = None
        self.active = True
        self.elapsed = 0.0

    def stop(self):
        self.parts.clear()
        self.cp = self.cols = self.offsets = None
        self.active = False

    def append(self, span, raw, times, units, amps):
        if not self.active:
            return
        start = perf_counter()
        try:
            s, e, s0, e0 = span
            if (
                s != self.covered
                or e <= s
                or e > self.n
                or raw.dtype != torch.float16
                or len(raw) != e0 - s0
                or not s0 <= s < e <= e0
            ):
                self.stop()
                return
            # Retain the unpeeled CUDA tensor, never the scratch FP32 OMP input.
            self.parts.append((s, e, raw[s - s0 : e - s0], times, units, amps))
            self.covered = e
            while self.cursor < self.n:
                end = min(self.cursor + self.width, self.n)
                left, right = max(0, self.cursor - _PAD), min(self.n, end + _PAD)
                # _apply_clean_peel_gpu includes spikes exactly at right + 20.
                if e < self.n and e <= right + _HALF:
                    break
                self._collect(end, left, right)
                if not self.active:
                    break
                self.cursor = end
                while self.parts and self.parts[0][1] <= end - _PAD - _HALF:
                    self.parts.popleft()
            if e == self.n:
                self.stop()
        except (MemoryError, torch.cuda.OutOfMemoryError):
            # A completed prefix can still be verified. Other chunks stream as usual.
            self.stop()
        finally:
            self.elapsed += perf_counter() - start

    def _collect(self, end, left, right):
        ts, us, amps, slabs = [], [], [], []
        clean = 0
        if self.base is not None:
            t, u, a = self.base
            sl = _bounds(t, left, right)
            ts.append(t[sl])
            us.append(u[sl])
            amps.append(a[sl])
            clean = len(ts[0])
        for s, e, raw, t, u, a in self.parts:
            if s < right and e > left:
                slabs.append(raw[max(s, left) - s : min(e, right) - s])
            ts.extend(t)
            us.extend(u)
            amps.extend(a)
        if len(ts) == (1 if self.base is not None else 0):
            return
        t, u, a = np.concatenate(ts), np.concatenate(us), np.concatenate(amps)
        if self.unit_map is not None:
            u[clean:] = self.unit_map[u[clean:]]
        # Stable ties have the same order as concatenating clean spikes first,
        # followed by the OMP iterations in time-chunk order.
        order = np.argsort(t, kind="mergesort")
        order = order[_bounds(t[order], left, right)]
        t, u, a, selected = t[order], u[order], a[order], order >= clean
        inner = (t >= self.cursor) & (t < end)
        take = inner & selected
        if not take.any():
            return
        states = (
            assign_spike_drift_states(t, *self.drift) if self.drift is not None else np.zeros(len(t), dtype=np.int32)
        )
        states = np.asarray(states, dtype=np.int32)
        ids = np.flatnonzero(selected[inner])
        k = min(6, self.bank.shape[-1])
        size = len(ids) * 21 * k * 4 + ids.nbytes + sum(x.nbytes for x in (t, u, a, states, selected))
        if self.used + size > self.limit or t[take].min() < left + 10 or t[take].max() >= right - 10:
            self.stop()
            return

        dev = self.device
        if self.cp is None:
            # Leave space for the next OMP dot product and candidate selection.
            free, _ = torch.cuda.mem_get_info(dev)
            if free < (2 << 30) + self.bank.nbytes * 2 + self.width * raw.shape[1] * 8:
                self.stop()
                return
            deriv, norms = prepare_deriv_templates(self.bank)
            self.cp = _prepare_clean_peel_gpu(
                {
                    "st": t,
                    "su": u,
                    "sa": a,
                    "spike_states": states,
                    "templates": self.bank,
                    "tmpl_chs": self.channels,
                    "d_templates": deriv,
                    "d_norm2": norms,
                },
                dev,
            )
            cols = core_columns(self.bank, self.channels, slice(10, 31), k)[2]
            self.cols = torch.from_numpy(cols.astype(np.int64)).to(dev)
            self.offsets = torch.arange(-10, 11, device=dev)
        else:
            self.cp.update(
                st=t,
                su=np.asarray(u, np.int32),
                sa=np.asarray(a, np.float32),
                sp_st=states,
            )
        data = torch.cat(slabs, dim=0).float()
        if len(data) != right - left:
            self.stop()
            return
        _apply_clean_peel_gpu(data, left, right, self.cp)
        ti = torch.from_numpy(t[take].astype(np.int64) - left).to(dev)
        bi = torch.from_numpy(states[take].astype(np.int64)).to(dev)
        ui = torch.from_numpy(u[take].astype(np.int64)).to(dev)
        ch = self.cols[bi, ui]
        residual = data[ti[:, None, None] + self.offsets[None, :, None], ch[:, None, :]]
        self.windows[(left, right)] = (
            _identity(t, u, a, states, selected),
            ids,
            residual.cpu().numpy(),
        )
        self.used += size

    def validated(self, zca, chunks, bank, channels, t, u, a, states, dirty):
        # Never trust local sorting alone. Validate against the final global
        # order before substituting a single window for a disk read.
        self.stop()
        if self.zca is not zca or self.snapshot != (bank.tobytes(), channels.tobytes()):
            return {}
        ready = {}
        for left, right, _, _ in chunks:
            item = self.windows.get((left, right))
            if item is None:
                continue
            key, ids, values = item
            sl = _bounds(t, left, right)
            selected = np.ones(len(t[sl]), dtype=bool) if dirty is None else dirty[sl]
            if key == _identity(t[sl], u[sl], a[sl], states[sl], selected):
                ready[(left, right)] = (ids, values)
        return ready


@contextmanager
def verifier_blocks(zca, chunks, label, device, cache, bank, channels, t, u, a, states, dirty=None):
    """Interleave validated residuals and ordinary dense blocks in original order."""
    ready = {}
    if cache is not None:
        ready = cache.validated(zca, chunks, bank, channels, t, u, a, states, dirty)
        record_io(
            zca,
            label,
            reused_blocks=len(ready),
            prepared_blocks=len(cache.windows),
            reused_bytes=sum((r - l) * zca.shape[1] * 2 for l, r in ready),
            payload_bytes=cache.used,
            budget_bytes=cache.limit,
            capture_s=cache.elapsed,
            file_bytes=0,
            requested_bytes=0,
        )
        cache.windows.clear()
    misses = [c[:2] for c in chunks if c[:2] not in ready]
    with zca_blocks(zca, misses, label, device=device) as blocks:

        def ordered():
            for chunk in chunks:
                saved = ready.pop(chunk[:2], None)
                yield (next(blocks), None) if saved is None else (None, saved)

        yield ordered()


def selected_windows(saved, valid, device):
    """Select the original scorer's subset, including any template-norm mask."""
    ids, values = saved
    if not np.array_equal(ids, valid):
        values = values[np.searchsorted(ids, valid)]
    return torch.from_numpy(values).to(device)
