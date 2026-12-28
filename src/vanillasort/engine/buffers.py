"""Waveform extraction and in-memory or file-backed trace buffers."""

from __future__ import annotations

import os
import uuid
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from numba import njit, prange

from .streaming import device_block, disk_source, record_io, zca_blocks

_storage = ContextVar("vanillasort_storage", default=None)


@contextmanager
def temporary_buffers(work_folder):
    """Own only this run's memmaps and close them before Windows removes the folder."""
    with TemporaryDirectory(prefix="zca_", dir=work_folder) as tmp, ExitStack() as stack:
        token = _storage.set((Path(tmp), stack))
        try:
            yield
        finally:
            _storage.reset(token)


class CompactF16Array:
    """Memory-compact float16 backing store (RAM ndarray or SSD memmap) that transparently
    presents float32 slices to all downstream NumPy/PyTorch consumers, cutting RAM & PCIe/SSD
    bandwidth by 2x while preserving full dynamic range (+/-65504 sigma, ~0.001 sigma near 1.0)."""

    def __init__(self, data: np.ndarray, backing_path: str | None = None):
        self._data = data
        self._backing_path = backing_path
        self.shape = tuple(int(v) for v in data.shape)
        self.ndim = int(data.ndim)
        self.size = int(data.size)
        self.nbytes = int(data.nbytes)
        self.dtype = np.dtype(np.float32)
        self.io_stats = {}
        self._read_prefix = None
        self._pending_prefix = None

    def __len__(self) -> int:
        return int(self._data.shape[0])

    def __getitem__(self, key) -> np.ndarray:
        out = self._data[key]
        if isinstance(out, np.ndarray):
            return out.astype(np.float32, copy=False)
        return np.float32(out)

    def __setitem__(self, key, val) -> None:
        self._read_prefix = None
        self._pending_prefix = None
        self._data[key] = np.asarray(val, dtype=np.float16)

    def copy(self) -> "CompactF16Array":
        return CompactF16Array(np.array(self._data, dtype=np.float16, copy=True))

    def raw_slice(self, s: int, e: int) -> np.ndarray:
        return self._data[s:e]

    def flush(self) -> None:
        if isinstance(self._data, np.memmap):
            self._data.flush()

    def close(self, unlink: bool = False) -> None:
        self._read_prefix = None
        self._pending_prefix = None
        if isinstance(self._data, np.memmap):
            try:
                mm = getattr(self._data, "_mmap", None)
                if mm is not None:
                    mm.close()
            except Exception:
                pass
        if unlink and self._backing_path:
            try:
                os.remove(self._backing_path)
            except OSError:
                pass
            self._backing_path = None


def alloc_zca_buffer(
    n_samples: int,
    n_channels: int,
    *,
    force_f16: bool = False,
    ram_f16_limit_gb: float = 14.0,
    f32_to_f16_gb: float = 6.0,
    tag: str = "zca",
) -> tuple[np.ndarray | CompactF16Array, str | None, str]:
    """Allocate optimal ZCA storage:
    - Small (<6 GiB f32): native float32 RAM ndarray (zero conversion overhead).
    - Medium (6..28 GiB f32 -> 3..14 GiB f16): RAM CompactF16Array (zero SSD I/O!).
    - Huge (>14 GiB f16, e.g. >650s x 384ch): SSD float16 memmap wrapped in CompactF16Array.
    """
    nbytes_f32 = int(n_samples) * int(n_channels) * 4
    nbytes_f16 = int(n_samples) * int(n_channels) * 2
    use_f16 = bool(force_f16 or (nbytes_f32 >= int(f32_to_f16_gb * (1024**3))))
    if not use_f16:
        return np.empty((n_samples, n_channels), dtype=np.float32), None, f"ram_f32({nbytes_f32 / (1024**3):.1f}GB)"
    if nbytes_f16 <= int(ram_f16_limit_gb * (1024**3)):
        buf = np.empty((n_samples, n_channels), dtype=np.float16)
        return CompactF16Array(buf), None, f"ram_f16({nbytes_f16 / (1024**3):.1f}GB)"
    storage = _storage.get()
    if storage is None:
        raise RuntimeError("File-backed whitening requires a temporary_buffers scope")
    tmp_dir, stack = storage
    tmp_path = tmp_dir / f"{tag}_{uuid.uuid4().hex}.bin"
    mm = np.memmap(tmp_path, dtype=np.float16, mode="w+", shape=(n_samples, n_channels))
    stack.callback(mm._mmap.close)
    return CompactF16Array(mm, backing_path=str(tmp_path)), str(tmp_path), f"mmap_f16({nbytes_f16 / (1024**3):.1f}GB)"


def close_zca_buffer(arr, path_str: str | None = None, *, unlink: bool = True) -> None:
    """Safely close and unlink any memmap-backed ZCA buffer."""
    if isinstance(arr, CompactF16Array):
        arr.close(unlink=unlink)
    elif isinstance(arr, np.memmap):
        try:
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
        except Exception:
            pass
    if unlink and path_str:
        try:
            os.remove(path_str)
        except OSError:
            pass


def slice_to_gpu_f32(zca, s: int, e: int, device: torch.device, *, step: int = 1) -> torch.Tensor:
    """Copy a working slice to the device, retaining compact FP16 during transfer."""
    if isinstance(zca, CompactF16Array):
        raw = np.ascontiguousarray(zca._data[s:e:step])
    else:
        raw = np.ascontiguousarray(zca[s:e:step], dtype=np.float32)
    return device_block(raw, device)


@njit(parallel=True, nogil=True, cache=True)
def _gather_win_same_ch_numba(
    chunk: np.ndarray,
    rel_t: np.ndarray,
    orig_idx: np.ndarray,
    win_i: np.ndarray,
    ch_i: np.ndarray,
    out: np.ndarray,
) -> None:
    """GIL-free parallel direct scatter-gather from a time chunk into out[orig_idx, :, :]."""
    n_k = len(rel_t)
    w_len = len(win_i)
    c_k = len(ch_i)
    for k in prange(n_k):
        oi = orig_idx[k]
        t0 = rel_t[k]
        for j in range(w_len):
            ti = t0 + win_i[j]
            for c in range(c_k):
                out[oi, j, c] = chunk[ti, ch_i[c]]


@njit(parallel=True, nogil=True, cache=True)
def _gather_win_per_ev_ch_numba(
    chunk: np.ndarray,
    rel_t: np.ndarray,
    orig_idx: np.ndarray,
    win_i: np.ndarray,
    ch_mat: np.ndarray,
    out: np.ndarray,
) -> None:
    """GIL-free parallel direct scatter-gather with per-event channel list ch_mat[orig_idx]."""
    n_k = len(rel_t)
    w_len = len(win_i)
    c_k = ch_mat.shape[1]
    for k in prange(n_k):
        oi = orig_idx[k]
        t0 = rel_t[k]
        for j in range(w_len):
            ti = t0 + win_i[j]
            for c in range(c_k):
                out[oi, j, c] = chunk[ti, ch_mat[oi, c]]


def extract_windows_sequential(
    zca,
    ts: np.ndarray,
    ch_mat: np.ndarray,
    win: np.ndarray,
    *,
    chunk_samples: int = 131072,
    out_dtype: np.dtype | type | None = None,
    io_label: str = "windows",
) -> np.ndarray:
    """Time-sequential chunked multi-channel window extractor with GIL-free parallel Numba gather:
    eliminates random page faults and single-threaded NumPy fancy-index allocations."""
    ts_i = np.asarray(ts, dtype=np.int64)
    ch_i = np.ascontiguousarray(ch_mat, dtype=np.int64)
    win_i = np.ascontiguousarray(win, dtype=np.int64)
    n_ev = len(ts_i)
    w_len = len(win_i)
    if ch_i.ndim == 1:
        c_k = len(ch_i)
        same_ch = True
    else:
        c_k = int(ch_i.shape[1])
        same_ch = False
    is_f16 = isinstance(zca, CompactF16Array)
    out_dt = np.dtype(out_dtype) if out_dtype is not None else np.dtype(np.float32)
    out = np.empty((n_ev, w_len, c_k), dtype=out_dt)
    if n_ev == 0:
        return out
    n_samp = len(zca)
    is_memmap = isinstance(zca, np.memmap) or (is_f16 and isinstance(zca._data, np.memmap))
    use_numba_f32 = out_dt == np.float32
    use_numba_f16 = out_dt == np.float16

    def _run_numba_gather(src_: np.ndarray, rel_t_: np.ndarray, orig_idx_: np.ndarray) -> bool:
        if src_.dtype == np.float32 and use_numba_f32:
            if same_ch:
                _gather_win_same_ch_numba(src_, rel_t_, orig_idx_, win_i, ch_i, out)
            else:
                _gather_win_per_ev_ch_numba(src_, rel_t_, orig_idx_, win_i, ch_i, out)
            return True
        if src_.dtype == np.float16 and use_numba_f16:
            src_u16 = src_.view(np.uint16)
            out_u16 = out.view(np.uint16)
            if same_ch:
                _gather_win_same_ch_numba(src_u16, rel_t_, orig_idx_, win_i, ch_i, out_u16)
            else:
                _gather_win_per_ev_ch_numba(src_u16, rel_t_, orig_idx_, win_i, ch_i, out_u16)
            return True
        if src_.dtype == np.float16 and use_numba_f32:
            n_k_ = len(rel_t_)
            tmp_u16 = np.empty((n_k_, w_len, c_k), dtype=np.uint16)
            id_k = np.arange(n_k_, dtype=np.int64)
            src_u16 = src_.view(np.uint16)
            if same_ch:
                _gather_win_same_ch_numba(src_u16, rel_t_, id_k, win_i, ch_i, tmp_u16)
            else:
                ch_sub = np.ascontiguousarray(ch_i[orig_idx_], dtype=np.int64)
                _gather_win_per_ev_ch_numba(src_u16, rel_t_, id_k, win_i, ch_sub, tmp_u16)
            out[orig_idx_] = tmp_u16.view(np.float16).astype(np.float32)
            return True
        return False

    if (not is_memmap) and (n_ev * w_len * c_k * 8 < n_samp * int(zca.shape[1])):
        # RAM-backed direct parallel gather (avoids scanning unused chunks when n_ev is sparse!)
        src_arr = zca._data if is_f16 else zca
        if (
            isinstance(src_arr, np.ndarray)
            and src_arr.dtype in (np.float16, np.float32)
            and out_dt in (np.float16, np.float32)
        ):
            id_idx = np.arange(n_ev, dtype=np.int64)
            if _run_numba_gather(src_arr, ts_i, id_idx):
                return out
        if same_ch:
            return np.asarray(src_arr[ts_i[:, None, None] + win_i[None, :, None], ch_i[None, None, :]], dtype=out_dt)
        return np.asarray(src_arr[ts_i[:, None, None] + win_i[None, :, None], ch_i[:, None, :]], dtype=out_dt)
    pad_lo = max(0, int(-win_i.min()))
    pad_hi = max(0, int(win_i.max()))
    ord_t = np.argsort(ts_i, kind="mergesort")
    t_s = ts_i[ord_t]
    chunks_spec: list[tuple[int, int, int, int]] = []
    pos = 0
    while pos < n_ev:
        blk_s = int(t_s[pos])
        blk_e = min(n_samp, blk_s + int(chunk_samples))
        end = int(np.searchsorted(t_s, blk_e, side="left"))
        if end <= pos:
            end = pos + 1
        s0 = max(0, int(t_s[pos]) - pad_lo)
        e0 = min(n_samp, int(t_s[end - 1]) + pad_hi + 1)
        chunks_spec.append((s0, e0, pos, end))
        pos = end

    def _read_chunk(s0_: int, e0_: int) -> np.ndarray:
        if is_f16:
            return np.ascontiguousarray(zca._data[s0_:e0_])
        return np.asarray(zca[s0_:e0_], dtype=out_dt)

    def _scatter_chunk(chunk_: np.ndarray, rel_t_: np.ndarray, orig_idx_: np.ndarray) -> None:
        if _run_numba_gather(chunk_, rel_t_, orig_idx_):
            return
        if same_ch:
            g = chunk_[rel_t_[:, None, None] + win_i[None, :, None], ch_i[None, None, :]]
        else:
            g = chunk_[rel_t_[:, None, None] + win_i[None, :, None], ch_i[orig_idx_][:, None, :]]
        out[orig_idx_] = g if g.dtype == out_dt else g.astype(out_dt, copy=False)

    # Dense calls benefit from explicit reads. For a few scattered events, only
    # touch their mapped pages rather than copying all intervening time samples.
    if disk_source(zca) is not None and n_ev * w_len >= 0.15 * n_samp:
        with zca_blocks(zca, (c[:2] for c in chunks_spec), io_label) as blocks:
            for (s0, e0, p0, p1), chunk in zip(chunks_spec, blocks):
                _scatter_chunk(chunk, t_s[p0:p1] - s0, ord_t[p0:p1])
    else:
        for s0, e0, p0, p1 in chunks_spec:
            _scatter_chunk(_read_chunk(s0, e0), t_s[p0:p1] - s0, ord_t[p0:p1])
    record_io(zca, io_label, windows=n_ev, output_bytes=out.nbytes)
    return out
