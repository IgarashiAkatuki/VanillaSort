"""Read bounded batches and prefetch whitened signals."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def disk_source(zca):
    """Only reopen the exact native, complete file produced by alloc_zca_buffer."""
    a = getattr(zca, "_data", None)
    if not isinstance(a, np.memmap) or not getattr(zca, "_backing_path", None):
        return None
    if (
        a.dtype != np.float16
        or a.ndim != 2
        or not a.flags.c_contiguous
        or a.offset != 0
        or a.mode == "c"
        or isinstance(a.base, np.ndarray)
    ):
        return None
    return a


def record_io(zca, name, **counters):
    stats = getattr(zca, "io_stats", None)
    if stats is not None:
        dst = stats.setdefault(name, {})
        for key, value in counters.items():
            dst[key] = dst.get(key, 0) + value


def verifier_io_summary(io, budget_gib):
    """Report actual P2 reuse separately from the requested limit and P3 hits."""
    rounds = [io.get("raw", {}).get(k, {}) for k in ("verify_p1", "verify_p2", "verify_rescue")]
    hits = sum(r.get("reused_blocks", 0) for r in rounds)
    return {
        "limit_gib": budget_gib,
        "reused_blocks": hits,
        "streamed_blocks": sum(r.get("blocks", 0) for r in rounds),
        "reused_bytes": sum(r.get("reused_bytes", 0) for r in rounds),
        "file_bytes": sum(r.get("file_bytes", 0) for r in rounds),
    }


def disk_counters():
    """System-wide physical drive counters, distinct from application read requests."""
    try:
        import psutil

        return {k: (v.read_bytes, v.write_bytes) for k, v in psutil.disk_io_counters(perdisk=True).items()}
    except (ImportError, OSError, AttributeError, RuntimeError, NotImplementedError):
        return {}


def _read_exact(handle, offset, dst):
    handle.seek(offset)
    view = memoryview(dst).cast("B")
    while view:
        count = handle.readinto(view)
        if not count:
            raise EOFError(f"Truncated ZCA file at byte {handle.tell()}")
        view = view[count:]


def cache_zca_prefix(zca, limit_gib):
    """Reserve an opt-in FP16 prefix for immutable, disk-backed Stage 6 data.

    The first contiguous scan fills it from existing host buffers. Limit the
    reservation to 25% of currently available RAM and leave at least 12 GiB.
    """
    mm = disk_source(zca)
    if mm is None or not (limit_gib > 0 and np.isfinite(limit_gib)):
        return
    if zca._read_prefix is not None or zca._pending_prefix is not None:
        return
    try:
        import psutil

        available = int(psutil.virtual_memory().available)
    except (ImportError, OSError, AttributeError, NotImplementedError, RuntimeError):
        return
    row_bytes = mm.shape[1] * mm.itemsize
    size = min(limit_gib * (1 << 30), available // 4, available - (12 << 30), mm.nbytes)
    if size < row_bytes:
        return
    try:
        zca._pending_prefix = np.empty((int(size // row_bytes), mm.shape[1]), dtype=mm.dtype)
    except MemoryError:
        return


def device_block(block: np.ndarray, device: torch.device) -> torch.Tensor:
    """Return an independent FP32 working block for in-place spike subtraction."""
    # A same-device .to("cpu") would alias the original whitened NumPy signal.
    if device.type == "cpu":
        return torch.tensor(block, device=device, dtype=torch.float32)
    return torch.from_numpy(block).to(device, non_blocking=True).float()


@contextmanager
def zca_blocks(zca, spans, label, *, device=None, chunk_fn=None, keep_fp16=False):
    """Yield an iterator of FP32 device tensors or raw host slices (valid until next).

    Two outstanding reads, three slots. Each slot owns a file position. A CUDA
    event guards reuse of pinned memory; record_stream guards device storage.
    Entry requires a finished writer. The producer never changes span order,
    padding, or the boundaries used for the numerical operations. For OMP reuse
    keep_fp16 exposes the original disk tensor before its usual FP32 promotion.
    """
    ranges = list(spans)
    mm = disk_source(zca) if chunk_fn is None else None
    if mm is None or not ranges:
        src = getattr(zca, "_data", zca)

        def fallback():
            for s, e in ranges:
                if chunk_fn is not None:
                    block = np.ascontiguousarray(chunk_fn(s, e), dtype=np.float32)
                else:
                    block = np.ascontiguousarray(src[s:e], dtype=None if src is not zca else np.float32)
                if device is None:
                    yield block
                else:
                    yield device_block(block, device)

        yield fallback()
        return

    rows, cols = mm.shape
    if any(not (0 <= s < e <= rows) for s, e in ranges):
        raise ValueError("Invalid ZCA read range")
    depth = min(2, len(ranges))
    slots = min(depth + 1, len(ranges))
    height = max(e - s for s, e in ranges)
    row_bytes = cols * mm.itemsize
    use_cuda = device is not None and device.type == "cuda"
    read_wait = 0.0
    count = requested = hits = 0
    prefix = getattr(zca, "_read_prefix", None)
    prefix_rows = len(prefix) if prefix is not None else 0
    wait_events = []
    started = perf_counter()
    with ExitStack() as stack:
        handles = [stack.enter_context(Path(mm.filename).open("rb", buffering=0)) for _ in range(slots)]
        buffers = []
        if use_cuda:
            try:
                for _ in range(slots):
                    buffers.append(torch.empty((height, cols), dtype=torch.float16, pin_memory=True))
            except RuntimeError:
                # A memory-constrained host can still use synchronous transfers.
                buffers.clear()
                use_cuda = False
        arrays = (
            [buf.numpy() for buf in buffers]
            if use_cuda
            else [np.empty((height, cols), np.float16) for _ in range(slots)]
        )
        streams = [torch.cuda.Stream(device=device) for _ in range(slots)] if use_cuda else []
        ready = [None] * slots
        consumer = torch.cuda.current_stream(device) if use_cuda else None

        def produce(i):
            slot = i % slots
            s, e = ranges[i]
            if ready[slot] is not None:
                ready[slot].synchronize()
            array = arrays[slot][: e - s]
            split = min(e, max(s, prefix_rows))
            if s < split:
                array[: split - s] = prefix[s:split]
            if split < e:
                _read_exact(handles[slot], int(split) * row_bytes, array[split - s :])
            if not use_cuda:
                return array, None
            stream = streams[slot]
            with torch.cuda.stream(stream):
                tensor = buffers[slot][: e - s].to(device, non_blocking=True)
                event = stream.record_event()
                ready[slot] = event
            return tensor, event

        def consume(pool):
            nonlocal read_wait, count, requested, hits
            # A gap or an early exit must never publish an incomplete prefix.
            fill = getattr(zca, "_pending_prefix", None)
            covered = 0
            copy_s = 0.0
            pending = deque(pool.submit(produce, i) for i in range(depth))
            for i, (s, e) in enumerate(ranges):
                if use_cuda:
                    before = torch.cuda.Event(enable_timing=True)
                    before.record(consumer)
                t = perf_counter()
                block, done = pending.popleft().result()
                read_wait += perf_counter() - t
                if i + depth < len(ranges):
                    pending.append(pool.submit(produce, i + depth))
                if fill is not None:
                    if s > covered or zca._pending_prefix is not fill:
                        fill = None
                    elif e > covered:
                        # The slot is not reused until the next iteration.
                        stop = min(e, len(fill))
                        t = perf_counter()
                        fill[covered:stop] = arrays[i % slots][covered - s : stop - s]
                        copy_s += perf_counter() - t
                        covered = stop
                        if covered == len(fill):
                            fill.flags.writeable = False
                            zca._read_prefix = fill
                            zca._pending_prefix = None
                            record_io(zca, "prefix_fill", file_bytes=0, cached_bytes=fill.nbytes, elapsed_s=copy_s)
                            fill = None
                count += 1
                requested += int(e - s) * row_bytes
                hits += int(max(0, min(e, prefix_rows) - s)) * row_bytes
                if done is not None:
                    consumer.wait_event(done)
                    after = torch.cuda.Event(enable_timing=True)
                    after.record(consumer)
                    wait_events.append((before, after))
                    block.record_stream(consumer)
                    yield block if keep_fp16 else block.float()
                elif device is not None:
                    transferred = torch.from_numpy(block).to(device)
                    yield transferred if keep_fp16 else transferred.float()
                    del transferred
                else:
                    yield block
                del block

        try:
            with ThreadPoolExecutor(max_workers=depth, thread_name_prefix="zca-read") as pool:
                it = consume(pool)
                try:
                    yield it
                finally:
                    it.close()
        finally:
            for event in ready:
                if event is not None:
                    event.synchronize()
            # Measure the gap visible on the compute stream, including waiting
            # for the next producer. Resolve timings only once per scan.
            if wait_events:
                wait_events[-1][1].synchronize()
            gpu_wait = sum(a.elapsed_time(b) for a, b in wait_events) * 1e-3
            record_io(
                zca,
                label,
                calls=1,
                blocks=count,
                requested_bytes=requested,
                cache_bytes=hits,
                file_bytes=requested - hits,
                gpu_wait_s=gpu_wait,
                wait_s=read_wait,
                elapsed_s=perf_counter() - started,
            )
