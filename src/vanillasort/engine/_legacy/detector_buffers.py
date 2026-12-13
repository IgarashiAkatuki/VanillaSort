"""Pipeline detector tiles across two compute lanes and bounded pinned buffers."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch


def eligible(ctx, frames):
    tile = ctx.detector_batch * ctx.config["chunk_len"] * 8
    return (
        ctx.device.type == "cuda"
        and ctx.detector_execution == "streams2"
        and ctx.second_graph is not None
        and frames >= 2 * tile
        and not getattr(ctx, "_buffer_oom", False)
    )


class Columns:
    def __init__(self, columns):
        self.columns = columns

    def __len__(self):
        return len(self.columns[0])

    def copy_into(self, out, start, stop):
        for j, column in enumerate(self.columns):
            out[:, j] = column[start:stop]

    def __getitem__(self, part):
        return np.column_stack([column[part] for column in self.columns])


class DetectorCache:
    def __init__(self, base, stack):
        self.base, self.stack = base, stack

    def read(self, kind, channels):
        if kind != "detector":
            return self.base.read(kind, channels)
        return Columns(
            [self.stack.enter_context(self.base.channel(kind, ch)) for ch in channels]
        )

    def __getattr__(self, key):
        return getattr(self.base, key)


def bind_cache(detect, cache_type, attention="reference", *, resolve_attention=None, encoder_fp16=False):
    def run(
        context, cache, coords, channels, owners, precision, prob_cache, *args, **kwargs
    ):
        backend = attention if resolve_attention is None else resolve_attention(context)
        if prob_cache is not None and backend in ("flash2", "flash2-packed"):
            prob_cache.identity["detector_local_attention"] = (
                "flash2-2.8.3-sm120-local64-packed-v1" if backend == "flash2-packed" else "flash2-2.8.3-sm120-local64-v1"
            )
        elif prob_cache is not None:
            getattr(prob_cache, "identity", {}).pop("detector_local_attention", None)
        if prob_cache is not None:
            if encoder_fp16:
                prob_cache.identity["detector_encoder"] = "fp16-v1"
            else:
                getattr(prob_cache, "identity", {}).pop("detector_encoder", None)
        # A persistent probability cache hashes a contiguous voltage array before inference.
        if (
            prob_cache is not None
            or not eligible(context, cache.frames)
            or getattr(cache.read, "__func__", None) is not cache_type.read
        ):
            return detect(
                context,
                cache,
                coords,
                channels,
                owners,
                precision,
                prob_cache,
                *args,
                **kwargs,
            )
        with ExitStack() as stack:
            return detect(
                context,
                DetectorCache(cache, stack),
                coords,
                channels,
                owners,
                precision,
                prob_cache,
                *args,
                **kwargs,
            )

    return run


def _slot(tile, device):
    return SimpleNamespace(
        x=torch.empty((tile, 4), dtype=torch.float32, device=device),
        p=torch.empty(tile, dtype=torch.float32, device=device),
        valid=torch.empty(8, dtype=torch.bool, device=device),
        host_x=torch.empty((tile, 4), dtype=torch.float32, pin_memory=True),
        host_p=torch.empty(tile, dtype=torch.float32, pin_memory=True),
        host_valid=torch.empty(8, dtype=torch.bool, pin_memory=True),
        uploaded=torch.cuda.Event(),
        computed=[torch.cuda.Event(), torch.cuda.Event()],
        downloaded=torch.cuda.Event(),
    )


class Transfers:
    def __init__(self, tile, device):
        self.tile = tile
        self.upload = torch.cuda.Stream(device=device)
        self.download = torch.cuda.Stream(device=device)
        self.slots = [_slot(tile, device) for _ in range(2)]

    def submit(self, s, ctx, coords, signal, start, stop, precision):
        chunk, batch = ctx.config["chunk_len"], ctx.detector_batch
        length = stop - start
        host = s.host_x.numpy()[:length]
        if isinstance(signal, Columns):
            signal.copy_into(host, start, stop)
        else:
            np.copyto(host, signal[start:stop])
        with torch.cuda.stream(self.upload):
            s.x[:length].copy_(s.host_x[:length], non_blocking=True)
            s.uploaded.record()
        data = s.x[:length].view(-1, chunk, 4)
        output = s.p[:length].view(-1, chunk)
        checks = (len(data) + batch - 1) // batch
        lanes = (
            (torch.cuda.current_stream(ctx.device), ctx.detector),
            (ctx.second_stream, ctx.second_graph),
        )
        with precision:
            for lane, (stream, graph) in enumerate(lanes):
                with torch.cuda.stream(stream):
                    stream.wait_event(s.uploaded)
                    for j in range(lane, checks, 2):
                        i = j * batch
                        x = data[i : i + batch]
                        logits = graph(x, coords.expand(len(x), -1, -1))
                        if logits.shape != (len(x), chunk):
                            raise ValueError("Invalid detector output shape")
                        output[i : i + batch].copy_(logits.float().sigmoid())
                        s.valid[j].copy_(torch.isfinite(logits).all())
                    s.computed[lane].record()
        with torch.cuda.stream(self.download):
            for event in s.computed:
                self.download.wait_event(event)
            s.host_p[:length].copy_(s.p[:length], non_blocking=True)
            s.host_valid[:checks].copy_(s.valid[:checks], non_blocking=True)
            s.downloaded.record()
        s.length, s.checks = length, checks

    @staticmethod
    def finish(s):
        s.downloaded.synchronize()
        if not s.host_valid[: s.checks].numpy().all():
            raise ValueError("Non-finite detector output")
        # The producer owns the pinned buffer. Consumers may retain a yielded block.
        return s.host_p[: s.length].numpy().copy()


@torch.inference_mode()
def probabilities(original, policy, report, ctx, signal, xy, mode):
    if not eligible(ctx, len(signal)):
        yield from original(ctx, signal, xy, mode)
        return
    source_key = "column_reads" if isinstance(signal, Columns) else "array_reads"
    report[source_key] = report.get(source_key, 0) + 1
    chunk, batch = ctx.config["chunk_len"], ctx.detector_batch
    tile = chunk * batch * 8
    end = len(signal) // chunk * chunk
    committed = 0
    # Capture both graphs on the native path before any asynchronous tile is in flight.
    graphs = (ctx.detector, ctx.second_graph)
    if any(g.graph is None for g in graphs):
        for values in original(ctx, signal[:tile], xy, mode):
            committed += len(values)
            yield values
        if (
            ctx.detector_batch != batch
            or ctx.second_graph is not graphs[1]
            or any(g.graph is None or g.disabled for g in graphs)
        ):
            yield from original(ctx, signal[committed:], xy, mode)
            return
    ring = getattr(ctx, "_transfer_buffers", None)
    try:
        if ring is None or ring.tile != tile:
            ring = Transfers(tile, ctx.device)
            ctx._transfer_buffers = ring
        coords = torch.from_numpy(xy).unsqueeze(0).to(ctx.device)
        main = torch.cuda.current_stream(ctx.device)
        # The buffers and geometry were allocated on main. Establish ordering before reuse.
        ring.upload.wait_stream(main)
        ctx.second_stream.wait_stream(main)
        pending = None
        try:
            for i, start in enumerate(range(committed, end, tile)):
                slot = ring.slots[i % 2]
                ring.submit(
                    slot,
                    ctx,
                    coords,
                    signal,
                    start,
                    min(end, start + tile),
                    policy(mode, ctx.device),
                )
                if pending is not None:
                    values = ring.finish(pending)
                    committed += len(values)
                    report["tiles"] += 1
                    yield values
                pending = slot
            if pending is not None:
                values = ring.finish(pending)
                committed += len(values)
                report["tiles"] += 1
                yield values
        finally:
            # Also release safely when the generator is closed early or a submission fails.
            ring.upload.synchronize()
            ctx.second_stream.synchronize()
            main.synchronize()
            ring.download.synchronize()
    except torch.cuda.OutOfMemoryError:
        ctx._transfer_buffers = ring = slot = pending = None
        ctx._buffer_oom = True
        report["oom_fallbacks"] += 1
    if getattr(ctx, "_buffer_oom", False):
        torch.cuda.empty_cache()
    if committed < len(signal):
        # The native path retains the original final short-window and OOM behavior.
        yield from original(ctx, signal[committed:], xy, mode)
