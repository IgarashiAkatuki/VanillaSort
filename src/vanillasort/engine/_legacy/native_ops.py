"""Inference-only replacements for the measured CPU hot paths."""

from functools import lru_cache
from collections import OrderedDict
from threading import Lock
from weakref import ref
import numpy as np
from numba import njit, literal_unroll
from scipy.signal import butter, sosfilt_zi, iirnotch, filtfilt
from scipy.signal._arraytools import odd_ext


@lru_cache(maxsize=32)
def _coefficients(fs, order, low, high, notch):
    sos = butter(order, (low, high), btype="bandpass", fs=fs, output="sos")
    edge = 3 * (
        2 * len(sos)
        + 1
        - min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0))
    )
    return (
        sos,
        np.ascontiguousarray(sosfilt_zi(sos)),
        edge,
        iirnotch(60.0, 30.0, fs=fs) if notch else None,
    )


def _make_sos(stages):
    # Each generated specialization has a fixed section count. LLVM may keep
    # the biquad delay registers in registers. FP contraction stays disabled.
    @njit(nogil=True, cache=True)
    def apply(x, sos, zi, edge):
        state = zi * np.float64(x[0])
        temp = np.empty(len(x), np.float64)
        for i in range(len(x)):
            value = np.float64(x[i])
            for k in literal_unroll(stages):
                y = sos[k, 0] * value + state[k, 0]
                state[k, 0] = sos[k, 1] * value - sos[k, 4] * y + state[k, 1]
                state[k, 1] = sos[k, 2] * value - sos[k, 5] * y
                value = y
            temp[i] = value
        state = zi * temp[-1]
        result = np.empty(len(x) - 2 * edge, np.float32)
        for i in range(len(x) - 1, -1, -1):
            value = temp[i]
            for k in literal_unroll(stages):
                y = sos[k, 0] * value + state[k, 0]
                state[k, 0] = sos[k, 1] * value - sos[k, 4] * y + state[k, 1]
                state[k, 1] = sos[k, 2] * value - sos[k, 5] * y
                value = y
            if edge <= i < len(x) - edge:
                result[i - edge] = value
        return result

    return apply


_sos = {n: _make_sos(tuple(range(n))) for n in (3, 5)}


def filtered(original, raw, fs, config):
    order = config["order"]
    if (
        raw.ndim != 2
        or raw.shape[1] != 1
        or raw.dtype != np.float32
        or order not in _sos
    ):
        return original(raw, fs, config)
    sos, zi, edge, notch = _coefficients(
        fs, order, config["low"], config["high"], config["notch"]
    )
    if len(raw) <= edge:
        return original(raw, fs, config)
    x = odd_ext(raw[:, 0], edge)
    y = _sos[order](x, sos, zi, edge)[:, None]
    if notch is not None:
        y = filtfilt(*notch, y, axis=0).astype(np.float32)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite filter output")
    return y


def waveform_median(waves):
    packed = np.array(waves.reshape(len(waves), -1).T, order="C", copy=True)
    return np.median(packed, axis=-1, overwrite_input=True).reshape(waves.shape[1:])


def template_reader(original, stats):
    """Cache medians for identical integer sample/channel selections on one voltage array."""
    cache = OrderedDict()
    limit = 64 * 1024**2
    lock = Lock()
    active = None
    used = 0
    stats.update(template_calls=0, template_hits=0)

    def cached(signal, times, channels):
        nonlocal active, used
        key = (
            np.asarray(times, dtype=np.int64).tobytes(),
            np.asarray(channels, dtype=np.int64).tobytes(),
        )
        with lock:
            stats["template_calls"] += 1
            if active is None or active() is not signal:
                active, used = ref(signal), 0
                cache.clear()
            if key in cache:
                template, bounds, _ = cache[key]
                cache.move_to_end(key)
                stats["template_hits"] += 1
                return template.copy(), bounds
        template, bounds = median_template(
            original.__globals__, signal, times, channels
        )
        size = template.nbytes + sum(map(len, key)) + 256
        with lock:
            if active() is signal and key not in cache and size < limit:
                while used + size > limit:
                    used -= cache.popitem(last=False)[1][2]
                cache[key] = (template.copy(), bounds, size)
                used += size
        return template, bounds

    return cached


def median_template(reference, signal, times, channels):
    # Preserve BLAS, shifts, centering and the sparse-template amplitude bounds.
    before, after = reference["BEFORE"], reference["AFTER"]
    width = before + after
    pad = 6
    valid = times[(times >= before + pad) & (times + after + pad <= len(signal))]
    if not len(valid):
        return np.zeros((width, len(channels)), np.float32), (0.6, 1.5)
    ticks = valid[:, None] + np.arange(-before - pad, after + pad)
    channels = np.asarray(channels)
    if (
        len(channels)
        and np.array_equal(
            channels, np.arange(channels[0], channels[0] + len(channels))
        )
        and 0 <= channels[0]
        and channels[-1] < signal.shape[1]
    ):
        # Advanced time indexing already makes a private array. A channel slice
        # copies a contiguous ADC row instead of doing one gather per contact.
        waves = signal[ticks, slice(channels[0], channels[-1] + 1)]
    else:
        waves = signal[ticks[..., None], channels]
    waves -= waves.mean(axis=1, keepdims=True)
    seed = waveform_median(waves)
    offset = (
        int(
            np.argmax(np.max(np.abs(seed[before + pad - 4 : before + pad + 5]), axis=1))
        )
        - 4
        + pad
    )
    ref = seed[offset : offset + width]
    top = np.argsort(np.sum(ref**2, axis=0))[-min(4, len(channels)) :]
    local = np.ascontiguousarray(waves[:, :, top])
    target = np.ascontiguousarray(ref[:, top]).ravel()
    dots = np.column_stack(
        [
            local[:, i : i + width].reshape(len(waves), -1) @ target
            for i in range(2 * pad + 1)
        ]
    )
    best = dots.argmax(axis=1)
    aligned = waves[np.arange(len(waves))[:, None], best[:, None] + np.arange(width)]
    template = waveform_median(aligned)
    template -= template.mean(axis=0, keepdims=True)
    template = (
        template * reference["tukey"](width, 0.18).astype("float32")[:, None]
    ).astype("float32")
    selected = reference["sparse_template"](template)
    amps = np.einsum("ntc,tc->n", aligned, selected) / max(
        1e-8, float(np.sum(selected**2))
    )
    center = np.median(amps)
    spread = max(0.13, 3.2 * 1.4826 * np.median(np.abs(amps - center)))
    return template, (
        np.clip(center - spread, 0.52, 0.9),
        np.clip(center + spread, 1.12, 1.8),
    )
