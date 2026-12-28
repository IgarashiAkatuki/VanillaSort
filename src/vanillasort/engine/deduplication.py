"""Remove repeated detections of the same unit."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _dedup_same_unit_sorted_numba(t_u: np.ndarray, u_u: np.ndarray, a_u: np.ndarray, dt: int) -> np.ndarray:
    n = len(t_u)
    keep = np.ones(n, dtype=np.bool_)
    if n <= 1:
        return keep
    last_idx = 0
    for i in range(1, n):
        if u_u[i] == u_u[last_idx] and (t_u[i] - t_u[last_idx]) <= dt:
            if a_u[i] > a_u[last_idx]:
                keep[last_idx] = False
                last_idx = i
            else:
                keep[i] = False
        else:
            last_idx = i
    return keep


def remove_same_unit_duplicates(
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    dt: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Kilosort4 postprocessing-inspired within-unit duplicate spike removal (keeps higher-amp spike within <= dt)."""
    n = len(times)
    if n <= 1:
        return times, units, amps, 0
    ord_tu = np.lexsort((times, units))
    keep_s = _dedup_same_unit_sorted_numba(
        np.ascontiguousarray(times[ord_tu], dtype=np.int64),
        np.ascontiguousarray(units[ord_tu], dtype=np.int32),
        np.ascontiguousarray(amps[ord_tu], dtype=np.float32),
        int(dt),
    )
    n_drop = int(n - int(keep_s.sum()))
    if n_drop == 0:
        return times, units, amps, 0
    keep_orig = np.empty(n, dtype=bool)
    keep_orig[ord_tu] = keep_s
    return times[keep_orig], units[keep_orig], amps[keep_orig], n_drop
