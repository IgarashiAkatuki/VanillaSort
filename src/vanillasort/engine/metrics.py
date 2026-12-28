"""Compute waveform similarities, refractory statistics and correlograms."""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.special import gammainc
from scipy.stats import poisson

# =============================================================================
# Refractory / Bimodal Split & Template Cosine Helpers
# =============================================================================


@njit(cache=True, nogil=True)
def _count_ref_pairs_numba(ts_sorted: np.ndarray, ref_samp: int) -> int:
    """O(N) two-pointer count of all pairs (i < j) with ts[j] - ts[i] <= ref_samp."""
    n = len(ts_sorted)
    tot = 0
    hi = 0
    for i in range(n):
        lim = ts_sorted[i] + ref_samp
        if hi <= i:
            hi = i + 1
        while hi < n and ts_sorted[hi] <= lim:
            hi += 1
        tot += hi - i - 1
    return tot


def refractory_stats(times: np.ndarray, fs: float, duration_s: float, ref_ms: float = 1.5) -> tuple[int, float, float]:
    """Return (n_ref_pairs, contamination_ratio, poisson_pvalue_under_15pct_contam)."""
    n = len(times)
    if n < 5 or duration_s <= 0:
        return 0, 0.0, 1.0
    ts = np.sort(np.asarray(times, dtype=np.int64))
    ref_samp = int(round(ref_ms * 1e-3 * fs))
    n_ref = int(_count_ref_pairs_numba(ts, ref_samp))
    lam_full = float(n) * float(n - 1) * (ref_ms * 1e-3) / max(duration_s, 1.0)
    contam = float(n_ref) / max(lam_full, 1e-6)
    # Exact Poisson survival tail: P(X >= n_ref | mu = 0.15 * lam_full) == gammainc(n_ref, mu) (36x faster than scipy.stats.poisson.sf!)
    pval = float(gammainc(n_ref, max(0.15 * lam_full, 1e-6))) if n_ref > 0 else 1.0
    return n_ref, contam, pval


@njit(cache=True, nogil=True)
def _best_lag_cosine_numba(t_a: np.ndarray, t_b: np.ndarray, max_lag: int) -> tuple[float, int, float]:
    W = t_a.shape[0]
    C = t_a.shape[1]
    na2 = 0.0
    nb2 = 0.0
    for w in range(W):
        for c in range(C):
            va = float(t_a[w, c])
            vb = float(t_b[w, c])
            na2 += va * va
            nb2 += vb * vb
    na = math.sqrt(na2)
    nb = math.sqrt(nb2)
    if na < 1e-6 or nb < 1e-6:
        return 0.0, 0, 99.0
    inv_ab = 1.0 / (na * nb)
    best_c = -1.0
    best_lag = 0
    for lag in range(-max_lag, max_lag + 1):
        dot = 0.0
        if lag >= 0:
            for w in range(W - lag):
                wa = w + lag
                for c in range(C):
                    dot += float(t_a[wa, c]) * float(t_b[w, c])
        else:
            ml = -lag
            for w in range(W - ml):
                wb = w + ml
                for c in range(C):
                    dot += float(t_a[w, c]) * float(t_b[wb, c])
        c_val = dot * inv_ab
        if c_val > best_c:
            best_c = c_val
            best_lag = lag
    rat = (na / nb) if na >= nb else (nb / na)
    return best_c, best_lag, rat


@njit(cache=True, nogil=True)
def best_lag_cosine_ch(
    t_a: np.ndarray,
    ch_a: np.ndarray,
    t_b: np.ndarray,
    ch_b: np.ndarray,
    max_lag: int = 12,
) -> tuple[float, int, float]:
    """Zero-allocation exact union-channel max-lag cosine & norm ratio directly on sparse supports."""
    W = t_a.shape[0]
    Ca = t_a.shape[1]
    Cb = t_b.shape[1]
    na2 = 0.0
    for w in range(W):
        for c in range(Ca):
            v = float(t_a[w, c])
            na2 += v * v
    nb2 = 0.0
    for w in range(W):
        for c in range(Cb):
            v = float(t_b[w, c])
            nb2 += v * v
    na = math.sqrt(na2)
    nb = math.sqrt(nb2)
    if na < 1e-6 or nb < 1e-6:
        return 0.0, 0, 99.0
    # Match overlapping channels (Ca, Cb <= 24)
    idx_a = np.empty(Ca, dtype=np.int32)
    idx_b = np.empty(Ca, dtype=np.int32)
    n_ov = 0
    for ia in range(Ca):
        ca_v = ch_a[ia]
        for ib in range(Cb):
            if ch_b[ib] == ca_v:
                idx_a[n_ov] = ia
                idx_b[n_ov] = ib
                n_ov += 1
                break
    rat = (na / nb) if na >= nb else (nb / na)
    if n_ov == 0:
        return 0.0, 0, rat
    inv_ab = 1.0 / (na * nb)
    best_c = -1.0
    best_lag = 0
    for lag in range(-max_lag, max_lag + 1):
        dot = 0.0
        if lag >= 0:
            for w in range(W - lag):
                wa = w + lag
                for m in range(n_ov):
                    dot += float(t_a[wa, idx_a[m]]) * float(t_b[w, idx_b[m]])
        else:
            ml = -lag
            for w in range(W - ml):
                wb = w + ml
                for m in range(n_ov):
                    dot += float(t_a[w, idx_a[m]]) * float(t_b[wb, idx_b[m]])
        c_val = dot * inv_ab
        if c_val > best_c:
            best_c = c_val
            best_lag = lag
    return best_c, best_lag, rat


def best_lag_cosine(t_a: np.ndarray, t_b: np.ndarray, max_lag: int = 4) -> tuple[float, int, float]:
    """Compute max cosine similarity over lags [-max_lag..+max_lag] and amplitude norm ratio."""
    return _best_lag_cosine_numba(
        np.ascontiguousarray(t_a, dtype=np.float32),
        np.ascontiguousarray(t_b, dtype=np.float32),
        int(max_lag),
    )


def _valley_ratio_1d(p0: np.ndarray, p1: np.ndarray) -> tuple[float, float]:
    """Compute (d_prime, valley_ratio) along 1D projection of two clusters.
    valley_ratio = min_density_between_modes / min(mode0_density, mode1_density).
    Unimodal Gaussian split has valley_ratio ~ 0.85..1.0; two distinct modes have valley_ratio < 0.50.
    """
    m0, m1 = float(p0.mean()), float(p1.mean())
    s_pool = math.sqrt(0.5 * (float(np.var(p0)) + float(np.var(p1))) + 1e-8)
    d_prime = abs(m1 - m0) / s_pool
    if abs(m1 - m0) < 1e-6 or (len(p0) + len(p1)) < 16:
        return d_prime, 1.0
    lo_m, hi_m = (m0, m1) if m0 < m1 else (m1, m0)
    span = hi_m - lo_m
    # Equal-area normalized 13-bin PDFs spanning [lo_m - 0.15*span, hi_m + 0.15*span]
    # (prevents a 2000-spike background blob from drowning out a 70-spike rare neuron's mode!)
    edges = np.linspace(lo_m - 0.15 * span, hi_m + 0.15 * span, 14)
    h0, _ = np.histogram(p0, bins=edges)
    h1, _ = np.histogram(p1, bins=edges)
    h = 0.5 * (h0.astype(np.float64) / max(len(p0), 1) + h1.astype(np.float64) / max(len(p1), 1))
    # 3-tap [0.2, 0.6, 0.2] smooth to avoid empty-bin noise on small clusters
    hs = h.copy()
    hs[1:-1] = 0.2 * h[:-2] + 0.6 * h[1:-1] + 0.2 * h[2:]
    # Left mode peak around bins [0..3], right mode peak around bins [-4..], interior valley in [3..-3]
    pk_l = float(np.max(hs[:4]))
    pk_r = float(np.max(hs[-4:]))
    if min(pk_l, pk_r) <= 1e-6:
        return d_prime, 1.0
    val = float(np.min(hs[3:-3]))
    return d_prime, float(val / min(pk_l, pk_r))


@njit(cache=True, nogil=True)
def _compute_ccg_halfms_numba(
    st1_s: np.ndarray,
    st2_s: np.ndarray,
    tbin: float,
    nbins: int,
) -> np.ndarray:
    """Fast O(N) two-pointer CCG histogram (inspired by kilosort/CCG.py) for sorted trains in seconds."""
    dt = nbins * tbin
    K = np.zeros(2 * nbins + 1, dtype=np.float64)
    n1 = len(st1_s)
    n2 = len(st2_s)
    if n1 == 0 or n2 == 0:
        return K
    ilow = 0
    ihigh = 0
    for j in range(n2):
        t2 = st2_s[j]
        hi_t = t2 + dt
        lo_t = t2 - dt
        while ihigh < n1 and st1_s[ihigh] <= hi_t:
            ihigh += 1
        while ilow < n1 and st1_s[ilow] <= lo_t:
            ilow += 1
        if ilow >= n1:
            break
        if st1_s[ilow] > hi_t:
            continue
        for k in range(ilow, ihigh):
            ibin = int(math.floor((t2 - st1_s[k]) / tbin + 0.5))
            idx = ibin + nbins
            if 0 <= idx <= 2 * nbins:
                K[idx] += 1.0
    return K


def ks4_ccg_metrics(
    t1_samp: np.ndarray,
    t2_samp: np.ndarray,
    fs: float,
    *,
    censor_ms: float = 0.75,
    max_ref_ms: float = 5.0,
    same_train: bool = False,
) -> tuple[bool, bool, float, float]:
    """Kilosort4-inspired multi-width local-shoulder-normalized ACG/CCG test (0.5ms bins, +/-500ms).
    Normalizes against max(far[250..500ms], local_shoulder[10..50ms]) so UP/DOWN cortical states
    never distort contamination, while censoring |dt|<=censor_ms (past OMP's 0.67ms WtW dead-time!).
    Returns (is_refractory, cross_refractory, R12, Q12).
    """
    if len(t1_samp) < 6 or len(t2_samp) < 6:
        return False, False, 1.0, 1.0
    st1 = np.sort(np.asarray(t1_samp, dtype=np.float64)) / float(fs)
    st2 = st1 if same_train else (np.sort(np.asarray(t2_samp, dtype=np.float64)) / float(fs))
    T = max(float(st1[-1]), float(st2[-1])) - min(float(st1[0]), float(st2[0]))
    if T <= 1.0:
        return False, False, 1.0, 1.0

    tbin = 0.5e-3
    nbins = 1000  # +/-500 ms
    K = _compute_ccg_halfms_numba(st1, st2, tbin, nbins)

    norm_f = tbin * float(len(st1)) * float(len(st2)) / T
    if norm_f <= 1e-12:
        return False, False, 1.0, 1.0

    # Far baseline (+/-250..500ms) and local shoulder baseline (+/-10..50ms)
    far_sum = float(K[1:500].sum() + K[1500:2000].sum())
    n_far = 999
    sh1_sum = float(K[900:980].sum())  # -50..-10ms
    sh2_sum = float(K[1020:1100].sum())  # +10..+50ms
    n_sh = 80

    R00 = far_sum / (n_far * norm_f)
    R1 = sh1_sum / (n_sh * norm_f)
    R2 = sh2_sum / (n_sh * norm_f)
    R01 = max(R1, R2)
    R_base = max(R00, R01)
    if R_base <= 1e-10:
        return False, False, 1.0, 1.0

    # Expected count per 0.5ms bin on one side under local/far baseline
    Q00 = max(sh1_sum / n_sh, sh2_sum / n_sh, far_sum / n_far)
    # Exact floor so censor_ms=0.75 -> c_bins=1 -> censors [-0.75, +0.75]ms (bins -1, 0, +1)
    # rather than Python round(1.5)==2 which accidentally blinded [0.75, 1.25]ms!
    c_bins = max(1, int(math.floor(censor_ms / 0.5)))
    max_i = max(c_bins + 2, int(round(max_ref_ms / 0.5)))
    best_sig_r = 1e9
    best_sig_q = 1.0
    best_any_r = 1e9
    best_any_q = 1.0
    is_ref = False
    cross_ref = False
    for i in range(c_bins + 1, max_i + 1):
        w_side = i - c_bins
        cnt_i = float(K[nbins - i : nbins - c_bins].sum() + K[nbins + c_bins + 1 : nbins + i + 1].sum())
        ri = (cnt_i / (2.0 * w_side * norm_f)) / R_base
        lam_side = Q00 * float(w_side)
        if same_train:
            q_i = float(poisson.cdf(int(round(0.5 * cnt_i)), max(lam_side, 1e-9))) if lam_side >= 0.5 else 1.0
        else:
            q_i = float(poisson.cdf(int(round(cnt_i)), max(2.0 * lam_side, 1e-9))) if (2.0 * lam_side) >= 1.0 else 1.0
        if ri < 0.20 and q_i < 0.20:
            is_ref = True
        if ri < 0.25 and q_i < 0.02:
            cross_ref = True
        # Pick the sharpest refractory dip (min ri) among statistically significant windows (q_i < 0.02)
        # so long-recording high-N pairs never overwrite a clean narrow dip with a wider dirtier window.
        if q_i < 0.02:
            if (ri < best_sig_r - 1e-9) or (abs(ri - best_sig_r) <= 1e-9 and q_i < best_sig_q):
                best_sig_r = float(ri)
                best_sig_q = float(q_i)
        if (ri < best_any_r - 1e-9) or (abs(ri - best_any_r) <= 1e-9 and q_i < best_any_q):
            best_any_r = float(ri)
            best_any_q = float(q_i)

    if best_sig_r < 1e8:
        R12 = float(best_sig_r)
        Q12 = float(best_sig_q)
    else:
        R12 = float(best_any_r) if best_any_r < 1e8 else 1.0
        Q12 = float(best_any_q)
    return is_ref, cross_ref, R12, Q12


def balanced_fisher_lda_bimod(X0: np.ndarray, X1: np.ndarray) -> tuple[float, float, float]:
    """Kilosort4 swarmsplitter-inspired class-balanced Ridge Fisher LDA projection + 1D bimodal valley score.
    Returns (d_prime, valley_ratio, ks4_bimod_score) where ks4_bimod_score in [0, 1] (>0.58 = clear bimodal split)."""
    n0, n1 = len(X0), len(X1)
    if n0 < 6 or n1 < 6:
        return 0.0, 1.0, 0.0
    a0 = X0[np.linspace(0, n0 - 1, min(n0, 2000), dtype=int)].astype(np.float64)
    a1 = X1[np.linspace(0, n1 - 1, min(n1, 2000), dtype=int)].astype(np.float64)
    Xs_raw = np.vstack([a0, a1])
    mu = Xs_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(Xs_raw.std(axis=0, keepdims=True), 1e-4)
    Xs_n = (Xs_raw - mu) / sd
    n_tot, d = Xs_n.shape
    Xs = np.hstack([Xs_n, np.ones((n_tot, 1), dtype=np.float64)])
    y = np.empty(n_tot, dtype=np.float64)
    y[: len(a0)] = 1.0
    y[len(a0) :] = -1.0
    w = np.empty(n_tot, dtype=np.float64)
    w[: len(a0)] = float(len(a1)) / float(n_tot)
    w[len(a0) :] = float(len(a0)) / float(n_tot)
    Xw = Xs * w[:, None]
    CC = Xs.T @ Xw + 0.02 * np.eye(d + 1, dtype=np.float64)
    b = np.linalg.solve(CC, Xw.T @ y)
    proj = Xs @ b
    p0 = proj[: len(a0)]
    p1 = proj[len(a0) :]
    d_prime, v_rat = _valley_ratio_1d(p0, p1)

    # Smooth 1D histogram bimodal score (matching kilosort/swarmsplitter.py:bimod_score)
    from scipy.ndimage import gaussian_filter1d

    m0, m1 = float(p0.mean()), float(p1.mean())
    span = abs(m1 - m0)
    if span < 1e-6:
        return d_prime, v_rat, 0.0
    # Rescale so modes sit near -1 and +1 (matches swarmsplitter's [-2, 2] grid!)
    mid = 0.5 * (m0 + m1)
    p_sc = 2.0 * (proj - mid) / span
    if m0 > m1:
        p_sc = -p_sc
    h0, _ = np.histogram(p_sc[: len(a0)], bins=np.linspace(-2.0, 2.0, 201))
    h1, _ = np.histogram(p_sc[len(a0) :], bins=np.linspace(-2.0, 2.0, 201))
    # Equal-area density mix so giant clusters never mask small-cluster peaks
    h = 0.5 * (h0.astype(np.float64) / max(len(a0), 1) + h1.astype(np.float64) / max(len(a1), 1))
    hs = gaussian_filter1d(h, sigma=2.5)
    # Interior valley around [-0.4, +0.4] -> bins [80..120]
    imin = int(np.argmin(hs[80:120])) + 80
    xmin = float(hs[imin])
    xm1 = float(np.max(hs[:imin])) if imin > 0 else 0.0
    xm2 = float(np.max(hs[imin:])) if imin < len(hs) else 0.0
    if min(xm1, xm2) <= 1e-12:
        return d_prime, v_rat, 0.0
    bimod = float(1.0 - max(xmin / xm1, xmin / xm2))
    return d_prime, v_rat, bimod
