"""Merge and split clusters using waveform and timing evidence."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .graph import _relabel_contiguous
from .metrics import _valley_ratio_1d, balanced_fisher_lda_bimod, refractory_stats


def merge_unimodal_clusters(
    Xc: np.ndarray,
    Zc: np.ndarray,
    tc: np.ndarray,
    labels: np.ndarray,
    fs: float,
    duration_s: float,
    ref_ms: float = 1.5,
    use_ks4_lda: bool = False,
) -> np.ndarray:
    """Iteratively merge Louvain over-splits that lack BOTH a bimodal density valley AND refractory conflict."""
    lbl = labels.copy()
    for _iter in range(64):
        uniq = np.unique(lbl)
        k = len(uniq)
        if k <= 1:
            break
        # Compute centroids in Xc (6D) and Zc (44D)
        idxs = [np.flatnonzero(lbl == u) for u in uniq]
        mus = np.stack([Xc[ix].mean(axis=0) for ix in idxs], axis=0)
        zmus = np.stack([Zc[ix].mean(axis=0) for ix in idxs], axis=0)
        # Find closest pairs in 6D PCA space
        d2 = cdist(mus, mus)
        np.fill_diagonal(d2, np.inf)
        # Check pairs in order of increasing centroid distance
        tri_i, tri_j = np.triu_indices(k, k=1)
        pair_ord = np.argsort(d2[tri_i, tri_j])
        merged_any = False
        for p_idx in pair_ord[: min(len(pair_ord), 20)]:
            i, j = int(tri_i[p_idx]), int(tri_j[p_idx])
            ix_i, ix_j = idxs[i], idxs[j]
            # Fisher axis between cluster i and j in PCA space (KS4 balanced Ridge Fisher LDA when enabled!)
            bimod_ks4 = 0.0
            if use_ks4_lda and len(ix_i) >= 8 and len(ix_j) >= 8:
                d_prime, v_rat, bimod_ks4 = balanced_fisher_lda_bimod(Xc[ix_i], Xc[ix_j])
            else:
                w = mus[j] - mus[i]
                wn = float(np.linalg.norm(w))
                if wn < 1e-6:
                    lbl[ix_j] = uniq[i]
                    merged_any = True
                    break
                w /= wn
                pi = Xc[ix_i] @ w
                pj = Xc[ix_j] @ w
                d_prime, v_rat = _valley_ratio_1d(pi, pj)
            # Template similarity in 44D HuiduRep+wPCA space
            ni = float(np.linalg.norm(zmus[i]))
            nj = float(np.linalg.norm(zmus[j]))
            cos_z = float(np.dot(zmus[i], zmus[j]) / max(ni * nj, 1e-8))
            amp_r = max(ni, nj) / max(min(ni, nj), 1e-8)

            # NEVER merge distinct waveform shapes or amplitude levels (protects rare/small units from giant MUA blobs!)
            if cos_z < 0.88 or amp_r > 1.32:
                continue

            # Fast reject if clearly two well-separated clusters (KS4 bimodal valley guard!)
            if use_ks4_lda and bimod_ks4 >= 0.58 and not (cos_z >= 0.96 and amp_r <= 1.18):
                continue
            if d_prime >= 2.4 and not (cos_z >= 0.95 and amp_r <= 1.22):
                continue

            # Strict refractory guard: NEVER let a contaminated MUA blob swallow a clean single unit,
            # and NEVER chain-merge into a contaminated mega-blob!
            ti, tj = tc[ix_i], tc[ix_j]
            t_joint = np.sort(np.concatenate([ti, tj]))
            n_ref_j, c_j, p_j = refractory_stats(t_joint, fs, duration_s, ref_ms=ref_ms)
            _, c_i, _ = refractory_stats(ti, fs, duration_s, ref_ms=ref_ms)
            _, c_j0, _ = refractory_stats(tj, fs, duration_s, ref_ms=ref_ms)
            if (min(c_i, c_j0) <= 0.12) and (max(c_i, c_j0) > 0.25):
                continue
            ref_conflict = (n_ref_j >= 2) and (c_j > 0.20) and (p_j < 0.05)
            if ref_conflict:
                continue

            # Merge ONLY genuine Louvain over-splits of a single unimodal cluster
            if (d_prime < 1.8) or (v_rat > 0.72 and d_prime < 2.4) or (cos_z >= 0.95 and amp_r <= 1.22):
                lbl[ix_j] = uniq[i]
                merged_any = True
                break
        if not merged_any:
            break
    lbl, _ = _relabel_contiguous(lbl)
    return lbl


def _try_bimodal_or_ref_split(
    X_sub: np.ndarray,
    Z_raw: np.ndarray,
    ts_sub: np.ndarray,
    fs: float,
    duration_s: float,
    min_spikes: int,
) -> np.ndarray | None:
    """Split a cluster if it shows statistically significant refractory violations OR a deep bimodal PC1 valley."""
    n = len(X_sub)
    if n < 2 * min_spikes:
        return None
    n_ref, contam, pval = refractory_stats(ts_sub, fs, duration_s)
    need_ref_split = (n_ref >= 2) and (pval < 0.01) and (contam > 0.18)

    # Check PC1 bimodality via 2-means separation (d-prime along Fisher axis)
    if n > 2500:
        fit_idx = np.linspace(0, n - 1, 2500, dtype=int)
        km = KMeans(n_clusters=2, n_init=4, random_state=0).fit(X_sub[fit_idx])
        lbl = km.predict(X_sub)
    else:
        km = KMeans(n_clusters=2, n_init=4, random_state=0).fit(X_sub)
        lbl = km.labels_
    n0, n1 = int((lbl == 0).sum()), int((lbl == 1).sum())
    if n0 < min_spikes or n1 < min_spikes:
        return None

    m0, m1 = Z_raw[lbl == 0].mean(axis=0), Z_raw[lbl == 1].mean(axis=0)
    w_axis = m1 - m0
    wn = float(np.linalg.norm(w_axis))
    if wn < 1e-6:
        return None
    w_axis /= wn
    p0 = Z_raw[lbl == 0] @ w_axis
    p1 = Z_raw[lbl == 1] @ w_axis
    s_pool = math.sqrt(0.5 * (float(np.var(p0)) + float(np.var(p1))) + 1e-8)
    d_prime = abs(float(p1.mean() - p0.mean())) / s_pool

    # Also check raw template cosine between the two halves
    cos_t = float(np.dot(m0, m1) / max(float(np.linalg.norm(m0)) * float(np.linalg.norm(m1)), 1e-8))
    amp_r = max(float(np.linalg.norm(m0)), float(np.linalg.norm(m1))) / max(
        min(float(np.linalg.norm(m0)), float(np.linalg.norm(m1))), 1e-8
    )

    if need_ref_split:
        _, c0, _ = refractory_stats(ts_sub[lbl == 0], fs, duration_s)
        _, c1, _ = refractory_stats(ts_sub[lbl == 1], fs, duration_s)
        # Accept refractory split if children are cleaner AND distinct
        if (0.5 * (c0 + c1) < contam * 0.75) and (d_prime >= 2.2 or cos_t < 0.94 or amp_r > 1.25):
            return lbl
    # Pure bimodal deep-valley split (catches low-FR merged pairs with zero refractory overlaps!)
    if d_prime >= 3.6 and (cos_t < 0.92 or amp_r > 1.32):
        # Verify an actual valley exists between the two peaks on 1D histogram
        all_p = np.concatenate([p0, p1])
        lo_m, hi_m = min(float(p0.mean()), float(p1.mean())), max(float(p0.mean()), float(p1.mean()))
        mid = 0.5 * (lo_m + hi_m)
        band = 0.20 * (hi_m - lo_m)
        valley_cnt = int(np.sum(np.abs(all_p - mid) <= band))
        peak0_cnt = int(np.sum(np.abs(all_p - lo_m) <= band))
        peak1_cnt = int(np.sum(np.abs(all_p - hi_m) <= band))
        if valley_cnt < 0.35 * min(peak0_cnt, peak1_cnt):
            return lbl
    return None


def _trim_cluster_subsample(
    ts_cl: np.ndarray,
    sc_cl: np.ndarray | None,
    cd_trim_frac: float,
    max_n: int = 256,
) -> np.ndarray:
    """CD_TRIM25: drop bottom cd_trim_frac detector-score tail inside a cluster before median template estimation."""
    if sc_cl is not None and cd_trim_frac > 0.0 and len(ts_cl) >= 24 and len(sc_cl) == len(ts_cl):
        q_thr = float(np.quantile(sc_cl, cd_trim_frac))
        keep = sc_cl >= q_thr
        if int(np.sum(keep)) >= 12:
            ts_cl = ts_cl[keep]
    if len(ts_cl) <= max_n:
        return ts_cl.copy()
    return ts_cl[np.linspace(0, len(ts_cl) - 1, max_n, dtype=int)].copy()
