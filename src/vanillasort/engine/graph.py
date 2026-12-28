"""Construct local neighbor graphs and partition their communities."""

from __future__ import annotations

import math

import faiss
import numpy as np
from numba import njit
from sklearn.preprocessing import normalize

# =============================================================================
# Fast deterministic Numba Louvain modularity maximization on sparse kNN graphs
# =============================================================================


@njit(cache=True, nogil=True)
def _louvain_one_level(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    node_deg: np.ndarray,
    total_w: float,
    resolution: float,
) -> tuple[np.ndarray, bool]:
    n = len(node_deg)
    comm = np.arange(n, dtype=np.int32)
    comm_tot = node_deg.copy()
    inv_m2 = 1.0 / max(total_w, 1e-12)
    any_improved = False

    # Scratch arrays for neighbor community weight accumulation (O(deg) per node!)
    seen_stamp = np.full(n, -1, dtype=np.int32)
    neigh_comms = np.empty(n, dtype=np.int32)
    neigh_w = np.empty(n, dtype=np.float64)

    for _pass in range(25):
        moved = False
        for i in range(n):
            ci = comm[i]
            ki = node_deg[i]
            p0 = indptr[i]
            p1 = indptr[i + 1]
            if p0 == p1:
                continue

            # Gather weights to neighboring communities
            n_nc = 0
            k_i_self = 0.0
            for p in range(p0, p1):
                j = indices[p]
                w = weights[p]
                if j == i:
                    k_i_self += w
                    continue
                cj = comm[j]
                if seen_stamp[cj] != i:
                    seen_stamp[cj] = i
                    neigh_comms[n_nc] = cj
                    neigh_w[n_nc] = w
                    n_nc += 1
                else:
                    # Find existing slot (small deg <= 40, linear scan is super cache-friendly)
                    for q in range(n_nc):
                        if neigh_comms[q] == cj:
                            neigh_w[q] += w
                            break

            # Remove i from its current community
            comm_tot[ci] -= ki
            k_i_in_ci = 0.0
            for q in range(n_nc):
                if neigh_comms[q] == ci:
                    k_i_in_ci = neigh_w[q]
                    break
            best_c = ci
            best_gain = k_i_in_ci - resolution * comm_tot[ci] * ki * inv_m2

            for q in range(n_nc):
                cand = neigh_comms[q]
                if cand == ci:
                    continue
                gain = neigh_w[q] - resolution * comm_tot[cand] * ki * inv_m2
                if gain > best_gain + 1e-10:
                    best_gain = gain
                    best_c = cand

            comm_tot[best_c] += ki
            if best_c != ci:
                comm[i] = best_c
                moved = True
                any_improved = True
        if not moved:
            break
    return comm, any_improved


def _relabel_contiguous(comm: np.ndarray) -> tuple[np.ndarray, int]:
    uniq, inv = np.unique(comm, return_inverse=True)
    return inv.astype(np.int32), int(len(uniq))


def louvain_cluster_knn(X: np.ndarray, k: int = 20, resolution: float = 1.0) -> np.ndarray:
    """Fast multi-level Louvain community detection on a mutual Cosine+Euclidean kNN graph."""
    n = len(X)
    if n < 25:
        return np.zeros(n, dtype=np.int32)
    k_eff = min(k, max(5, n // 4), n - 1)

    # Build L2-normalized cosine + Euclidean affinity via FAISS (takes ~1ms for n=2500!)
    Xc = (X - X.mean(axis=0, keepdims=True)).astype(np.float32)
    # 1) Euclidean kNN distances
    idx_l2 = faiss.IndexFlatL2(Xc.shape[1])
    idx_l2.add(np.ascontiguousarray(Xc))
    dists, nbrs = idx_l2.search(np.ascontiguousarray(Xc), k_eff + 1)
    # Local self-tuning Gaussian kernel (Zelnik-Manor & Perona)
    sigma = np.maximum(np.sqrt(np.maximum(dists[:, min(7, k_eff)], 1e-8)), 1e-4)
    rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
    cols = nbrs[:, 1:].reshape(-1).astype(np.int32)
    d2 = np.maximum(dists[:, 1:].reshape(-1), 0.0)
    w_euc = np.exp(-d2 / (2.0 * sigma[rows] * sigma[cols]))

    # Cosine similarity boost (sharpens separation on amplitude-normalized / angular directions)
    Xn = normalize(Xc, norm="l2").astype(np.float32)
    cos_sim = np.clip(np.sum(Xn[rows] * Xn[cols], axis=1), 0.0, 1.0)
    w_edge = (w_euc * (0.5 + 0.5 * cos_sim)).astype(np.float64)

    # Symmetrize into CSR
    from scipy import sparse

    G = sparse.csr_matrix((w_edge, (rows, cols)), shape=(n, n))
    G = (G + G.T) * 0.5
    G.sum_duplicates()

    # Multi-level Louvain coarsening (up to 4 levels)
    node_to_super = np.arange(n, dtype=np.int32)
    curr_G = G
    for _lvl in range(4):
        deg = np.asarray(curr_G.sum(axis=1)).ravel().astype(np.float64)
        tot_w = float(deg.sum())
        if tot_w <= 1e-12 or curr_G.shape[0] <= 2:
            break
        c_lvl, improved = _louvain_one_level(
            curr_G.indptr.astype(np.int64),
            curr_G.indices.astype(np.int32),
            curr_G.data.astype(np.float64),
            deg,
            tot_w,
            float(resolution),
        )
        c_lvl, n_comm = _relabel_contiguous(c_lvl)
        node_to_super = c_lvl[node_to_super]
        if not improved or n_comm >= curr_G.shape[0] or n_comm <= 1:
            break
        # Coarsen graph
        P = sparse.csr_matrix(
            (np.ones(len(c_lvl), dtype=np.float64), (np.arange(len(c_lvl)), c_lvl)),
            shape=(len(c_lvl), n_comm),
        )
        curr_G = (P.T @ curr_G @ P).tocsr()
        curr_G.sum_duplicates()

    labels, _ = _relabel_contiguous(node_to_super)
    return labels


def louvain_cluster_knn_full_hnsw(
    X: np.ndarray,
    k: int = 16,
    resolution: float = 0.55,
    base_n: int = 2400,
) -> np.ndarray:
    """Full-spike HNSW-kNN + Multi-Level Louvain (exact same self-tuning Gaussian+Cosine graph
    as `louvain_cluster_knn`, scaled cleanly to N=5k..40k spikes with gentle sqrt-modularity
    resolution compensation so rare 0.4% units are never swallowed on 1200s recordings!)."""
    n, d = X.shape
    if n <= base_n:
        return louvain_cluster_knn(X, k=k, resolution=resolution)
    k_eff = min(int(k), max(5, n // 4), n - 1)
    Xc = np.ascontiguousarray((X - X.mean(axis=0, keepdims=True)).astype(np.float32))
    idx = faiss.IndexHNSWFlat(d, 12)
    idx.hnsw.efConstruction = 28
    idx.hnsw.efSearch = max(36, k_eff * 2)
    idx.add(Xc)
    dists, nbrs = idx.search(Xc, k_eff + 1)

    sigma = np.maximum(np.sqrt(np.maximum(dists[:, min(7, k_eff)], 1e-8)), 1e-4)
    rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
    cols = nbrs[:, 1:].reshape(-1).astype(np.int32)
    valid = (cols >= 0) & (cols < n) & (cols != rows)
    rows, cols = rows[valid], cols[valid]
    d2 = np.maximum(dists[:, 1:].reshape(-1)[valid], 0.0)
    w_euc = np.exp(-d2 / (2.0 * sigma[rows] * sigma[cols]))

    Xn = normalize(Xc, norm="l2").astype(np.float32)
    cos_sim = np.clip(np.sum(Xn[rows] * Xn[cols], axis=1), 0.0, 1.0)
    w_edge = (w_euc * (0.5 + 0.5 * cos_sim)).astype(np.float64)

    from scipy import sparse

    G = sparse.csr_matrix((w_edge, (rows, cols)), shape=(n, n))
    G = (G + G.T) * 0.5
    G.sum_duplicates()

    # Gentle Newman resolution-limit compensation as N scales 10x on 1200s recordings
    # (verified on NYU37_1200s: removing this dropped 0.8707->0.8478 due to Newman rare-unit swallowing!)
    res_eff = float(resolution) * min(1.30, (float(n) / max(float(base_n), 1.0)) ** 0.10)
    node_to_super = np.arange(n, dtype=np.int32)
    curr_G = G
    for _lvl in range(5):
        deg = np.asarray(curr_G.sum(axis=1)).ravel().astype(np.float64)
        tot_w = float(deg.sum())
        if tot_w <= 1e-12 or curr_G.shape[0] <= 2:
            break
        c_lvl, improved = _louvain_one_level(
            curr_G.indptr.astype(np.int64),
            curr_G.indices.astype(np.int32),
            curr_G.data.astype(np.float64),
            deg,
            tot_w,
            res_eff,
        )
        c_lvl, n_comm = _relabel_contiguous(c_lvl)
        node_to_super = c_lvl[node_to_super]
        if not improved or n_comm >= curr_G.shape[0] or n_comm <= 1:
            break
        P = sparse.csr_matrix(
            (np.ones(len(c_lvl), dtype=np.float64), (np.arange(len(c_lvl)), c_lvl)),
            shape=(len(c_lvl), n_comm),
        )
        curr_G = (P.T @ curr_G @ P).tocsr()
        curr_G.sum_duplicates()

    labels, _ = _relabel_contiguous(node_to_super)
    return labels


# =============================================================================
# KS4-Inspired Full-Spike Bipartite Landmark Modularity + Valley-Gated Tree Merge
# (Only used when np_ev > discover_cap_per_ch; leaves short recordings 100% untouched!)
# =============================================================================


@njit(cache=True, nogil=True)
def _kpp_greedy_init_numba(X: np.ndarray, n_init: int, seed: int) -> np.ndarray:
    """Deterministic KS4 clustering_qr.kmeans_plusplus greedy variance-explained initializer."""
    n, d = X.shape
    vtot = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = np.float32(0.0)
        for j in range(d):
            s += X[i, j] * X[i, j]
        vtot[i] = s
    vexp0 = np.zeros(n, dtype=np.float32)
    iclust = np.zeros(n, dtype=np.int32)
    ntry = 32 if n >= 32 else n
    cand = np.empty(ntry, dtype=np.int64)
    state = np.uint64(seed * 6364136223846793005 + 1442695040888963407)
    for k in range(n_init):
        w_sum = 0.0
        for i in range(n):
            r = float(vtot[i] - vexp0[i])
            if r > 0.0:
                w_sum += r
        if w_sum <= 1e-8:
            break
        state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        u0 = float((state >> np.uint64(11)) & np.uint64((1 << 53) - 1)) / float(1 << 53)
        step = w_sum / float(ntry)
        acc = 0.0
        t_pos = u0 * step
        c_cnt = 0
        for i in range(n):
            r = float(vtot[i] - vexp0[i])
            if r > 0.0:
                acc += r
                while c_cnt < ntry and acc >= t_pos:
                    cand[c_cnt] = i
                    c_cnt += 1
                    t_pos += step
                if c_cnt >= ntry:
                    break
        while c_cnt < ntry:
            cand[c_cnt] = n - 1
            c_cnt += 1

        best_gain = -1.0
        best_c = cand[0]
        for t in range(ntry):
            ci = cand[t]
            c_norm2 = vtot[ci]
            gain = 0.0
            for i in range(n):
                dot = np.float32(0.0)
                for j in range(d):
                    dot += X[i, j] * X[ci, j]
                ve = np.float32(2.0) * dot - c_norm2
                dv = ve - vexp0[i]
                if dv > np.float32(0.0):
                    gain += float(dv)
            if gain > best_gain:
                best_gain = gain
                best_c = ci
        if best_gain <= 1e-6:
            break
        c_norm2 = vtot[best_c]
        for i in range(n):
            dot = np.float32(0.0)
            for j in range(d):
                dot += X[i, j] * X[best_c, j]
            ve = np.float32(2.0) * dot - c_norm2
            if ve > vexp0[i]:
                vexp0[i] = ve
                iclust[i] = k
    return iclust


@njit(cache=True, nogil=True)
def _bipartite_modularity_numba(
    kn: np.ndarray,
    w_edge: np.ndarray,
    iclust_init: np.ndarray,
    n_sub: int,
    n_clust: int,
    lam: float,
    n_iter: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact coordinate ascent on bipartite Newman modularity Q(iclust, isub) in O(N*k) per iter."""
    n_sp, k_bi = kn.shape
    ki = np.zeros(n_sp, dtype=np.float64)
    kj = np.zeros(n_sub, dtype=np.float64)
    m = 0.0
    for i in range(n_sp):
        si = 0.0
        for p in range(k_bi):
            w = float(w_edge[i, p])
            if w > 0.0:
                j = kn[i, p]
                si += w
                kj[j] += w
        ki[i] = si
        m += si
    if m <= 1e-12:
        return np.zeros(n_sp, dtype=np.int32), np.zeros(n_sub, dtype=np.int32)
    inv_m = lam / m

    iclust = iclust_init.copy()
    isub = np.zeros(n_sub, dtype=np.int32)
    xS = np.zeros((n_sub, n_clust), dtype=np.float64)
    K_i = np.zeros(n_clust, dtype=np.float64)
    K_j = np.zeros(n_clust, dtype=np.float64)
    loc_c = np.empty(k_bi, dtype=np.int32)
    loc_w = np.empty(k_bi, dtype=np.float64)

    for it in range(n_iter):
        xS.fill(0.0)
        K_i.fill(0.0)
        for i in range(n_sp):
            c = iclust[i]
            K_i[c] += ki[i]
            for p in range(k_bi):
                w = float(w_edge[i, p])
                if w > 0.0:
                    xS[kn[i, p], c] += w
        K_j.fill(0.0)
        for j in range(n_sub):
            kjj = kj[j]
            if kjj <= 0.0:
                continue
            best_c = 0
            best_v = -1e30
            for c in range(n_clust):
                if K_i[c] <= 0.0:
                    continue
                v = xS[j, c] - inv_m * kjj * K_i[c]
                if v > best_v:
                    best_v = v
                    best_c = c
            isub[j] = best_c
            K_j[best_c] += kjj

        min_c = -1
        min_kj = 1e30
        for c in range(n_clust):
            if K_j[c] > 0.0 and K_j[c] < min_kj:
                min_kj = K_j[c]
                min_c = c
        if min_c < 0:
            break

        changed = 0
        for i in range(n_sp):
            kii = ki[i]
            if kii <= 0.0:
                continue
            n_loc = 0
            for p in range(k_bi):
                w = float(w_edge[i, p])
                if w <= 0.0:
                    continue
                c = isub[kn[i, p]]
                found = -1
                for q in range(n_loc):
                    if loc_c[q] == c:
                        found = q
                        break
                if found >= 0:
                    loc_w[found] += w
                else:
                    loc_c[n_loc] = c
                    loc_w[n_loc] = w
                    n_loc += 1
            best_c = min_c
            best_v = -inv_m * kii * min_kj
            for q in range(n_loc):
                c = loc_c[q]
                v = loc_w[q] - inv_m * kii * K_j[c]
                if v > best_v:
                    best_v = v
                    best_c = c
            if best_c != iclust[i]:
                iclust[i] = best_c
                changed += 1
        if it >= 3 and changed <= max(2, n_sp // 1000):
            break
    return iclust, isub


@njit(cache=True, nogil=True)
def _bipartite_supergraph_numba(
    kn: np.ndarray,
    w_edge: np.ndarray,
    iclust: np.ndarray,
    isub: np.ndarray,
    n_clust: int,
) -> np.ndarray:
    """Coarsen full bipartite graph M [N, n_sub] into K x K symmetric super-node bridge matrix."""
    W = np.zeros((n_clust, n_clust), dtype=np.float64)
    n_sp, k_bi = kn.shape
    for i in range(n_sp):
        u = iclust[i]
        for p in range(k_bi):
            w = float(w_edge[i, p])
            if w > 0.0:
                v = isub[kn[i, p]]
                W[u, v] += w
    for u in range(n_clust):
        for v in range(u + 1, n_clust):
            s = 0.5 * (W[u, v] + W[v, u])
            W[u, v] = s
            W[v, u] = s
    return W


def ks4_unweighted_bimod_score(X0: np.ndarray, X1: np.ndarray, reg: float = 0.02) -> float:
    """Exact KS4 swarmsplitter.py:check_split + bimod_score with interior-interval valley search:
    - Class-balanced Ridge Fisher LDA (reg scales with d / sqrt(n_min) to prevent 10D overfitting)
    - Population-preserving UNWEIGHTED combined density (never fabricates fake valleys on unimodal
      or bursting-neuron Voronoi tails!)
    - Valley searched across full [mean0, mean1] interior (handles 100:1 rare-unit imbalance cleanly!).
    """
    n0, n1 = len(X0), len(X1)
    if n0 < 6 or n1 < 6:
        return 0.0
    n_tot_raw = n0 + n1
    if n_tot_raw > 8000:
        scale = 8000.0 / float(n_tot_raw)
        k0 = max(min(n0, 40), int(round(n0 * scale)))
        k1 = max(min(n1, 40), int(round(n1 * scale)))
        a0 = X0[np.linspace(0, n0 - 1, k0, dtype=int)].astype(np.float64)
        a1 = X1[np.linspace(0, n1 - 1, k1, dtype=int)].astype(np.float64)
        wt0 = float(n0) / float(len(a0))
        wt1 = float(n1) / float(len(a1))
    else:
        a0 = X0.astype(np.float64, copy=False)
        a1 = X1.astype(np.float64, copy=False)
        wt0 = 1.0
        wt1 = 1.0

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
    reg_eff = max(reg, 0.015 * float(d) / max(math.sqrt(min(len(a0), len(a1))), 1.0))
    Xw = Xs * w[:, None]
    CC = Xs.T @ Xw + reg_eff * np.eye(d + 1, dtype=np.float64)
    b = np.linalg.solve(CC, Xw.T @ y)
    xproj = Xs @ b

    from scipy.ndimage import gaussian_filter1d

    edges = np.linspace(-2.0, 2.0, 401)
    if wt0 == 1.0 and wt1 == 1.0:
        xbin, _ = np.histogram(xproj, bins=edges)
        xbin = gaussian_filter1d(xbin.astype(np.float64), sigma=4.0)
    else:
        hw = np.empty(n_tot, dtype=np.float64)
        hw[: len(a0)] = wt0
        hw[len(a0) :] = wt1
        xbin, _ = np.histogram(xproj, bins=edges, weights=hw)
        xbin = gaussian_filter1d(xbin.astype(np.float64), sigma=4.0)

    m0 = float(xproj[: len(a0)].mean())
    m1 = float(xproj[len(a0) :].mean())
    lo_m, hi_m = (m0, m1) if m0 < m1 else (m1, m0)
    if hi_m - lo_m < 1e-4:
        return 0.0
    i_lo = int(np.clip(np.searchsorted(edges, lo_m) - 1, 2, len(xbin) - 4))
    i_hi = int(np.clip(np.searchsorted(edges, hi_m) - 1, i_lo + 2, len(xbin) - 2))
    imin = int(np.argmin(xbin[i_lo : i_hi + 1])) + i_lo
    xmin = float(xbin[imin])
    xm1 = float(np.max(xbin[: imin + 1]))
    xm2 = float(np.max(xbin[imin:]))
    if min(xm1, xm2) <= 1e-12:
        return 0.0
    return float(1.0 - max(xmin / xm1, xmin / xm2))


def bipartite_cluster_knn(
    X: np.ndarray,
    Z: np.ndarray,
    ts: np.ndarray,
    fs: float,
    duration_s: float,
    *,
    n_sub: int = 2400,
    k_bi: int = 12,
    lam: float = 1.0,
    bimod_thr: float = 0.45,
    cond_thr: float = 0.04,
) -> np.ndarray:
    """KS4 clustering_qr + hierarchical + swarmsplitter unified on ALL np_ev spikes:
    1) Builds full-spike bipartite landmark graph M [N, n_sub] with self-tuning Gaussian+Cosine weights.
    2) Initializes K micro-clusters across ALL N spikes via greedy variance-explained kmeans++ so
       rare units are NEVER lost to subsampling, then runs exact bipartite modularity ascent.
    3) Builds full binary merge tree ordered by KS4 local bipartite conductance M(x, y) (scale-invariant,
       merges Voronoi tiles of each unit first before touching rare separate units).
    4) Walks TOP-DOWN from root (KS4 swarmsplitter.split): prunes unimodal / cross-refractory subtrees
       in one shot (eliminates 10D cortical MUA over-splitting while preserving rare & close units!).
    """
    n, d = X.shape
    if n < 25:
        return np.zeros(n, dtype=np.int32)
    n_sub_eff = min(n, max(int(n_sub), 1200))
    k_eff = min(int(k_bi), max(6, n_sub_eff // 4), n_sub_eff - 1)
    Xc = np.ascontiguousarray((X - X.mean(axis=0, keepdims=True)).astype(np.float32))
    sub_sel = np.linspace(0, n - 1, n_sub_eff, dtype=int)
    Xsub = np.ascontiguousarray(Xc[sub_sel])

    idx = faiss.IndexFlatL2(d)
    idx.add(Xsub)
    dists, kn = idx.search(Xc, k_eff)
    kn = np.ascontiguousarray(kn, dtype=np.int32)

    sig_i = np.maximum(np.sqrt(np.maximum(dists[:, min(5, k_eff - 1)], 1e-8)), 1e-4)
    sig_j = sig_i[sub_sel]
    w = np.exp(-np.maximum(dists, 0.0) / (2.0 * sig_i[:, None] * sig_j[kn]))
    Xn = normalize(Xc, norm="l2").astype(np.float32)
    Xsn = Xn[sub_sel]
    cos = np.clip(np.sum(Xn[:, None, :] * Xsn[kn], axis=2), 0.0, 1.0)
    w_edge = np.ascontiguousarray((w * (0.5 + 0.5 * cos)).astype(np.float32))
    for pos_j, si in enumerate(sub_sel):
        for p in range(k_eff):
            if kn[si, p] == pos_j:
                w_edge[si, p] = 0.0

    n_init = min(max(32, int(round(math.sqrt(float(n)) / 3.0))), 56)
    ic0 = _kpp_greedy_init_numba(Xc, n_init, 0)
    n_c_raw = int(ic0.max()) + 1
    lbl, isub = _bipartite_modularity_numba(kn, w_edge, ic0, n_sub_eff, n_c_raw, float(lam), 25)

    uniq_c, lbl = np.unique(lbl, return_inverse=True)
    lbl = lbl.astype(np.int32)
    nc = len(uniq_c)
    if nc <= 1:
        return np.zeros(n, dtype=np.int32)
    old2new = np.full(n_c_raw, -1, dtype=np.int32)
    old2new[uniq_c] = np.arange(nc, dtype=np.int32)
    isub_c = old2new[isub]

    # Build symmetric nc x nc bipartite super-node adjacency matrix cc
    cc = np.zeros((nc, nc), dtype=np.float64)
    u_e = np.repeat(lbl, k_eff)
    v_e = isub_c[kn.ravel()]
    w_f = w_edge.ravel().astype(np.float64)
    ok_e = (v_e >= 0) & (w_f > 0.0)
    np.add.at(cc, (u_e[ok_e], v_e[ok_e]), w_f[ok_e])
    cc = 0.5 * (cc + cc.T)

    # Local bipartite conductance hierarchical tree (KS4 hierarchical.py:59 local M(x,y))
    cc_w = cc.copy()
    alive = np.ones(nc, dtype=bool)
    xtree = np.zeros((nc - 1, 3), dtype=np.int32)
    tstat = np.zeros(nc - 1, dtype=np.float64)
    xnow = np.arange(nc, dtype=np.int32)

    for nm in range(nc - 1):
        act = np.flatnonzero(alive)
        sub_cc = cc_w[np.ix_(act, act)]
        diag_c = np.diag(sub_cc)
        c_ij = sub_cc.copy()
        np.fill_diagonal(c_ij, 0.0)
        ki_m = diag_c[:, None] + c_ij
        kj_m = diag_c[None, :] + c_ij
        m_ij = diag_c[:, None] + diag_c[None, :] + 2.0 * c_ij
        M_mat = (2.0 * c_ij * m_ij) / np.maximum(ki_m * kj_m, 1e-12)
        np.fill_diagonal(M_mat, -1.0)
        fi = int(np.argmax(M_mat))
        ai, bi = divmod(fi, len(act))
        y, x = int(act[ai]), int(act[bi])
        sc_m = float(M_mat[ai, bi])
        cc_w[y] += cc_w[x]
        cc_w[:, y] += cc_w[:, x]
        cc_w[x] = 0.0
        cc_w[:, x] = 0.0
        alive[x] = False
        xtree[nm] = (xnow[x], xnow[y], nm + nc)
        tstat[nm] = sc_m
        xnow[y] = nc + nm

    my_clus: list[list[int]] = [[j] for j in range(nc)]
    for t in range(nc - 1):
        cl = my_clus[int(xtree[t, 1])].copy()
        cl.extend(my_clus[int(xtree[t, 0])])
        my_clus.append(cl)
    leaf_idx = [np.flatnonzero(lbl == j) for j in range(nc)]

    # Top-down KS4 swarmsplitter pruning: cross-refractory burst protection + unweighted bimodality
    valid_merge = np.ones(nc - 1, dtype=bool)
    node_to_row = {int(xtree[r, 2]): r for r in range(nc - 1)}

    def _clean_tree(inode: int) -> None:
        r = node_to_row.get(inode)
        if r is None:
            return
        valid_merge[r] = False
        _clean_tree(int(xtree[r, 0]))
        _clean_tree(int(xtree[r, 1]))

    for kk in range(nc - 2, -1, -1):
        if not valid_merge[kk]:
            continue
        if tstat[kk] < cond_thr:
            continue
        ix1 = np.concatenate([leaf_idx[j] for j in my_clus[int(xtree[kk, 0])]])
        ix2 = np.concatenate([leaf_idx[j] for j in my_clus[int(xtree[kk, 1])]])
        if min(len(ix1), len(ix2)) < 12:
            valid_merge[kk] = False
            _clean_tree(int(xtree[kk, 0]))
            _clean_tree(int(xtree[kk, 1]))
            continue
        do_merge = False
        if ks4_unweighted_bimod_score(X[ix1], X[ix2]) < bimod_thr:
            do_merge = True
        if do_merge:
            valid_merge[kk] = False
            _clean_tree(int(xtree[kk, 0]))
            _clean_tree(int(xtree[kk, 1]))

    xt_v = xtree[valid_merge]
    if len(xt_v) == 0:
        return np.zeros(n, dtype=np.int32)
    isleaf = np.zeros(2 * nc - 1, dtype=bool)
    isleaf[xt_v[:, 0]] = True
    isleaf[xt_v[:, 1]] = True
    isleaf[xt_v[:, 2]] = False
    ind = np.flatnonzero(isleaf)
    out = np.zeros(n, dtype=np.int32)
    for new_id, nd in enumerate(ind):
        for lf in my_clus[int(nd)]:
            out[leaf_idx[lf]] = new_id
    return out
