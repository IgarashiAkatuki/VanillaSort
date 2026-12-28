"""Build templates from denoised waveforms and local communities."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import faiss
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from .buffers import extract_windows_sequential
from .clustering import (
    _trim_cluster_subsample,
    _try_bimodal_or_ref_split,
    merge_unimodal_clusters,
)
from .denoising import AdaptedHuiduBackbone
from .detection import build_phys_neighbors
from .graph import (
    _bipartite_modularity_numba,
    _bipartite_supergraph_numba,
    _kpp_greedy_init_numba,
    bipartite_cluster_knn,
    louvain_cluster_knn,
    louvain_cluster_knn_full_hnsw,
)
from .metrics import (
    _compute_ccg_halfms_numba,
    _count_ref_pairs_numba,
    best_lag_cosine,
    best_lag_cosine_ch,
    refractory_stats,
)
from .progress import SortProgress, track
from .streaming import zca_blocks


def discover_templates(
    zca: np.ndarray,
    coords: np.ndarray,
    fs: float,
    times: np.ndarray,
    channels: np.ndarray,
    U_t4: np.ndarray,
    backbone: AdaptedHuiduBackbone,
    *,
    scores: np.ndarray | None = None,
    cd_trim_frac: float = 0.0,
    huidu_k_ch: int = 11,
    discover_cap_per_ch: int = 2400,
    pca_dims: int = 6,
    knn_k: int = 20,
    louvain_res: float = 1.0,
    min_cluster_spikes: int = 15,
    template_channels: int = 16,
    min_template_norm: float = 6.0,
    effective_duration_s: float | None = None,
    cluster_all_spikes: bool = False,
    tmpl_max_n: int = 256,
    feat_zca: np.ndarray | None = None,
    M_feat: np.ndarray | None = None,
    b_feat: np.ndarray | None = None,
    adaptive_denoise: bool = False,
    use_ks4_lda: bool = False,
    ks4_bipartite_cluster: bool | str = False,
    distill_huidurep: bool = False,
    device: torch.device | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Stages 4 & 5: HuiduRep 50/50 residual denoising on discovery events -> per-channel FAISS+Louvain
    graph clustering -> bimodal/refractory split -> multi-channel template extraction & deduplication.

    Returns:
        templates: [U, 41, C_supp] float32 whitened templates
        tmpl_chs:  [U, C_supp] int32 physical channel indices for each template
        unit_chs:  [U] int32 primary channel per template
        unit_cnts: [U] int32 discovery spike count per template
        info:      dict of timings and counts
    """
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    duration_s = (
        float(effective_duration_s)
        if (effective_duration_s is not None and effective_duration_s > 0.0)
        else (n_samp / fs)
    )
    nbrs11 = build_phys_neighbors(coords, huidu_k_ch)
    dmat = cdist(coords, coords)
    c_supp = min(int(template_channels), n_ch)
    nbrs_supp = np.argsort(dmat, axis=1)[:, :c_supp].astype(np.int32)
    win60 = np.arange(-30, 30, dtype=np.int64)
    win41 = np.arange(-20, 21, dtype=np.int64)

    # 1) Select discovery events per primary channel (uniformly strided cap per channel!)

    sel_times, sel_chs, sel_scores, ch_offsets = [], [], [], [0]
    order_c = np.argsort(channels, kind="mergesort")
    ch_sorted = channels[order_c]
    t_sorted = times[order_c]
    s_sorted = np.asarray(scores, dtype=np.float32)[order_c] if scores is not None else None
    uniq_c, starts, counts = np.unique(ch_sorted, return_index=True, return_counts=True)
    ch_map = {int(c): (int(st), int(cnt)) for c, st, cnt in zip(uniq_c, starts, counts)}

    for c in range(n_ch):
        if c not in ch_map:
            ch_offsets.append(ch_offsets[-1])
            continue
        st, cnt = ch_map[c]
        if cnt < min_cluster_spikes:
            ch_offsets.append(ch_offsets[-1])
            continue
        t_raw_c = t_sorted[st : st + cnt]
        ord_tc = np.argsort(t_raw_c, kind="mergesort")
        ts_c = t_raw_c[ord_tc]
        sc_c = s_sorted[st : st + cnt][ord_tc] if s_sorted is not None else None
        if (not cluster_all_spikes) and len(ts_c) > discover_cap_per_ch:
            sub_idx = np.linspace(0, len(ts_c) - 1, discover_cap_per_ch, dtype=int)
            ts_c = ts_c[sub_idx]
            if sc_c is not None:
                sc_c = sc_c[sub_idx]
        sel_times.append(ts_c)
        sel_chs.append(np.full(len(ts_c), c, dtype=np.int32))
        if sc_c is not None:
            sel_scores.append(sc_c)
        ch_offsets.append(ch_offsets[-1] + len(ts_c))

    if not sel_times:
        return (
            np.zeros((0, 41, c_supp), np.float32),
            np.zeros((0, c_supp), np.int32),
            np.zeros(0, np.int32),
            np.zeros(0, np.int32),
            dict(seconds=time.perf_counter() - t0, n_discover_events=0, raw_clusters=0, dedup_templates=0),
        )

    disc_t = np.concatenate(sel_times)
    disc_c = np.concatenate(sel_chs)
    disc_s = np.concatenate(sel_scores) if sel_scores else None
    n_disc = len(disc_t)

    # 2) Stage 4: Time-sequential single-pass GPU-gather (60, 11) + BF16 HuiduRep 50/50 residual denoising!
    # Eliminates 384-pass out-of-order random I/O & 15x waveform PCIe round-trip on long recordings.
    src_feat = zca if feat_zca is None else feat_zca
    t_s4 = time.perf_counter()
    c11 = nbrs11.shape[1]
    k_t = U_t4.shape[1]
    z_all = np.empty((n_disc, k_t * c11), dtype=np.float32)
    pk_all = np.empty(n_disc, dtype=np.float32)
    from .buffers import CompactF16Array

    bs_ext = 8192
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_m_feat = feat_zca is None and M_feat is not None
    M_fg = torch.from_numpy(np.ascontiguousarray(M_feat, dtype=np.float32)).to(dev) if use_m_feat else None
    b_fg = (
        torch.from_numpy(np.ascontiguousarray(b_feat, dtype=np.float32)).to(dev)
        if (use_m_feat and b_feat is not None)
        else (torch.zeros(n_ch, device=dev, dtype=torch.float32) if use_m_feat else None)
    )
    Ut_g = torch.from_numpy(np.ascontiguousarray(U_t4, dtype=np.float32)).to(dev)
    win60_g = torch.from_numpy(win60).to(dev)
    nbrs11_g = torch.from_numpy(nbrs11.astype(np.int64)).to(dev)
    ord_tm = np.argsort(disc_t, kind="mergesort")
    t_tm = disc_t[ord_tm]
    c_tm = disc_c[ord_tm]
    step_f = 65536
    pad_f = 40
    s4_chunks = []
    for s in range(0, n_samp, step_f):
        e = min(n_samp, s + step_f)
        lo_f = int(np.searchsorted(t_tm, s, side="left"))
        hi_f = int(np.searchsorted(t_tm, e, side="left"))
        if hi_f > lo_f:
            s4_chunks.append((max(0, s - pad_f), min(n_samp, e + pad_f), lo_f, hi_f))

    is_f16_src = isinstance(src_feat, CompactF16Array)

    def _fetch_s4_slice(s0_: int, e0_: int) -> np.ndarray:
        if is_f16_src:
            return np.ascontiguousarray(src_feat._data[s0_:e0_])
        return np.ascontiguousarray(src_feat[s0_:e0_], dtype=np.float32)

    # Optional on-the-fly Stage 4 HuiduRep -> ResStudentDenoiser distillation (~2.3s GPU, R^2(z_fused) > 0.995!)
    if (
        distill_huidurep
        and backbone.model is not None
        and backbone.blend_alpha > 0.0
        and n_disc >= 60000
        and len(s4_chunks) > 0
    ):
        n_dist_target = 24000
        n_samp_ch = min(12, len(s4_chunks))
        ch_sel_idx = np.linspace(0, len(s4_chunks) - 1, n_samp_ch, dtype=int)
        per_ch_k = max(256, int(np.ceil(n_dist_target / max(n_samp_ch, 1))))
        x60_dist_parts = []
        with torch.inference_mode():
            for ci_d in ch_sel_idx:
                s0_d, e0_d, lo_d, hi_d = s4_chunks[int(ci_d)]
                cnt_d = hi_d - lo_d
                if cnt_d <= 0:
                    continue
                raw_d = _fetch_s4_slice(s0_d, e0_d)
                blk_dg = torch.from_numpy(raw_d).to(dev, non_blocking=True)
                if is_f16_src:
                    blk_dg = blk_dg.float()
                del raw_d
                if use_m_feat:
                    blk_dg = blk_dg @ M_fg + b_fg
                pick_d = lo_d + np.linspace(0, cnt_d - 1, min(per_ch_k, cnt_d), dtype=int)
                tr_dg = torch.from_numpy(t_tm[pick_d] - s0_d).to(dev)
                ch11_dg = nbrs11_g[torch.from_numpy(c_tm[pick_d].astype(np.int64)).to(dev)]
                x60_dist_parts.append(blk_dg[tr_dg[:, None, None] + win60_g[None, :, None], ch11_dg[:, None, :]])
                del blk_dg
        if x60_dist_parts:
            x60_dist_g = torch.cat(x60_dist_parts, dim=0)
            del x60_dist_parts
            backbone.distill_fast_student(x60_dist_g, Ut_g, hid=128, steps=360, log_fn=log_fn)
            del x60_dist_g

    with torch.inference_mode(), zca_blocks(src_feat, (c[:2] for c in s4_chunks), "features", device=dev) as blocks:
        for (s0, e0, lo_f, hi_f), blk_fg in zip(track(log_fn, s4_chunks, "Feature blocks", 0.12), blocks):
            if use_m_feat:
                blk_fg = blk_fg @ M_fg + b_fg
            for sb in range(lo_f, hi_f, bs_ext):
                eb = min(hi_f, sb + bs_ext)
                orig_b = ord_tm[sb:eb]
                tr_g = torch.from_numpy(t_tm[sb:eb] - s0).to(dev)
                ch1_g = torch.from_numpy(c_tm[sb:eb].astype(np.int64)).to(dev)
                ch11_g = nbrs11_g[ch1_g]
                pk_all[orig_b] = blk_fg[tr_g, ch1_g].cpu().numpy()
                w60_g = blk_fg[tr_g[:, None, None] + win60_g[None, :, None], ch11_g[:, None, :]]
                z_all[orig_b] = backbone.denoise_and_project_gpu(w60_g, Ut_g, batch_size=1024)
            del blk_fg
    del M_fg, b_fg, Ut_g, win60_g, nbrs11_g
    dt_s4 = time.perf_counter() - t_s4
    if log_fn:
        log_fn(
            f"  [Stage 4]  HuiduRep 50/50 residual denoising done in {dt_s4:.2f}s | "
            f"discovery_events={n_disc:,} ({n_disc / max(dt_s4, 1e-6):,.0f} ev/s)"
        )

    if isinstance(log_fn, SortProgress):
        log_fn.advance("5", f"{n_disc:,} discovery events | {pca_dims}D PCA")

    # 3) Stage 5: Parallel per-channel FAISS kNN + Numba Louvain clustering + batched template extraction!
    t_s5 = time.perf_counter()
    max_n_tpl = max(128, int(tmpl_max_n))
    n_workers = max(1, min(16, max(1, (os.cpu_count() or 4) - 2), n_ch))

    is_f16_z = isinstance(zca, CompactF16Array)
    is_mm_z = isinstance(zca, np.memmap) or (is_f16_z and isinstance(zca._data, np.memmap))

    def _batch_cluster_medians(
        sub_ts_list: list[np.ndarray],
        chs_list: list[np.ndarray],
        win_arr: np.ndarray,
        max_batch_win: int = 90000,
    ) -> list[np.ndarray]:
        n_cl = len(sub_ts_list)
        if n_cl == 0:
            return []
        # When backed by an SSD float16 memmap (e.g. drifting 600s zca_warped), extract in float16
        # with a large single-pass batch budget (~2-3GB peak RAM) so we read the 13GB SSD file
        # ONCE per recenter round instead of 12+ redundant full-disk passes (bit-exact f32 medians!).
        if is_f16_z:
            ext_dt = np.float16
            eff_max_win = (1500000 if len(win_arr) <= 45 else 1000000) if is_mm_z else max(max_batch_win, 180000)
        else:
            ext_dt = np.float32
            eff_max_win = (350000 if len(win_arr) <= 45 else 250000) if is_mm_z else max_batch_win
        out_meds: list[np.ndarray | None] = [None] * n_cl
        b_start = 0
        while b_start < n_cl:
            b_end = b_start
            w_acc = 0
            while b_end < n_cl and (b_end == b_start or w_acc + len(sub_ts_list[b_end]) <= eff_max_win):
                w_acc += len(sub_ts_list[b_end])
                b_end += 1
            lens = [len(sub_ts_list[k]) for k in range(b_start, b_end)]
            flat_t = np.concatenate([sub_ts_list[k] for k in range(b_start, b_end)])
            flat_c = np.concatenate(
                [
                    np.broadcast_to(chs_list[k][None, :], (lens[k - b_start], len(chs_list[k])))
                    for k in range(b_start, b_end)
                ],
                axis=0,
            )
            waves_all = extract_windows_sequential(zca, flat_t, flat_c, win_arr, chunk_samples=131072, out_dtype=ext_dt)
            spans: list[tuple[int, int, int]] = []
            off = 0
            for k in range(b_start, b_end):
                lk = lens[k - b_start]
                spans.append((k, off, off + lk))
                off += lk
            if n_workers > 1 and len(spans) >= 16:

                def _med_one(sp_item: tuple[int, int, int]) -> tuple[int, np.ndarray]:
                    k_, a_, b_ = sp_item
                    sl = waves_all[a_:b_]
                    if sl.dtype != np.float32:
                        sl = sl.astype(np.float32)
                    return k_, np.median(sl, axis=0).astype(np.float32)

                with ThreadPoolExecutor(max_workers=n_workers) as m_pool:
                    for k_, m_arr in m_pool.map(_med_one, spans):
                        out_meds[k_] = m_arr
            else:
                for k_, a_, b_ in spans:
                    sl = waves_all[a_:b_]
                    if sl.dtype != np.float32:
                        sl = sl.astype(np.float32)
                    out_meds[k_] = np.median(sl, axis=0).astype(np.float32)
            del waves_all
            b_start = b_end
        return out_meds  # type: ignore[return-value]

    # Phase 5a: Multi-threaded pure-RAM per-channel graph clustering (exact deterministic channel order!)
    def _cluster_one_channel(c: int) -> list[tuple[int, np.ndarray, np.ndarray | None, np.ndarray]]:
        i0, i1 = ch_offsets[c], ch_offsets[c + 1]
        nc = i1 - i0
        if nc < min_cluster_spikes:
            return []
        Zc = z_all[i0:i1]
        tc = disc_t[i0:i1]
        sc_ch = disc_s[i0:i1] if disc_s is not None else None

        pk_vals = pk_all[i0:i1]
        pol_masks = [pk_vals < 0.0, pk_vals >= 0.0]
        labels = np.full(nc, -1, dtype=np.int32)
        next_global_cid = 0
        for pmask in pol_masks:
            pidx = np.flatnonzero(pmask)
            np_ev = len(pidx)
            if np_ev < min_cluster_spikes:
                continue
            Zp = Zc[pidx]
            tp = tc[pidx]
            Zp_pca = Zp.astype(np.float64)
            d_eff = min(pca_dims, Zp.shape[1], max(1, np_ev - 2))
            if np_ev > discover_cap_per_ch:
                bi_mode = ""
                if isinstance(ks4_bipartite_cluster, str):
                    bi_mode = ks4_bipartite_cluster.lower()
                elif ks4_bipartite_cluster:
                    bi_mode = "hnsw"
                if bi_mode in ("hnsw", "ks4_td"):
                    # Exact full-data PCA via D_z x D_z covariance (<1ms) so rare units shape PCs too!
                    Zc_pca = Zp_pca - Zp_pca.mean(axis=0, keepdims=True)
                    cov_z = (Zc_pca.T @ Zc_pca) / max(float(np_ev - 1), 1.0)
                    _, evecs = np.linalg.eigh(cov_z)
                    Xp_all = Zc_pca @ evecs[:, -d_eff:][:, ::-1]
                    if bi_mode == "hnsw":
                        if np_ev <= 40000:
                            sub_lbl = louvain_cluster_knn_full_hnsw(
                                Xp_all,
                                k=min(knn_k, max(5, np_ev // 3)),
                                resolution=louvain_res,
                                base_n=int(discover_cap_per_ch),
                            )
                        else:
                            sub_sel = np.linspace(0, np_ev - 1, 40000, dtype=int)
                            Xp_sub = Xp_all[sub_sel]
                            sub_lbl_core = louvain_cluster_knn_full_hnsw(
                                Xp_sub, k=min(knn_k, 16), resolution=louvain_res, base_n=int(discover_cap_per_ch)
                            )
                            mu_x = Xp_sub.mean(axis=0, keepdims=True)
                            idx_tr = faiss.IndexHNSWFlat(Xp_sub.shape[1], 12)
                            idx_tr.add(np.ascontiguousarray((Xp_sub - mu_x).astype(np.float32)))
                            _, nn_idx = idx_tr.search(np.ascontiguousarray((Xp_all - mu_x).astype(np.float32)), 7)
                            n_cls_p = int(sub_lbl_core.max()) + 1
                            votes = np.zeros((np_ev, n_cls_p), dtype=np.int32)
                            ar_ev = np.arange(np_ev)
                            for kk in range(7):
                                np.add.at(votes, (ar_ev, sub_lbl_core[nn_idx[:, kk]]), 1)
                            sub_lbl = np.argmax(votes, axis=1).astype(np.int32)
                    else:
                        sub_lbl = bipartite_cluster_knn(
                            Xp_all,
                            Zp,
                            tp,
                            fs,
                            duration_s,
                            n_sub=max(int(discover_cap_per_ch), 2400),
                            k_bi=12,
                            lam=1.0,
                            bimod_thr=0.35,
                            cond_thr=0.04,
                        )
                else:
                    sub_sel = np.linspace(0, np_ev - 1, discover_cap_per_ch, dtype=int)
                    pca_m = PCA(n_components=d_eff, random_state=0).fit(Zp_pca[sub_sel])
                    Xp_sub = pca_m.transform(Zp_pca[sub_sel])
                    Xp_all = pca_m.transform(Zp_pca)
                    sub_lbl_core = louvain_cluster_knn(
                        Xp_sub, k=min(knn_k, max(5, len(sub_sel) // 3)), resolution=louvain_res
                    )
                    mu_x = Xp_sub.mean(axis=0, keepdims=True)
                    ref_x = np.ascontiguousarray((Xp_sub - mu_x).astype(np.float32))
                    qry_x = np.ascontiguousarray((Xp_all - mu_x).astype(np.float32))
                    idx_tr = faiss.IndexFlatL2(ref_x.shape[1])
                    idx_tr.add(ref_x)
                    k_tr = min(7, len(ref_x))
                    _, nn_idx = idx_tr.search(qry_x, k_tr)
                    nn_lbls = sub_lbl_core[nn_idx]
                    n_cls_p = int(sub_lbl_core.max()) + 1
                    if n_cls_p <= 1:
                        sub_lbl = np.zeros(np_ev, dtype=np.int32)
                    else:
                        votes = np.zeros((np_ev, n_cls_p), dtype=np.int32)
                        ar_ev = np.arange(np_ev)
                        for kk in range(k_tr):
                            np.add.at(votes, (ar_ev, nn_lbls[:, kk]), 1)
                        sub_lbl = np.argmax(votes, axis=1).astype(np.int32)
            else:
                Xp_all = PCA(n_components=d_eff, random_state=0).fit_transform(Zp_pca)
                sub_lbl = louvain_cluster_knn(Xp_all, k=min(knn_k, max(5, np_ev // 3)), resolution=louvain_res)

            sub_lbl = merge_unimodal_clusters(Xp_all, Zp, tp, sub_lbl, fs, duration_s, use_ks4_lda=use_ks4_lda)
            next_sub = int(sub_lbl.max()) + 1
            for _rd in range(2):
                changed = False
                for cid in list(np.unique(sub_lbl)):
                    idx_cl = np.flatnonzero(sub_lbl == cid)
                    if len(idx_cl) < 2 * min_cluster_spikes:
                        continue
                    sub_split = _try_bimodal_or_ref_split(
                        Xp_all[idx_cl], Zp[idx_cl], tp[idx_cl], fs, duration_s, min_cluster_spikes
                    )
                    if sub_split is not None:
                        sub_lbl[idx_cl[sub_split == 1]] = next_sub
                        next_sub += 1
                        changed = True
                if not changed:
                    break

            for cid in np.unique(sub_lbl):
                m_c = sub_lbl == cid
                labels[pidx[m_c]] = next_global_cid
                next_global_cid += 1

        ch_out: list[tuple[int, np.ndarray, np.ndarray | None, np.ndarray]] = []
        for cid in np.unique(labels):
            if cid < 0:
                continue
            idx_cl = np.flatnonzero(labels == cid)
            if len(idx_cl) < min_cluster_spikes:
                continue
            ts_cl = tc[idx_cl]
            sc_cl = sc_ch[idx_cl] if sc_ch is not None else None
            sub_ts = _trim_cluster_subsample(ts_cl, sc_cl, cd_trim_frac, max_n=max_n_tpl)
            ch_out.append((c, ts_cl, sc_cl, sub_ts))
        return ch_out

    raw_items: list[tuple[int, np.ndarray, np.ndarray | None, np.ndarray]] = []
    if n_workers > 1 and n_ch >= 4:
        prev_faiss_thr = None
        try:
            prev_faiss_thr = int(faiss.omp_get_max_threads())
            faiss.omp_set_num_threads(1)
        except Exception:
            prev_faiss_thr = None
        try:
            # Warm up Numba kernels single-threaded before launching thread pool
            _count_ref_pairs_numba(np.array([0, 10, 50], dtype=np.int64), 45)
            if ks4_bipartite_cluster:
                _xd = np.zeros((8, 4), dtype=np.float32)
                _kn_d = np.zeros((8, 2), dtype=np.int32)
                _we_d = np.ones((8, 2), dtype=np.float32)
                _ic_d = _kpp_greedy_init_numba(_xd, 2, 0)
                _l_d, _s_d = _bipartite_modularity_numba(_kn_d, _we_d, _ic_d, 4, 2, 1.0, 2)
                _bipartite_supergraph_numba(_kn_d, _we_d, _l_d, _s_d, 2)
                _compute_ccg_halfms_numba(
                    np.array([0.1, 0.2], dtype=np.float64), np.array([0.15], dtype=np.float64), 0.0005, 10
                )
            # Run first active channel synchronously so any Numba JIT warms up single-threaded
            first_c = next((c for c in range(n_ch) if (ch_offsets[c + 1] - ch_offsets[c]) >= min_cluster_spikes), None)
            if first_c is not None:
                first_res = _cluster_one_channel(first_c)
                rem_cs = [c for c in range(n_ch) if c != first_c]
                with ThreadPoolExecutor(max_workers=n_workers) as ch_pool:
                    rem_res = list(
                        track(
                            log_fn,
                            ch_pool.map(_cluster_one_channel, rem_cs),
                            "Cluster channels",
                            0.0,
                            0.62,
                            total=len(rem_cs),
                        )
                    )
                res_by_c: dict[int, list] = {first_c: first_res}
                for c_r, items_r in zip(rem_cs, rem_res):
                    res_by_c[c_r] = items_r
                for c in range(n_ch):
                    raw_items.extend(res_by_c[c])
        finally:
            if prev_faiss_thr is not None:
                try:
                    faiss.omp_set_num_threads(prev_faiss_thr)
                except Exception:
                    pass
    else:
        for c in track(log_fn, range(n_ch), "Cluster channels", 0.0, 0.62):
            raw_items.extend(_cluster_one_channel(c))

    if isinstance(log_fn, SortProgress):
        log_fn.task("Build templates", 0.62)

    # Phase 5b: Single batched time-sequential pass extracting 61-sample median templates ONCE
    # (sliced to [10:51] for Phase 5c local merge AND directly reused in Phase 5d iter 0 for ~80% unmerged clusters!).
    win61 = np.arange(-30, 31, dtype=np.int64)
    init_tpls61 = _batch_cluster_medians(
        [it[3] for it in raw_items],
        [nbrs_supp[it[0]] for it in raw_items],
        win61,
    )
    by_ch_units: dict[int, list] = {}
    for (c, ts_cl, sc_cl, _), tpl61 in zip(raw_items, init_tpls61):
        tpl = tpl61[10:51].copy()
        ch_loc = nbrs_supp[c]
        pk_loc = int(np.argmax(np.ptp(tpl, axis=0)))
        pk_ch = int(ch_loc[pk_loc])
        norm = float(np.linalg.norm(tpl))
        if norm < min_template_norm:
            continue
        by_ch_units.setdefault(c, []).append([tpl, ts_cl, pk_ch, norm, sc_cl, tpl61, False, int(c)])

    # Phase 5c: Within-channel local over-split merge (exact same logic!)
    recenter_jobs = []  # list of dicts for batched 4-step recentering
    for c in range(n_ch):
        loc_units = by_ch_units.get(c)
        if not loc_units:
            continue
        loc_units.sort(key=lambda u: -u[3])
        kept_loc = []
        for tpl, ts_cl, pk_ch, norm, sc_cl, tpl61, _, orig_c in loc_units:
            merged = False
            for ku in kept_loc:
                cos_v, _, amp_r = best_lag_cosine(ku[0], tpl, max_lag=10)
                if cos_v >= 0.91 and amp_r <= 1.28:
                    joint_raw = np.concatenate([ku[1], ts_cl])
                    ord_j = np.argsort(joint_raw, kind="mergesort")
                    joint_t = joint_raw[ord_j]
                    n_ref_j, c_j, p_j = refractory_stats(joint_t, fs, duration_s)
                    _, c_a, _ = refractory_stats(ku[1], fs, duration_s)
                    _, c_b, _ = refractory_stats(ts_cl, fs, duration_s)
                    if not (min(c_a, c_b) <= 0.12 and max(c_a, c_b) > 0.25) and (
                        n_ref_j < 2 or c_j <= 0.20 or p_j >= 0.05
                    ):
                        na_k, nb_k = len(ku[1]), len(ts_cl)
                        ku[0] = (ku[0] * na_k + tpl * nb_k) / (na_k + nb_k)
                        ku[1] = joint_t
                        ku[3] = float(np.linalg.norm(ku[0]))
                        if ku[4] is not None and sc_cl is not None:
                            ku[4] = np.concatenate([ku[4], sc_cl])[ord_j]
                        ku[6] = True
                        merged = True
                        break
            if not merged:
                kept_loc.append([tpl, ts_cl, pk_ch, norm, sc_cl, tpl61, False, orig_c])

        for _, ts_cl, pk_ch, _, sc_cl, tpl61, was_merged, orig_c in kept_loc:
            can_reuse61 = (not was_merged) and (int(pk_ch) == orig_c)
            recenter_jobs.append(
                dict(
                    ts_cl=ts_cl,
                    sc_cl=sc_cl,
                    pk_ch=int(pk_ch),
                    sup_ch=nbrs_supp[int(pk_ch)],
                    sub_ts=_trim_cluster_subsample(ts_cl, sc_cl, cd_trim_frac, max_n=max_n_tpl),
                    total_shift=0,
                    tpl_pk=None,
                    init_tpl61=tpl61 if can_reuse61 else None,
                    done=False,
                )
            )

    raw_clusters = len(recenter_jobs)

    # Phase 5d: Batched time-sequential 4-step [-30..+30] peak & primary-channel recentering!
    # Reuses Phase 5b's exact win61 template on iter 0 for unmerged same-channel clusters (saves ~1 full disk pass!).
    for _recenter in range(4):
        active_ids = [i for i, jb in enumerate(recenter_jobs) if not jb["done"]]
        if not active_ids:
            break
        if _recenter == 0:
            fetch_ids = [i for i in active_ids if recenter_jobs[i]["init_tpl61"] is None]
            fetched_map: dict[int, np.ndarray] = {}
            if fetch_ids:
                meds_f = _batch_cluster_medians(
                    [recenter_jobs[i]["sub_ts"] for i in fetch_ids],
                    [recenter_jobs[i]["sup_ch"] for i in fetch_ids],
                    win61,
                )
                for i_f, t_f in zip(fetch_ids, meds_f):
                    fetched_map[i_f] = t_f
            meds61 = [
                recenter_jobs[i]["init_tpl61"] if recenter_jobs[i]["init_tpl61"] is not None else fetched_map[i]
                for i in active_ids
            ]
            for i in active_ids:
                recenter_jobs[i]["init_tpl61"] = None
        else:
            meds61 = _batch_cluster_medians(
                [recenter_jobs[i]["sub_ts"] for i in active_ids],
                [recenter_jobs[i]["sup_ch"] for i in active_ids],
                win61,
            )
        for i, tpl61 in zip(active_ids, meds61):
            jb = recenter_jobs[i]
            abs61 = np.abs(tpl61)
            ch_max = np.max(abs61, axis=0)
            pk_loc_c = int(np.argmax(ch_max))
            switched_ch = False
            if pk_loc_c != 0:
                jb["pk_ch"] = int(jb["sup_ch"][pk_loc_c])
                jb["sup_ch"] = nbrs_supp[jb["pk_ch"]]
                switched_ch = True
            peak_t61 = int(np.argmax(abs61[:, pk_loc_c]))
            shift = peak_t61 - 30
            if (shift == 0 and not switched_ch) or (abs(jb["total_shift"] + shift) > 38):
                jb["tpl_pk"] = tpl61[10:51]
                jb["done"] = True
            else:
                jb["total_shift"] += shift
                jb["sub_ts"] = np.clip(jb["sub_ts"] + shift, 40, n_samp - 41)

    # Finish any jobs that ran all 4 recenter steps without early exit
    need_41 = [i for i, jb in enumerate(recenter_jobs) if jb["tpl_pk"] is None]
    if need_41:
        meds41 = _batch_cluster_medians(
            [recenter_jobs[i]["sub_ts"] for i in need_41],
            [recenter_jobs[i]["sup_ch"] for i in need_41],
            win41,
        )
        for i, tpl_f in zip(need_41, meds41):
            recenter_jobs[i]["tpl_pk"] = tpl_f

    # Final primary-channel alignment check (batched for the rare shifted ones)
    need_re_ch = []
    for i, jb in enumerate(recenter_jobs):
        pk_loc2 = int(np.argmax(np.max(np.abs(jb["tpl_pk"]), axis=0)))
        if pk_loc2 != 0:
            jb["pk_ch"] = int(jb["sup_ch"][pk_loc2])
            jb["sup_ch"] = nbrs_supp[jb["pk_ch"]]
            need_re_ch.append(i)
    if need_re_ch:
        meds_rc = _batch_cluster_medians(
            [recenter_jobs[i]["sub_ts"] for i in need_re_ch],
            [recenter_jobs[i]["sup_ch"] for i in need_re_ch],
            win41,
        )
        for i, tpl_f in zip(need_re_ch, meds_rc):
            recenter_jobs[i]["tpl_pk"] = tpl_f

    cand_tmpls = []
    cand_chs = []
    cand_pchs = []
    cand_cnts = []
    cand_norms = []
    cand_ts = []
    cand_sc = []
    from .waveforms import denoise_template_channels as _dn_tpl_ch

    for jb in recenter_jobs:
        tpl_pk = jb["tpl_pk"]
        pk_t_final = int(np.argmax(np.max(np.abs(tpl_pk), axis=1)))
        if pk_t_final < 10 or pk_t_final > 30:
            continue
        if adaptive_denoise:
            tpl_pk = _dn_tpl_ch(tpl_pk, len(jb["sub_ts"]), is_huber=False)
        else:
            ch_e = np.sum(tpl_pk**2, axis=0)
            tpl_pk[:, 4:] *= (ch_e[4:] >= 3.0)[None, :]
        norm_pk = float(np.linalg.norm(tpl_pk))
        if norm_pk < min_template_norm:
            continue
        ts_cl = jb["ts_cl"]
        tot_sh = jb["total_shift"]
        cand_tmpls.append(tpl_pk)
        cand_chs.append(jb["sup_ch"])
        cand_pchs.append(jb["pk_ch"])
        cand_cnts.append(len(ts_cl))
        cand_norms.append(norm_pk)
        cand_ts.append(np.clip(ts_cl + tot_sh, 40, n_samp - 41) if tot_sh != 0 else ts_cl)
        cand_sc.append(jb["sc_cl"])

    if not cand_tmpls:
        return (
            np.zeros((0, 41, c_supp), np.float32),
            np.zeros((0, c_supp), np.int32),
            np.zeros(0, np.int32),
            np.zeros(0, np.int32),
            dict(
                seconds=time.perf_counter() - t0,
                s4_s=dt_s4,
                s5_s=time.perf_counter() - t_s5,
                n_discover_events=n_disc,
                raw_clusters=0,
                dedup_templates=0,
            ),
        )

    # 4) Global cross-channel template deduplication & refractory-verified spike-train consolidation
    order_g = np.argsort([-n * math.sqrt(cnt) for n, cnt in zip(cand_norms, cand_cnts)])
    keep_idx = []
    kept_ts_list: list[list[np.ndarray]] = []
    kept_sorted_ts: list[np.ndarray] = []
    kept_sorted_sc: list[np.ndarray | None] = []
    kept_ref: list[tuple[int, float, float]] = []
    for idx in order_g:
        tpl_i = cand_tmpls[idx]
        ch_i = cand_chs[idx]
        pc_i = cand_pchs[idx]
        ord_i = np.argsort(cand_ts[idx], kind="mergesort")
        ts_i_raw = cand_ts[idx][ord_i]
        sc_i_raw = cand_sc[idx][ord_i] if cand_sc[idx] is not None else None
        n_ref_i, c_i_raw, p_i_raw = refractory_stats(ts_i_raw, fs, duration_s)
        dirty_i = (c_i_raw > 0.25) and (n_ref_i >= 2)
        matched_pos = -1
        matched_lag = 0
        for k_pos, k_idx in enumerate(keep_idx):
            pc_k = cand_pchs[k_idx]
            if dmat[pc_i, pc_k] > 65.0:
                continue
            ch_k = cand_chs[k_idx]
            cos_v, lag_v, amp_r = best_lag_cosine_ch(tpl_i, ch_i, cand_tmpls[k_idx], ch_k, 12)
            if cos_v >= 0.87 and amp_r <= 1.38:
                if cluster_all_spikes:
                    # Refractory guard: NEVER re-merge two distinct co-firing neurons that Louvain/split
                    # just separated, and NEVER let a dirty mixed/MUA blob swallow a clean single unit!
                    ts_k = kept_sorted_ts[k_pos]
                    ts_add_c = np.clip(ts_i_raw + lag_v, 40, n_samp - 41) if lag_v != 0 else ts_i_raw
                    if len(ts_k) > 0 and len(ts_add_c) > 0:
                        pos_d = np.searchsorted(ts_k, ts_add_c)
                        d_r = np.abs(ts_add_c - ts_k[np.clip(pos_d, 0, len(ts_k) - 1)])
                        d_l = np.abs(ts_add_c - ts_k[np.clip(pos_d - 1, 0, len(ts_k) - 1)])
                        coinc_f = float(np.mean(np.minimum(d_r, d_l) <= 12))
                    else:
                        coinc_f = 0.0
                    if coinc_f < 0.25:
                        n_ref_k, c_k, p_k = kept_ref[k_pos]
                        dirty_k = (c_k > 0.25) and (n_ref_k >= 2)
                        if (c_k <= 0.12 and dirty_i) or (c_i_raw <= 0.12 and dirty_k):
                            continue
                        jt = np.sort(np.concatenate([ts_k, ts_add_c]))
                        if len(jt) > 1:
                            jt = jt[np.concatenate([[True], np.diff(jt) > 12])]
                        n_ref_j, c_j, p_j = refractory_stats(jt, fs, duration_s)
                        if n_ref_j >= 2 and p_j < 0.01 and c_j > max(0.22, max(c_k, c_i_raw) + 0.04):
                            continue
                matched_pos = k_pos
                matched_lag = lag_v
                break
        if matched_pos < 0:
            keep_idx.append(int(idx))
            kept_ts_list.append([ts_i_raw])
            kept_sorted_ts.append(ts_i_raw)
            kept_sorted_sc.append(sc_i_raw)
            kept_ref.append((n_ref_i, c_i_raw, p_i_raw))
        elif cluster_all_spikes:
            # Consolidate neighbor-channel duplicate detections into the kept unit (preserves 100% of spikes!)
            ts_add = np.clip(ts_i_raw + matched_lag, 40, n_samp - 41) if matched_lag != 0 else ts_i_raw
            kept_ts_list[matched_pos].append(ts_add)
            jt_cat = np.concatenate([kept_sorted_ts[matched_pos], ts_add])
            ord_jm = np.argsort(jt_cat, kind="mergesort")
            jt_m = jt_cat[ord_jm]
            sc_m = (
                np.concatenate([kept_sorted_sc[matched_pos], sc_i_raw])[ord_jm]
                if (kept_sorted_sc[matched_pos] is not None and sc_i_raw is not None)
                else None
            )
            if len(jt_m) > 1:
                keep_m = np.concatenate([[True], np.diff(jt_m) > 12])
                jt_m = jt_m[keep_m]
                if sc_m is not None:
                    sc_m = sc_m[keep_m]
            kept_sorted_ts[matched_pos] = jt_m
            kept_sorted_sc[matched_pos] = sc_m
            kept_ref[matched_pos] = refractory_stats(jt_m, fs, duration_s)

    unit_ts = kept_sorted_ts if cluster_all_spikes else [parts[0] for parts in kept_ts_list]
    unit_scores = kept_sorted_sc if (scores is not None and cluster_all_spikes) else None

    templates = np.stack([cand_tmpls[i] for i in keep_idx], axis=0).astype(np.float32)
    tmpl_chs = np.stack([cand_chs[i] for i in keep_idx], axis=0).astype(np.int32)
    unit_chs = np.asarray([cand_pchs[i] for i in keep_idx], dtype=np.int32)
    unit_cnts = np.asarray([len(ts) for ts in unit_ts], dtype=np.int32)

    dt_s5 = time.perf_counter() - t_s5
    info = dict(
        seconds=time.perf_counter() - t0,
        s4_s=dt_s4,
        s5_s=dt_s5,
        n_discover_events=n_disc,
        raw_clusters=raw_clusters,
        dedup_templates=len(keep_idx),
        _unit_ts=unit_ts,
        _unit_scores=unit_scores,
    )
    if log_fn:
        log_fn(
            f"  [Stage 5]  Graph clustering + template dedup done in {dt_s5:.2f}s | "
            f"raw_clusters={raw_clusters} -> unique_templates={len(keep_idx)}"
        )
    return templates, tmpl_chs, unit_chs, unit_cnts, info
