"""Refine assignments by comparing local templates."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
from scipy.spatial.distance import cdist

from .buffers import extract_windows_sequential
from .progress import track
from .recovery import LogRateCandidates
from .runtime import seed_torch
from .streaming import zca_blocks
from .subtraction import (
    _apply_clean_peel_gpu,
    _prepare_clean_peel_gpu,
    compute_peeled_residual_chunk,
    prepare_deriv_templates,
)

# =============================================================================
# Item 2: Multi-Template Cross-Attention Competitive Verifier & Reassigner
# =============================================================================


@njit(cache=True, nogil=True)
def _dedup_unit_spikes_numba(
    st: np.ndarray,
    su: np.ndarray,
    sp: np.ndarray,
    rad_t: int = 12,
) -> np.ndarray:
    """Deduplicate spikes of the same unit within +/-rad_t samples, keeping highest posterior."""
    n = len(st)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    keys = su.astype(np.int64) * 10000000000 + st.astype(np.int64)
    ord_k = np.argsort(keys)
    keep = np.zeros(n, dtype=np.uint8)
    i = 0
    while i < n:
        u0 = su[ord_k[i]]
        j = i
        while j < n and su[ord_k[j]] == u0:
            j += 1
        run_len = j - i
        if run_len == 1:
            keep[ord_k[i]] = 1
        else:
            sc_run = np.empty(run_len, dtype=np.float32)
            t_run = np.empty(run_len, dtype=np.int64)
            for r in range(run_len):
                sc_run[r] = sp[ord_k[i + r]]
                t_run[r] = st[ord_k[i + r]]
            r_ord = np.argsort(-sc_run)
            sup = np.zeros(run_len, dtype=np.uint8)
            for rr in range(run_len):
                r = r_ord[rr]
                if sup[r]:
                    continue
                keep[ord_k[i + r]] = 1
                tr = t_run[r]
                q = r - 1
                while q >= 0 and (tr - t_run[q]) <= rad_t:
                    sup[q] = 1
                    q -= 1
                q = r + 1
                while q < run_len and (t_run[q] - tr) <= rad_t:
                    sup[q] = 1
                    q += 1
        i = j
    return np.flatnonzero(keep)


class SpikeAttnRefiner(nn.Module):
    """~65K-param Multi-Template Cross-Attention + Gram-Biased Competitive Self-Attention Refiner
    with a learnable Reject/Noise token. Simultaneously verifies spikes AND performs non-greedy
    multi-template reassignment when a competing neighbor explains X_iso cleanly."""

    def __init__(self, c_loc: int = 8, k_slots: int = 6, d_model: int = 48, n_heads: int = 4):
        super().__init__()
        self.c_loc = c_loc
        self.k_slots = k_slots
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.slot_cnn = nn.Sequential(
            nn.Conv1d(4 * c_loc, d_model, kernel_size=5, padding=2),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.slot_fuse = nn.Sequential(
            nn.Linear(2 * d_model + 9, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.wave_enc = nn.Sequential(
            nn.Conv1d(c_loc, d_model, kernel_size=5, padding=2),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.pos_t = nn.Parameter(torch.randn(1, 21, d_model) * 0.02)
        self.reject_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.norm_q1 = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_x = nn.Linear(d_model, d_model)
        self.k_x = nn.Linear(d_model, d_model)
        self.v_x = nn.Linear(d_model, d_model)
        self.o_x = nn.Linear(d_model, d_model)

        self.norm_q2 = nn.LayerNorm(d_model)
        self.qkv_s = nn.Linear(d_model, 3 * d_model)
        self.o_s = nn.Linear(d_model, d_model)
        self.gram_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.2))

        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(
        self,
        slot_seq: torch.Tensor,  # [B, K, 4*c_loc, 21]
        slot_stat: torch.Tensor,  # [B, K, 9]
        x_raw: torch.Tensor,  # [B, c_loc, 21]
        gram: torch.Tensor,  # [B, K, K]
        slot_mask: torch.Tensor,  # [B, K] bool
    ) -> torch.Tensor:
        B, K, C4, L = slot_seq.shape
        H, dh = self.n_heads, self.d_head
        scale = dh**-0.5

        hs = self.slot_cnn(slot_seq.reshape(B * K, C4, L))
        hs_pool = torch.cat([hs.mean(dim=2), hs[:, :, 7:14].mean(dim=2)], dim=1).view(B, K, 2 * self.d_model)
        q_tpl = self.slot_fuse(torch.cat([hs_pool, slot_stat], dim=2)) * slot_mask.unsqueeze(2).to(slot_seq.dtype)

        q_rej = self.reject_tok.expand(B, 1, self.d_model).to(q_tpl.dtype)
        q = torch.cat([q_tpl, q_rej], dim=1)
        full_mask = torch.cat([slot_mask, torch.ones((B, 1), device=slot_mask.device, dtype=torch.bool)], dim=1)

        kv = self.wave_enc(x_raw).transpose(1, 2) + self.pos_t
        qn = self.norm_q1(q)
        kvn = self.norm_kv(kv)
        Q = self.q_x(qn).view(B, K + 1, H, dh).transpose(1, 2)
        K_w = self.k_x(kvn).view(B, L, H, dh).transpose(1, 2)
        V_w = self.v_x(kvn).view(B, L, H, dh).transpose(1, 2)
        ax = F.softmax((Q @ K_w.transpose(-2, -1)) * scale, dim=-1)
        q = q + self.o_x((ax @ V_w).transpose(1, 2).contiguous().view(B, K + 1, self.d_model))

        qn2 = self.norm_q2(q)
        qkv = self.qkv_s(qn2).view(B, K + 1, 3, H, dh).permute(2, 0, 3, 1, 4)
        Qs, Ks, Vs = qkv[0], qkv[1], qkv[2]
        g_pad = F.pad(gram, (0, 1, 0, 1), value=0.0)
        as_ = (Qs @ Ks.transpose(-2, -1)) * scale + self.gram_scale * g_pad.unsqueeze(1)
        as_ = as_.masked_fill((~full_mask).view(B, 1, 1, K + 1), -1e4)
        as_ = F.softmax(as_, dim=-1)
        q = q + self.o_s((as_ @ Vs).transpose(1, 2).contiguous().view(B, K + 1, self.d_model))

        q = q + self.ff(self.norm_ff(q))
        logits = self.head(q).squeeze(2)
        return logits.masked_fill(~full_mask, -1e4)


def _build_competitive_slot_features_gpu(
    X_iso: torch.Tensor,  # [N, 21, c_loc_eff]
    T_slots: torch.Tensor,  # [N, K, 27, c_loc_eff]
    slot_mask: torch.Tensor,  # [N, K] bool
    c_pad: int = 8,
):
    N, L, C = X_iso.shape
    K = T_slots.shape[1]
    T_unf = T_slots.unfold(2, 21, 1).permute(0, 1, 2, 4, 3)  # [N, K, 7, 21, C]
    T_c0 = T_unf[:, :, 3, :, :]
    ch_en = (T_c0 * T_c0).sum(dim=2)
    ch_act = (ch_en >= 0.05 * ch_en.amax(dim=2, keepdim=True).clamp_min(1e-6)).to(X_iso.dtype)
    T_unf_a = T_unf * ch_act.view(N, K, 1, 1, C)
    tn2_all = (T_unf_a * T_unf_a).sum(dim=(3, 4)).clamp_min(1e-4)
    tn_all = tn2_all.sqrt()
    dot_all = torch.einsum("ntc,nkltc->nkl", X_iso, T_unf_a)
    best_j = (dot_all / tn_all).argmax(dim=2)
    best_j[:, 0] = 3
    best_dt = (3 - best_j).to(X_iso.dtype)

    j_exp = best_j.view(N, K, 1, 1, 1).expand(N, K, 1, 21, C)
    T_al = torch.gather(T_unf_a, 2, j_exp).squeeze(2)
    tn2 = torch.gather(tn2_all, 2, best_j.unsqueeze(2)).squeeze(2)
    tn = tn2.sqrt()
    dot_al = torch.gather(dot_all, 2, best_j.unsqueeze(2)).squeeze(2)
    a_al = (dot_al / tn2).clamp(0.45, 1.95)

    X_m = X_iso.unsqueeze(1) * ch_act.unsqueeze(2)
    R_m = X_m - a_al.view(N, K, 1, 1) * T_al

    e_r = (R_m * R_m).sum(dim=(2, 3))
    e_x = (X_m * X_m).sum(dim=(2, 3)).clamp_min(1e-6)
    cos_m = dot_al / (e_x.sqrt() * tn.clamp_min(1e-4))
    n_act = ch_act.sum(dim=2).clamp_min(1.0)
    z_res = ((e_r - 21.0 * n_act) / (2.0 * (21.0 * n_act).sqrt())).clamp(-4.0, 20.0) * 0.2
    snr_m = (dot_al / tn.clamp_min(1e-4)).clamp(-5.0, 40.0) * 0.1
    dot_cen = (X_m[:, :, 8:13, :] * T_al[:, :, 8:13, :]).sum(dim=(2, 3))
    cen_frac = (dot_cen / dot_al.clamp_min(1e-4)).clamp(-1.0, 2.0)
    max_r = (R_m.abs().amax(dim=(2, 3)) * 0.2).clamp(0.0, 4.0)
    is_s0 = torch.zeros((N, K), device=X_iso.device, dtype=X_iso.dtype)
    is_s0[:, 0] = 1.0
    slot_stat = torch.stack(
        [
            a_al,
            cos_m.clamp(-1.0, 1.0),
            z_res,
            snr_m,
            torch.log1p(tn) * 0.3,
            n_act / float(c_pad),
            cen_frac,
            max_r,
            is_s0,
        ],
        dim=2,
    ) * slot_mask.unsqueeze(2).to(X_iso.dtype)

    T_hat = T_al / tn.clamp_min(1.0).view(N, K, 1, 1)
    Th_f = T_hat.reshape(N, K, -1)
    gram = torch.bmm(Th_f, Th_f.transpose(1, 2)).clamp(-1.0, 1.0)

    if C < c_pad:
        pz = torch.zeros((N, K, 21, c_pad - C), device=X_iso.device, dtype=X_iso.dtype)
        X_m = torch.cat([X_m, pz], dim=3)
        T_al = torch.cat([T_al, pz], dim=3)
        R_m = torch.cat([R_m, pz], dim=3)
        X_raw_p = torch.cat([X_iso, torch.zeros((N, 21, c_pad - C), device=X_iso.device, dtype=X_iso.dtype)], dim=2)
    else:
        X_raw_p = X_iso

    inv_tn = (1.0 / tn.clamp_min(1.0)).view(N, K, 1, 1)
    slot_seq = torch.cat(
        [
            (X_m * inv_tn).clamp(-3.0, 3.0).transpose(2, 3),
            (T_al * inv_tn).transpose(2, 3),
            (R_m * inv_tn).clamp(-3.0, 3.0).transpose(2, 3),
            (R_m * 0.2).clamp(-3.0, 3.0).transpose(2, 3),
        ],
        dim=2,
    ) * slot_mask.view(N, K, 1, 1).to(X_iso.dtype)
    x_raw = (X_raw_p * 0.2).clamp(-4.0, 4.0).transpose(1, 2)
    return slot_seq, slot_stat, x_raw, gram, best_dt, a_al


def post_6d_competitive_attn_refiner(
    zca: np.ndarray,
    coords: np.ndarray,
    fs: float,
    st_base: np.ndarray,
    su_base: np.ndarray,
    sa_base: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    unit_chs: np.ndarray,
    *,
    T_bank: np.ndarray | None = None,
    drift_segs: list[tuple[int, int, int]] | None = None,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    pitch: float = 20.0,
    th_match_z: float = 4.3,
    enable_role_4a: bool = True,
    enable_role_4b: bool = True,
    enable_role_4b_wide: bool = True,
    log_rate: LogRateCandidates | None = None,
    role_4a_contam_gate: float = 0.0,
    re_thresh: float = 0.72,
    re_margin: float = 0.22,
    ref_re_thresh: float = 0.50,
    prune_contam_u: float = 0.45,
    prune_rej_thresh: float = 0.80,
    taus_4b: tuple[float, ...] = (0.98, 0.96, 0.95, 0.94),
    tau_lowfr: float = 0.96,
    snr_min: float = 3.0,
    snr_max: float = 9.5,
    min_unit_zb: float = 3.10,
    max_base_contam: float = 0.80,
    max_base_ref_frac: float = 0.025,
    th_floor: float = 3.30,
    amp_min_weak: float = 0.62,
    amp_max_weak: float = 1.45,
    c_loc: int = 8,
    k_slots: int = 6,
    n_train: int = 32000,
    train_steps: int = 320,
    batch_size: int = 192,
    n_bg_chunks: int = 4,
    chunk_samples: int = 131072,
    seed: int = 42,
    ks4_arch: bool = False,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Plan 4: Post-Stage-6d Multi-Template Cross-Attention Competitive Refiner 2.0 (~12-25s GPU).
    Trains SpikeAttnRefiner on the CLEAN final post-6d templates (all duplicates/shadows removed,
    neighbor slots ranked by waveform cosine overlap) and executes two complementary roles:
      - Role 4A: Refractory-aware non-greedy reassignment for overlapping weak/medium units +
        conservative high-contamination FP pruning (resolves same-channel weak-vs-weak confusion!).
      - Role 4B: Full-Rank (U_t12 -> 41xC_s) peeled-residual weak-unit candidate proposal scored
        competitively via SpikeAttnRefiner p_own, accepted via high-tau shell sweep + physics brakes.
    """
    from .bank import assign_spike_drift_states
    from .detection import _spacetime_nms_numba
    from .metrics import refractory_stats

    t0_wall = time.perf_counter()
    n_samp, n_ch = zca.shape
    dur_s = float(n_samp) / float(fs)
    U = len(templates)
    N = len(st_base)
    if U == 0 or N == 0 or n_samp < 512:
        return st_base, su_base, sa_base, dict(seconds=0.0, n_reassigned=0, n_pruned=0, n_added=0)

    use_drift = bool(
        T_bank is not None
        and T_bank.ndim == 4
        and T_bank.shape[0] > 1
        and drift_segs is not None
        and drift_t_edges is not None
        and drift_bin_states is not None
    )
    bank = T_bank if use_drift else templates[None, :, :, :]
    B, _, W_t, C_s = bank.shape
    sp_base = (
        assign_spike_drift_states(st_base, drift_t_edges, drift_bin_states, fs)
        if use_drift
        else np.zeros(N, dtype=np.int32)
    )
    peel_tmpls = T_bank if use_drift else templates
    peel_states = sp_base if use_drift else None
    d_peel, dn2_peel = prepare_deriv_templates(peel_tmpls)

    seed_torch(seed, device)
    rng = np.random.default_rng(seed)
    c_loc_eff = min(int(c_loc), n_ch)
    dmat_ch = cdist(coords, coords)

    # 1. Pre-index base trains, refractory stats, local channels, and cosine-ranked rival slots
    ord_b = np.argsort(su_base, kind="mergesort")
    ub_s = su_base[ord_b]
    uniq_b, st_bi, cnt_bi = np.unique(ub_s, return_index=True, return_counts=True)
    base_trains = [np.empty(0, dtype=np.int64) for _ in range(U)]
    base_states_u = [np.empty(0, dtype=np.int32) for _ in range(U)]
    c0_arr = np.ones(U, dtype=np.float32)
    nr0_arr = np.zeros(U, dtype=np.int32)
    rf0_arr = np.ones(U, dtype=np.float32)
    for u_val, s_i, c_i in zip(uniq_b, st_bi, cnt_bi):
        u_i = int(u_val)
        sl = ord_b[int(s_i) : int(s_i + c_i)]
        o_t = np.argsort(st_base[sl], kind="mergesort")
        sl = sl[o_t]
        tr_u = st_base[sl]
        base_trains[u_i] = tr_u
        base_states_u[u_i] = sp_base[sl]
        if len(tr_u) >= 2:
            nr_u, c_u, _ = refractory_stats(tr_u, fs, dur_s)
            nr0_arr[u_i] = int(nr_u)
            c0_arr[u_i] = float(c_u)
            rf0_arr[u_i] = float(nr_u) / float(len(tr_u))

    ch_en_bu = np.sum(bank[:, :, 10:31, :].astype(np.float64) ** 2, axis=2)
    u_loc_chs = np.empty((B, U, c_loc_eff), dtype=np.int32)
    t_norm_bu = np.zeros((B, U), dtype=np.float32)
    for b in range(B):
        for u in range(U):
            ord_c = np.argsort(-ch_en_bu[b, u])
            top_c = tmpl_chs[u, ord_c[: min(c_loc_eff, C_s)]]
            if len(top_c) < c_loc_eff:
                pch = int(top_c[0])
                extra = [int(c) for c in np.argsort(dmat_ch[pch]) if int(c) not in set(top_c)]
                top_c = np.concatenate([top_c, np.asarray(extra[: c_loc_eff - len(top_c)], dtype=np.int32)])
            u_loc_chs[b, u] = top_c[:c_loc_eff]
            t_norm_bu[b, u] = float(np.sqrt(max(float(np.sum(ch_en_bu[b, u, ord_c[: min(6, C_s)]])), 1e-8)))

    valid_b_idx, valid_u_idx = np.nonzero(t_norm_bu > 1.5)
    if len(valid_u_idx) == 0:
        return (
            st_base,
            su_base,
            sa_base,
            dict(seconds=time.perf_counter() - t0_wall, n_reassigned=0, n_pruned=0, n_added=0),
        )

    ch_to_loc = np.full((U, n_ch), -1, dtype=np.int16)
    for u in range(U):
        ch_to_loc[u, tmpl_chs[u]] = np.arange(C_s, dtype=np.int16)

    u_pchs = u_loc_chs[B // 2, :, 0]
    dmat_u = cdist(coords[u_pchs], coords[u_pchs])
    u_slots = np.full((U, k_slots), -1, dtype=np.int32)
    T_mid = bank[B // 2, :, 10:31, :]
    for u in range(U):
        u_slots[u, 0] = u
        vs = np.flatnonzero((dmat_u[u] <= 65.0) & (np.arange(U) != u))
        if len(vs) > 0:
            cu = u_loc_chs[B // 2, u]
            lu = ch_to_loc[u, cu]
            tu = np.where(lu[None, :] >= 0, T_mid[u, :, np.maximum(lu, 0)].T, 0.0)
            nu = float(np.linalg.norm(tu)) + 1e-6
            scored_nb = []
            for v in vs:
                lv = ch_to_loc[v, cu]
                if not np.any(lv >= 0):
                    continue
                tv = np.where(lv[None, :] >= 0, T_mid[v, :, np.maximum(lv, 0)].T, 0.0)
                nv = float(np.linalg.norm(tv)) + 1e-6
                cos_uv = float(np.sum(tu * tv)) / (nu * nv)
                if cos_uv < 0.90:
                    scored_nb.append((abs(cos_uv), -float(dmat_u[u, v]), int(v)))
            scored_nb.sort(reverse=True)
            for m_i, (_, _, v_i) in enumerate(scored_nb[: k_slots - 1]):
                u_slots[u, 1 + m_i] = v_i

    # 2. Train SpikeAttnRefiner 2.0 on CLEAN post-6d templates (~3-8s GPU)
    t_tr0 = time.perf_counter()
    win_len = min(32768, max(256, n_samp - 80))
    n_cp = min(max(1, int(n_bg_chunks)), max(1, (n_samp - 80) // win_len))
    pool_starts = np.linspace(40, max(40, n_samp - win_len - 40), n_cp, dtype=np.int64)
    res_pool = np.concatenate(
        [
            compute_peeled_residual_chunk(
                zca,
                int(ps),
                min(n_samp, int(ps) + win_len),
                st_base,
                su_base,
                sa_base,
                peel_tmpls,
                tmpl_chs,
                d_peel,
                dn2_peel,
                spike_states=peel_states,
            )
            for ps in pool_starts
        ],
        axis=0,
    )
    L_pool = len(res_pool)

    T_bank_g = torch.from_numpy(np.ascontiguousarray(bank)).to(device)
    u_loc_chs_g = torch.from_numpy(u_loc_chs.astype(np.int64)).to(device)
    ch_to_loc_g = torch.from_numpy(ch_to_loc.astype(np.int64)).to(device)
    u_slots_g = torch.from_numpy(u_slots.astype(np.int64)).to(device)
    res_pool_g = torch.from_numpy(np.ascontiguousarray(res_pool)).to(device)
    offs21_g = torch.arange(-10, 11, device=device, dtype=torch.long)

    def _gather_slots_27_gpu(b_g: torch.Tensor, u0_g: torch.Tensor):
        n = len(u0_g)
        slots = u_slots_g[u0_g]
        mask = slots >= 0
        u_safe = slots.clamp_min(0)
        loc_chs = u_loc_chs_g[b_g, u0_g]
        loc_in_v = ch_to_loc_g[u_safe.unsqueeze(2), loc_chs.unsqueeze(1)]
        has_c = (loc_in_v >= 0) & mask.unsqueeze(2)
        loc_s = loc_in_v.clamp_min(0)
        b_exp = b_g.view(n, 1, 1).expand(n, k_slots, c_loc_eff)
        u_exp = u_safe.unsqueeze(2).expand(n, k_slots, c_loc_eff)
        T27 = T_bank_g[b_exp, u_exp, 7:34, loc_s].permute(0, 1, 3, 2) * has_c.unsqueeze(2).to(T_bank_g.dtype)
        tn_s = torch.sqrt((T27[:, :, 3:24, :] ** 2).sum(dim=(2, 3)).clamp_min(1e-6))
        mask = mask & (tn_s > 1.2)
        return T27, mask, slots

    n_vbu = len(valid_u_idx)
    w_bu = 0.35 / n_vbu + 0.65 * (1.0 / np.maximum(t_norm_bu[valid_b_idx, valid_u_idx], 2.5))
    w_bu /= w_bu.sum()
    nb_mask_v = u_slots[valid_u_idx, 1] >= 0
    vb_nb, vu_nb = valid_b_idx[nb_mask_v], valid_u_idx[nb_mask_v]
    w_nb = None
    if len(vu_nb) > 0:
        w_nb = 0.35 / len(vu_nb) + 0.65 * (1.0 / np.maximum(t_norm_bu[vb_nb, vu_nb], 2.5))
        w_nb /= w_nb.sum()

    def _sample_bu(n: int, need_nb: bool = False):
        if need_nb and len(vu_nb) > 0:
            pk = rng.choice(len(vu_nb), size=n, replace=True, p=w_nb)
            return torch.from_numpy(vb_nb[pk].astype(np.int64)).to(device), torch.from_numpy(
                vu_nb[pk].astype(np.int64)
            ).to(device)
        pk = rng.choice(n_vbu, size=n, replace=True, p=w_bu)
        return torch.from_numpy(valid_b_idx[pk].astype(np.int64)).to(device), torch.from_numpy(
            valid_u_idx[pk].astype(np.int64)
        ).to(device)

    def _sample_bg(b_g: torch.Tensor, u0_g: torch.Tensor) -> torch.Tensor:
        tr = torch.randint(25, max(26, L_pool - 26), (len(b_g),), device=device)
        return res_pool_g[tr[:, None, None] + offs21_g[None, :, None], u_loc_chs_g[b_g, u0_g][:, None, :]]

    with torch.no_grad():
        n_valid_tot = n_train // 2
        n_re_req = int(0.20 * n_train) if len(vu_nb) > 0 else 0
        n_bg = int(0.28 * n_train)
        n_unm = int(0.12 * n_train)
        n_ec = n_train - n_valid_tot - n_bg - n_unm
        X_l, b_l, u0_l, y_l = [], [], [], []

        n_re_got = 0
        if n_re_req > 0:
            br, ur = _sample_bu(n_re_req, need_nb=True)
            T27_r, mr, _ = _gather_slots_27_gpu(br, ur)
            nb_ok = mr[:, 1:].float()
            has_any = nb_ok.sum(dim=1) > 0
            br, ur, T27_r, nb_ok = br[has_any], ur[has_any], T27_r[has_any], nb_ok[has_any]
            n_re_got = len(br)
            if n_re_got > 0:
                m_pick = 1 + torch.multinomial(nb_ok, 1).squeeze(1)
                dt_r = torch.randint(-3, 4, (n_re_got,), device=device)
                jr = 3 - dt_r
                row_r = torch.arange(n_re_got, device=device)
                T_src_r = T27_r[row_r, m_pick].unfold(1, 21, 1).permute(0, 1, 3, 2)[row_r, jr]
                tn_r = (T_src_r**2).sum(dim=(1, 2)).clamp_min(4.0).sqrt()
                sig_bio_a = 0.13 if (ks4_arch and B == 1) else 0.18
                sig_r = torch.sqrt(sig_bio_a**2 + 1.0 / (tn_r * tn_r))
                a_r = (1.0 + torch.randn(n_re_got, device=device) * sig_r).clamp(
                    0.58 if (ks4_arch and B == 1) else 0.55, 1.50 if (ks4_arch and B == 1) else 1.55
                )
                X_l.append(a_r.view(-1, 1, 1) * T_src_r + _sample_bg(br, ur))
                b_l.append(br)
                u0_l.append(ur)
                y_l.append(m_pick)

        n_s0 = n_valid_tot - n_re_got
        b0, u0 = _sample_bu(n_s0)
        T27_0, _, _ = _gather_slots_27_gpu(b0, u0)
        dt0 = torch.where(
            torch.rand(n_s0, device=device) < 0.25,
            torch.randint(0, 2, (n_s0,), device=device) * 2 - 1,
            torch.zeros(n_s0, device=device, dtype=torch.long),
        )
        T_src0 = T27_0[:, 0].unfold(1, 21, 1).permute(0, 1, 3, 2)[torch.arange(n_s0, device=device), 3 - dt0]
        tn0 = (T_src0**2).sum(dim=(1, 2)).clamp_min(4.0).sqrt()
        sig_bio_a0 = 0.13 if (ks4_arch and B == 1) else 0.18
        sig0 = torch.sqrt(sig_bio_a0**2 + 1.0 / (tn0 * tn0))
        a0 = (1.0 + torch.randn(n_s0, device=device) * sig0).clamp(
            0.58 if (ks4_arch and B == 1) else 0.55, 1.50 if (ks4_arch and B == 1) else 1.55
        )
        X_l.append(a0.view(-1, 1, 1) * T_src0 + _sample_bg(b0, u0))
        b_l.append(b0)
        u0_l.append(u0)
        y_l.append(torch.zeros(n_s0, device=device, dtype=torch.long))

        k_sub = (n_bg + 3) // 4
        n_sub = n_bg * 12
        xb_l, bb_l, ub_l = [], [], []
        for _ in range(4):
            bc, uc = _sample_bu(n_sub)
            bg_c = _sample_bg(bc, uc)
            T27_c, _, _ = _gather_slots_27_gpu(bc, uc)
            T0_c = T27_c[:, 0, 3:24, :]
            tn_c = (T0_c**2).sum(dim=(1, 2)).clamp_min(1e-4).sqrt()
            snr_c = (bg_c * T0_c).sum(dim=(1, 2)) / tn_c
            _, ti = torch.topk(snr_c, k=k_sub)
            xb_l.append(bg_c[ti])
            bb_l.append(bc[ti])
            ub_l.append(uc[ti])
            del bg_c, T27_c
        X_l.append(torch.cat(xb_l, dim=0)[:n_bg])
        b_l.append(torch.cat(bb_l, dim=0)[:n_bg])
        u0_l.append(torch.cat(ub_l, dim=0)[:n_bg])
        y_l.append(torch.full((n_bg,), k_slots, device=device, dtype=torch.long))

        bu_m, uu_m = _sample_bu(n_unm)
        b_rem, u_rem = _sample_bu(n_unm)
        T27_rem, _, _ = _gather_slots_27_gpu(b_rem, u_rem)
        w_rem = torch.roll(T27_rem[:, 0, 3:24, :], shifts=min(3, max(1, c_loc_eff - 1)), dims=2)
        T27_loc, _, _ = _gather_slots_27_gpu(bu_m, uu_m)
        T_loc_c = T27_loc[:, :, 3:24, :]
        wn = (w_rem**2).sum(dim=(1, 2)).clamp_min(1e-4).sqrt()
        tn_loc = (T_loc_c**2).sum(dim=(2, 3)).clamp_min(1.0).sqrt()
        max_cos = ((w_rem.unsqueeze(1) * T_loc_c).sum(dim=(2, 3)) / (wn.unsqueeze(1) * tn_loc)).amax(dim=1)
        a_unm = (0.50 + 0.85 * torch.rand(n_unm, device=device)) * (max_cos < 0.78).float()
        X_l.append(a_unm.view(-1, 1, 1) * w_rem + _sample_bg(bu_m, uu_m))
        b_l.append(bu_m)
        u0_l.append(uu_m)
        y_l.append(torch.full((n_unm,), k_slots, device=device, dtype=torch.long))

        be, ue = _sample_bu(n_ec)
        loc_ce = u_loc_chs_g[be, ue]
        loc_in_e = ch_to_loc_g[ue.unsqueeze(1), loc_ce]
        T41_e = (
            T_bank_g[be.unsqueeze(1), ue.unsqueeze(1), :, loc_in_e.clamp_min(0)].permute(0, 2, 1)
            * (loc_in_e >= 0).unsqueeze(1).float()
        )
        is_gh = torch.rand(n_ec, device=device) < 0.35
        lag_e = torch.where(
            is_gh,
            torch.zeros(n_ec, device=device, dtype=torch.long),
            torch.randint(5, 11, (n_ec,), device=device) * (torch.randint(0, 2, (n_ec,), device=device) * 2 - 1),
        )
        T_ec = T41_e[torch.arange(n_ec, device=device)[:, None], (20 + lag_e)[:, None] + offs21_g[None, :]]
        a_ec = torch.where(
            is_gh, 0.25 + 0.15 * torch.rand(n_ec, device=device), 0.70 + 0.70 * torch.rand(n_ec, device=device)
        )
        X_l.append(a_ec.view(-1, 1, 1) * T_ec + _sample_bg(be, ue))
        b_l.append(be)
        u0_l.append(ue)
        y_l.append(torch.full((n_ec,), k_slots, device=device, dtype=torch.long))

        X_tr, b_tr, u0_tr, y_tr = torch.cat(X_l), torch.cat(b_l), torch.cat(u0_l), torch.cat(y_l)
        res_pool_g = None

    net_a = SpikeAttnRefiner(c_loc=c_loc, k_slots=k_slots, d_model=48, n_heads=4).to(device)
    opt = torch.optim.AdamW(net_a.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(train_steps, 1), eta_min=2e-4)
    use_bf16 = device.type == "cuda"
    perm = torch.randperm(len(y_tr), device=device)
    n_val = min(2048, len(y_tr) // 10)
    val_idx, trn_idx = perm[:n_val], perm[n_val:]

    net_a.train()
    for _ in track(log_fn, range(train_steps), "Train refiner", 0.03, 0.15):
        bi = trn_idx[torch.randint(0, len(trn_idx), (batch_size,), device=device)]
        with torch.no_grad():
            T27_b, m_b, _ = _gather_slots_27_gpu(b_tr[bi], u0_tr[bi])
            seq_b, stat_b, xr_b, g_b, _, _ = _build_competitive_slot_features_gpu(X_tr[bi], T27_b, m_b, c_pad=c_loc)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = F.cross_entropy(net_a(seq_b, stat_b, xr_b, g_b, m_b).float(), y_tr[bi], label_smoothing=0.02)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net_a.parameters(), 2.0)
        opt.step()
        sched.step()

    net_a.eval()
    with torch.inference_mode():
        T27_v, m_v, _ = _gather_slots_27_gpu(b_tr[val_idx], u0_tr[val_idx])
        seq_v, stat_v, xr_v, g_v, _, _ = _build_competitive_slot_features_gpu(X_tr[val_idx], T27_v, m_v, c_pad=c_loc)
        val_acc = float((net_a(seq_v, stat_v, xr_v, g_v, m_v).argmax(dim=1) == y_tr[val_idx]).float().mean().item())
    del X_tr, b_tr, u0_tr, y_tr
    dt_tr = time.perf_counter() - t_tr0

    st_cur, su_cur, sa_cur = st_base.copy(), su_base.copy(), sa_base.copy()
    n_re_ok = 0
    n_pruned = 0
    ref_s = int(round(1.5e-3 * fs))

    # Prepare shared GPU peeling tables ONCE for Role 4A and Role 4B (eliminates 2x 1200s CPU peeling!)
    cp_gpu_6f = _prepare_clean_peel_gpu(
        dict(
            st=st_base,
            su=su_base,
            sa=sa_base,
            templates=peel_tmpls,
            tmpl_chs=tmpl_chs,
            d_templates=d_peel,
            d_norm2=dn2_peel,
            spike_states=peel_states,
        ),
        device,
    )

    # 3. Role 4A: Refractory-aware non-greedy reassignment & conservative high-contam FP pruning
    if enable_role_4a:
        # Detect own-unit refractory violations up front so optional contam gating still evaluates all ref-violating spikes!
        is_ref_viol = np.zeros(N, dtype=bool)
        for u_val, s_i, c_i in zip(uniq_b, st_bi, cnt_bi):
            if c_i < 2:
                continue
            sl = ord_b[int(s_i) : int(s_i + c_i)]
            sl = sl[np.argsort(st_base[sl], kind="mergesort")]
            dt_u = np.diff(st_base[sl])
            bad = (dt_u > 5) & (dt_u <= ref_s)
            if np.any(bad):
                is_ref_viol[sl[:-1]] |= bad
                is_ref_viol[sl[1:]] |= bad

        u_med_tn = np.median(t_norm_bu, axis=0)
        eval_u_mask = (u_slots[:, 1] >= 0) & (u_med_tn <= 16.0)
        sp_eval_mask = eval_u_mask[su_base]
        if float(role_4a_contam_gate) > 0.0:
            sp_eval_mask &= (c0_arr[su_base] >= float(role_4a_contam_gate)) | is_ref_viol
        if np.any(sp_eval_mask):
            T0_cpu = np.zeros((B, U, 21, c_loc_eff), dtype=np.float32)
            for b in range(B):
                for u in range(U):
                    lu = ch_to_loc[u, u_loc_chs[b, u]]
                    for j in range(c_loc_eff):
                        if lu[j] >= 0:
                            T0_cpu[b, u, :, j] = bank[b, u, 10:31, lu[j]]
            probs_ex = np.zeros((N, k_slots + 1), dtype=np.float32)
            probs_ex[:, 0] = 1.0
            dt_ex = np.zeros((N, k_slots), dtype=np.float32)
            amp_ex = np.ones((N, k_slots), dtype=np.float32)
            r4a_chunks = []
            for s in range(0, n_samp, chunk_samples):
                e = min(n_samp, s + chunk_samples)
                lo_k = int(np.searchsorted(st_base, s, side="left"))
                hi_k = int(np.searchsorted(st_base, e, side="left"))
                if hi_k > lo_k and np.any(sp_eval_mask[lo_k:hi_k]):
                    r4a_chunks.append((max(0, s - 40), min(n_samp, e + 40), lo_k, hi_k))

            T0_g = torch.from_numpy(T0_cpu).to(device)

            with (
                torch.inference_mode(),
                zca_blocks(zca, (c[:2] for c in r4a_chunks), "refine_4a", device=device) as blocks,
            ):
                for (s0, e0, lo_k, hi_k), res_g in zip(track(log_fn, r4a_chunks, "4A reassign", 0.15, 0.46), blocks):
                    L_4a = len(res_g)
                    tk = st_base[lo_k:hi_k] - s0
                    uk, ak, bk = su_base[lo_k:hi_k], sa_base[lo_k:hi_k], sp_base[lo_k:hi_k]
                    ok = sp_eval_mask[lo_k:hi_k] & (tk >= 10) & (tk < L_4a - 10)
                    idx_ok = np.flatnonzero(ok)
                    if len(idx_ok) == 0:
                        del res_g
                        continue
                    tv, uv, av, bv = tk[idx_ok], uk[idx_ok], ak[idx_ok], bk[idx_ok]
                    gk = lo_k + idx_ok
                    _apply_clean_peel_gpu(res_g, s0, e0, cp_gpu_6f)
                    for sb in range(0, len(idx_ok), 6144):
                        eb = min(len(idx_ok), sb + 6144)
                        tv_g = torch.from_numpy(tv[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                        bv_g = torch.from_numpy(bv[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                        uv_g = torch.from_numpy(uv[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                        av_g = torch.from_numpy(av[sb:eb]).to(device, non_blocking=True)
                        ch_4a = u_loc_chs_g[bv_g, uv_g]
                        xg = (
                            res_g[tv_g[:, None, None] + offs21_g[None, :, None], ch_4a[:, None, :]]
                            + av_g[:, None, None] * T0_g[bv_g, uv_g]
                        )
                        T27_i, m_i, _ = _gather_slots_27_gpu(bv_g, uv_g)
                        seq_i, stat_i, xr_i, g_i, dti, ampi = _build_competitive_slot_features_gpu(
                            xg, T27_i, m_i, c_pad=c_loc
                        )
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            pri = F.softmax(net_a(seq_i, stat_i, xr_i, g_i, m_i).float(), dim=1)
                        probs_ex[gk[sb:eb]] = pri.cpu().numpy()
                        dt_ex[gk[sb:eb]] = dti.cpu().numpy()
                        amp_ex[gk[sb:eb]] = ampi.cpu().numpy()
                    del res_g
            del T0_g

            cu_mat = u_slots[su_base]
            p_nb = probs_ex[:, 1:k_slots]
            best_nb = np.argmax(p_nb, axis=1)
            p_nb_max = p_nb[np.arange(N), best_nb]
            slot_win = 1 + best_nb
            u_win = cu_mat[np.arange(N), slot_win]
            do_re = (
                sp_eval_mask
                & (u_win >= 0)
                & (
                    ((p_nb_max >= float(re_thresh)) & (p_nb_max > probs_ex[:, 0] + float(re_margin)))
                    | (is_ref_viol & (p_nb_max >= float(ref_re_thresh)) & (p_nb_max > probs_ex[:, 0] + 0.10))
                )
            )
            sc_cur = (1.0 - probs_ex[:, k_slots]).astype(np.float32)
            for idx_k in np.flatnonzero(do_re):
                v = int(u_win[idx_k])
                sw = int(slot_win[idx_k])
                t_new = int(np.clip(st_base[idx_k] + int(round(dt_ex[idx_k, sw])), 40, n_samp - 41))
                tr_v = base_trains[v]
                if len(tr_v) > 0:
                    pv = int(np.searchsorted(tr_v, t_new))
                    dv = min(
                        abs(int(tr_v[pv]) - t_new) if pv < len(tr_v) else 999999,
                        abs(t_new - int(tr_v[pv - 1])) if pv > 0 else 999999,
                    )
                    if dv <= ref_s:
                        continue
                st_cur[idx_k] = t_new
                su_cur[idx_k] = v
                sa_cur[idx_k] = float(amp_ex[idx_k, sw])
                sc_cur[idx_k] = float(p_nb_max[idx_k])
                n_re_ok += 1

            keep_4a = np.ones(N, dtype=bool)
            if float(prune_rej_thresh) < 1.0:
                bad_u = c0_arr[su_cur] >= float(prune_contam_u)
                keep_4a = ~(sp_eval_mask & bad_u & (probs_ex[:, k_slots] >= float(prune_rej_thresh)))
                n_pruned = int((~keep_4a).sum())
            st_cur, su_cur, sa_cur, sc_cur = st_cur[keep_4a], su_cur[keep_4a], sa_cur[keep_4a], sc_cur[keep_4a]
            if n_re_ok > 0:
                kd = _dedup_unit_spikes_numba(st_cur, su_cur, sc_cur, rad_t=12)
                st_cur, su_cur, sa_cur = st_cur[kd], su_cur[kd], sa_cur[kd]
            ord_c = np.argsort(st_cur, kind="mergesort")
            st_cur, su_cur, sa_cur = st_cur[ord_c], su_cur[ord_c], sa_cur[ord_c]

    # 4. Role 4B: Full-Rank Residual Proposal + Competitive Cross-Attention p_own + Physics Brakes
    n_added = 0
    n_boosted = 0
    W_u = 0
    wide_ids: list[int] = []
    n_wide_scanned = n_wide_added = 0
    if enable_role_4b and len(st_cur) > 0:
        sp_cur = (
            assign_spike_drift_states(st_cur, drift_t_edges, drift_bin_states, fs)
            if use_drift
            else np.zeros(len(st_cur), dtype=np.int32)
        )
        peel_st_cur = sp_cur if use_drift else None

        # Refresh base trains & refractory stats after Role 4A
        ord_2 = np.argsort(su_cur, kind="mergesort")
        u2_s = su_cur[ord_2]
        uq2, s2i, c2i = np.unique(u2_s, return_index=True, return_counts=True)
        tr_cur = [np.empty(0, dtype=np.int64) for _ in range(U)]
        bs_cur = [np.empty(0, dtype=np.int32) for _ in range(U)]
        c0_2 = np.ones(U, dtype=np.float32)
        nr0_2 = np.zeros(U, dtype=np.int32)
        rf0_2 = np.ones(U, dtype=np.float32)
        for u_val, s_i, c_i in zip(uq2, s2i, c2i):
            u_i = int(u_val)
            sl = ord_2[int(s_i) : int(s_i + c_i)]
            sl = sl[np.argsort(st_cur[sl], kind="mergesort")]
            tu = st_cur[sl]
            tr_cur[u_i] = tu
            bs_cur[u_i] = sp_cur[sl]
            if len(tu) >= 2:
                nr_u, c_u, _ = refractory_stats(tu, fs, dur_s)
                nr0_2[u_i] = int(nr_u)
                c0_2[u_i] = float(c_u)
                rf0_2[u_i] = float(nr_u) / float(len(tu))

        norms_u = np.linalg.norm(templates.reshape(U, -1), axis=1).astype(np.float32)
        norm_cap_4b = min(11.5, float(snr_max) * 1.30) if ks4_arch else (float(snr_max) * 1.95)
        pre_cand = [
            u
            for u in range(U)
            if len(tr_cur[u]) >= 20
            and float(c0_2[u]) <= float(max_base_contam)
            and float(rf0_2[u]) <= float(max_base_ref_frac)
            and 3.0 <= float(norms_u[u]) <= norm_cap_4b
        ]
        # A1. A spatially broad template can have a large L2 norm despite a
        # low peak. Append only clean, sufficiently active units, in ID order.
        if enable_role_4b_wide and ks4_arch and B > 1:
            peaks = np.max(np.abs(templates), axis=(1, 2))
            wide_ids = [
                u
                for u in range(U)
                if 11.5 < norms_u[u] <= 15.0
                and peaks[u] <= 3.0
                and len(tr_cur[u]) >= max(20, 3.0 * dur_s)
                and c0_2[u] <= 0.15
                and rf0_2[u] < 0.01
                and float(c0_2[u]) <= max_base_contam
                and float(rf0_2[u]) <= max_base_ref_frac
            ]
            pre_cand.extend(wide_ids)

        # Collect supplemental targets after 4A. These must not influence the
        # original 4B screening, temporal basis or high-confidence competition.
        recover = log_rate is not None and use_drift and ks4_arch and fs == 30_000
        if recover:
            rates = np.array([len(train) / dur_s for train in tr_cur])
            targets = log_rate.targets(rates, c0_2, norms_u)

        # Drift-invariant zb gate on raw zca (single batched sequential pass eliminates 100k random SSD faults!)
        c_off25 = np.arange(-10, 15, dtype=np.int64)
        n_ctrl = min(640, max(256, n_samp // 1200))
        ctrl_t = np.sort(rng.integers(24, max(25, n_samp - 32), size=n_ctrl, dtype=np.int64))
        ctrl_all_v = extract_windows_sequential(zca, ctrl_t, np.arange(n_ch, dtype=np.int64), c_off25)

        k_sub_z = min(12, C_s)
        zb_jobs: list[tuple[int, int, int, np.ndarray]] = []  # (u, off0, off1, chs_s)
        zb_t_parts: list[np.ndarray] = []
        zb_c_parts: list[np.ndarray] = []
        zb_off = 0
        for u in pre_cand:
            tu = tr_cur[u]
            if use_drift:
                cnt_bs = np.bincount(bs_cur[u], minlength=B)
                b_dom = int(np.argmax(cnt_bs))
                tr_e = tu[bs_cur[u] == b_dom] if int(cnt_bs[b_dom]) >= 24 else tu
            else:
                tr_e = tu
            tr_e = tr_e[(tr_e >= 24) & (tr_e < n_samp - 32)]
            if len(tr_e) < 18:
                continue
            if len(tr_e) > 200:
                tr_e = tr_e[np.linspace(0, len(tr_e) - 1, 200, dtype=int)]
            chs_s = tmpl_chs[u, :k_sub_z]
            n_u_z = len(tr_e)
            zb_jobs.append((u, zb_off, zb_off + n_u_z, chs_s))
            zb_t_parts.append(tr_e)
            zb_c_parts.append(np.broadcast_to(chs_s[None, :], (n_u_z, k_sub_z)))
            zb_off += n_u_z

        if zb_jobs:
            all_sn_zb = extract_windows_sequential(
                zca,
                np.concatenate(zb_t_parts),
                np.concatenate(zb_c_parts, axis=0),
                c_off25,
                out_dtype=np.float32,
            )

            def _check_4b_zb_item(item_z: tuple[int, int, int, np.ndarray]) -> tuple[int, bool]:
                u_, o0_, o1_, chs_s = item_z
                sn = all_sn_zb[o0_:o1_].copy()
                sn -= sn.mean(axis=1, keepdims=True)
                he, ho = np.median(sn[0::2], axis=0), np.median(sn[1::2], axis=0)
                h = 0.5 * (he + ho)
                k6 = min(6, k_sub_z)
                top_z = np.argsort(-(h * h).sum(axis=0))[:k6]
                he6, ho6, h6 = he[:, top_z], ho[:, top_z], h[:, top_z]
                nh = float(np.linalg.norm(h6))
                if nh < 1e-6:
                    return u_, False
                ue, se, vte = np.linalg.svd(he6, full_matrices=False)
                he_d = (ue[:, : min(2, len(se))] * se[: min(2, len(se))]) @ vte[: min(2, len(se))]
                uo, so, vto = np.linalg.svd(ho6, full_matrices=False)
                ho_d = (uo[:, : min(2, len(so))] * so[: min(2, len(so))]) @ vto[: min(2, len(so))]
                ne_d, no_d = float(np.linalg.norm(he_d)), float(np.linalg.norm(ho_d))
                if ne_d < 1e-6 or no_d < 1e-6:
                    return u_, False
                d_odd = np.einsum("ntc,tc->n", sn[1::2][:, :, top_z], he_d / ne_d)
                d_eve = np.einsum("ntc,tc->n", sn[0::2][:, :, top_z], ho_d / no_d)
                z_raw = float(np.median(np.concatenate([d_odd, d_eve])))
                cs = ctrl_all_v[:, :, chs_s[top_z]].copy()
                cs -= cs.mean(axis=1, keepdims=True)
                d_ctrl = np.einsum("ntc,tc->n", cs, h6 / nh)
                c_med = float(np.median(d_ctrl))
                c_mad = max(0.25, float(1.4826 * np.median(np.abs(d_ctrl - c_med))))
                return u_, float((z_raw - c_med) / c_mad) >= float(min_unit_zb)

            n_w_v = max(1, min(16, max(1, (os.cpu_count() or 4) - 2)))
            if n_w_v > 1 and len(zb_jobs) >= 16:
                with ThreadPoolExecutor(max_workers=min(n_w_v, len(zb_jobs))) as zv_pool:
                    zb_res = list(zv_pool.map(_check_4b_zb_item, zb_jobs))
            else:
                zb_res = [_check_4b_zb_item(it_) for it_ in zb_jobs]
            zb_ok_units = [u_ for u_, ok_ in zb_res if ok_]
            del all_sn_zb
        else:
            zb_ok_units = []

        if zb_ok_units:
            cand_ids_0 = np.asarray(zb_ok_units, dtype=np.int32)
            base_count = len(cand_ids_0)
            if recover:
                extra = np.setdiff1d(np.flatnonzero(targets), cand_ids_0)
                cand_ids_0 = np.concatenate((cand_ids_0, extra.astype(np.int32)))
            T_sub0 = bank[:, cand_ids_0]
            # The SVD uses only original 4B units, excluding wide templates
            # when any conventional template passed the original gate.
            fit_templates = T_sub0[:, :base_count]
            if wide_ids:
                original = ~np.isin(cand_ids_0[:base_count], wide_ids)
                if np.any(original):
                    fit_templates = fit_templates[:, original]
            mat_svd = fit_templates.transpose(0, 1, 3, 2).reshape(-1, W_t).astype(np.float64)
            del fit_templates
            mat_svd = mat_svd[np.sum(mat_svd * mat_svd, axis=1) > 1e-6]
            if len(mat_svd) > 0:
                k_pc = min(12, W_t, len(mat_svd))
                _, _, Vt12 = np.linalg.svd(mat_svd, full_matrices=False)
                U_t12 = Vt12[:k_pc].T.astype(np.float32)
                U_t12_g = torch.from_numpy(np.ascontiguousarray(U_t12.T[:, None, :])).to(device)

                def _build_proj(T_b: np.ndarray, tchs_sub: np.ndarray) -> np.ndarray:
                    Uw_l = len(T_b)
                    coef = np.einsum("utc,tk->uck", T_b, U_t12, optimize=True).astype(np.float32)
                    A = np.zeros((Uw_l, n_ch, k_pc), dtype=np.float32)
                    A[np.arange(Uw_l, dtype=np.int32)[:, None], tchs_sub] = coef
                    return A.reshape(Uw_l, n_ch * k_pc)

                cal_len = min(65536, n_samp)
                cal_starts = np.linspace(
                    0, max(0, n_samp - cal_len), min(3, max(1, n_samp // max(cal_len, 1))), dtype=np.int64
                )
                U0 = len(cand_ids_0)
                norm2_0 = np.sum(T_sub0.astype(np.float64) ** 2, axis=(2, 3)).astype(np.float32)
                sd_0 = np.ones((B, U0), dtype=np.float32)
                with torch.inference_mode():
                    xp_cal = torch.cat(
                        [
                            F.conv1d(
                                torch.from_numpy(
                                    compute_peeled_residual_chunk(
                                        zca,
                                        int(cs),
                                        min(n_samp, int(cs) + cal_len),
                                        st_cur,
                                        su_cur,
                                        sa_cur,
                                        peel_tmpls,
                                        tmpl_chs,
                                        d_peel,
                                        dn2_peel,
                                        spike_states=peel_st_cur,
                                    ).T.copy()
                                )
                                .to(device)
                                .unsqueeze(1),
                                U_t12_g,
                                padding=20,
                            )[:, :, ::11].reshape(n_ch * k_pc, -1)
                            for cs in cal_starts
                        ],
                        dim=1,
                    )
                    tchs_0 = tmpl_chs[cand_ids_0]
                    for b in range(B):
                        Ag = torch.from_numpy(_build_proj(T_sub0[b], tchs_0)).to(device)
                        sd_0[b] = ((Ag @ xp_cal).abs().median(dim=1).values * 1.4826).clamp_min(1e-3).cpu().numpy()
                        del Ag
                    del xp_cal

                snr_0 = np.where(norm2_0 > 1.0, norm2_0 / np.maximum(sd_0, 1e-3), 0.0).astype(np.float32)
                snr_med_0 = np.array(
                    [
                        float(np.median(snr_0[:, i][snr_0[:, i] > 0.5])) if np.any(snr_0[:, i] > 0.5) else 0.0
                        for i in range(U0)
                    ],
                    dtype=np.float32,
                )
                snr_max_4b = min(float(snr_max), 8.5) if ks4_arch else float(snr_max)
                m_weak = (snr_med_0 >= float(snr_min)) & (snr_med_0 <= snr_max_4b)
                if recover:
                    # Supplemental targets can also be A1 units. Keep both
                    # decisions independent when a template belongs to both.
                    m_weak[base_count:] = False
                    scan = m_weak | targets[cand_ids_0]
                    log_rate.extra_scan = int(np.count_nonzero(scan & ~m_weak))
                    original_g = torch.as_tensor(m_weak[scan], device=device)
                    targets_g = torch.as_tensor(targets, device=device)
                    m_weak = scan
                if np.any(m_weak):
                    weak_ids = cand_ids_0[m_weak]
                    W_u = len(weak_ids)
                    if wide_ids:
                        n_wide_scanned = int(np.count_nonzero(np.isin(weak_ids, wide_ids)))
                    T_w = bank[:, weak_ids].astype(np.float32)
                    tchs_w = tmpl_chs[weak_ids]
                    norm2_w, sd_w, snr_w = norm2_0[:, m_weak], sd_0[:, m_weak], snr_0[:, m_weak]
                    th_w = np.where(
                        norm2_w >= 4.0,
                        np.minimum(float(th_match_z) - 0.05, np.maximum(float(th_floor) - 0.10, 0.54 * snr_w)),
                        1e6,
                    ).astype(np.float32)

                    A_w_gpu = [torch.from_numpy(_build_proj(T_w[b], tchs_w)).to(device) for b in range(B)]
                    T_w_gpu = torch.from_numpy(np.ascontiguousarray(T_w)).to(device)
                    tchs_w_gpu = torch.from_numpy(tchs_w.astype(np.int64)).to(device)
                    inv_sd_g = torch.from_numpy((1.0 / np.maximum(sd_w, 1e-3)).astype(np.float32)).to(device)
                    inv_n2_g = torch.from_numpy((1.0 / np.maximum(norm2_w, 1e-3)).astype(np.float32)).to(device)
                    th_w_g = torch.from_numpy(th_w).to(device)
                    offs41_g = torch.arange(-20, 21, device=device, dtype=torch.long)
                    weak_ids_g = torch.from_numpy(weak_ids.astype(np.int64)).to(device)
                    segs_all = drift_segs if (use_drift and drift_segs is not None) else [(0, n_samp, 0)]

                    ct_l, cw_l, ca_l, cz_l, cp_l = [], [], [], [], []
                    r4b_chunks = []
                    for s in range(0, n_samp, chunk_samples):
                        e = min(n_samp, s + chunk_samples)
                        r4b_chunks.append((s, e, max(0, s - 40), min(n_samp, e + 40)))

                    # Reuse cp_gpu_6f with refreshed post-4A spike trains (zero extra template VRAM!)
                    if cp_gpu_6f is not None:
                        cp_gpu_6f["st"] = np.asarray(st_cur, dtype=np.int64)
                        cp_gpu_6f["su"] = np.asarray(su_cur, dtype=np.int32)
                        cp_gpu_6f["sa"] = np.asarray(sa_cur, dtype=np.float32)
                        cp_gpu_6f["sp_st"] = (
                            np.asarray(peel_st_cur, dtype=np.int32) if peel_st_cur is not None else None
                        )

                    with (
                        torch.inference_mode(),
                        zca_blocks(zca, (c[2:] for c in r4b_chunks), "refine_4b", device=device) as blocks,
                    ):
                        for (s, e, s0, e0), res_g in zip(track(log_fn, r4b_chunks, "4B recover", 0.50, 0.99), blocks):
                            L_res = len(res_g)
                            _apply_clean_peel_gpu(res_g, s0, e0, cp_gpu_6f)
                            xp_g = F.conv1d(res_g.T.contiguous().unsqueeze(1), U_t12_g, padding=20)
                            for seg_s, seg_e, b_id in segs_all:
                                ov_s, ov_e = max(s, int(seg_s)), min(e, int(seg_e))
                                if ov_e <= ov_s:
                                    continue
                                rel_s, rel_e = ov_s - s0, ov_e - s0
                                # Limit scratch VRAM by tiling units, never time.
                                # Preserve row order across tiles before refinement.
                                tile_size = 64 if recover else W_u
                                pieces = []
                                for start in range(0, W_u, tile_size):
                                    tile = slice(start, start + tile_size)
                                    dot12 = A_w_gpu[b_id][tile] @ xp_g[:, :, rel_s:rel_e].reshape(
                                        n_ch * k_pc, rel_e - rel_s
                                    )
                                    z12 = dot12 * inv_sd_g[b_id][tile].unsqueeze(1)
                                    a12 = dot12 * inv_n2_g[b_id][tile].unsqueeze(1)
                                    lm = F.max_pool1d(z12.unsqueeze(0), 21, 1, 10).squeeze(0)
                                    mask = (
                                        (z12 >= (th_w_g[b_id][tile].unsqueeze(1) - 0.15))
                                        & (z12 == lm)
                                        & (a12 >= float(amp_min_weak) - 0.06)
                                        & (a12 <= float(amp_max_weak) + 0.06)
                                    )
                                    if ov_s < 40:
                                        mask[:, : min(ov_e - ov_s, 40 - ov_s)] = False
                                    if ov_e > n_samp - 40:
                                        mask[:, max(0, (n_samp - 40) - ov_s) :] = False
                                    idx = torch.nonzero(mask, as_tuple=False)
                                    idx[:, 0] += start
                                    pieces.append(idx)
                                    del lm, mask, dot12, a12, z12
                                idx = torch.cat(pieces) if len(pieces) > 1 else pieces[0]
                                del pieces
                                if len(idx) == 0:
                                    continue
                                w_idx, t_rel = idx[:, 0], idx[:, 1] + rel_s
                                ok_b = (t_rel >= 22) & (t_rel < L_res - 22)
                                w_idx, t_rel = w_idx[ok_b], t_rel[ok_b]
                                for p0 in range(0, len(w_idx), 4096):
                                    p1 = min(len(w_idx), p0 + 4096)
                                    wb, tb = w_idx[p0:p1], t_rel[p0:p1]
                                    chb, Tb = tchs_w_gpu[wb], T_w_gpu[b_id, wb]
                                    best_d = torch.full((p1 - p0,), -1e9, device=device)
                                    best_dt = torch.zeros((p1 - p0,), device=device, dtype=torch.long)
                                    for dts in (-1, 0, 1):
                                        tw = (tb + dts).unsqueeze(1) + offs41_g.unsqueeze(0)
                                        dc = (res_g[tw.unsqueeze(2), chb.unsqueeze(1)] * Tb).sum(dim=(1, 2))
                                        bt = dc > best_d
                                        best_d = torch.where(bt, dc, best_d)
                                        best_dt = torch.where(bt, torch.full_like(best_dt, dts), best_dt)
                                    afr = best_d * inv_n2_g[b_id, wb]
                                    zfr = best_d * inv_sd_g[b_id, wb]
                                    okf = (
                                        (zfr >= th_w_g[b_id, wb])
                                        & (afr >= float(amp_min_weak))
                                        & (afr <= float(amp_max_weak))
                                    )
                                    if not torch.any(okf):
                                        continue
                                    t_c = tb[okf] + best_dt[okf]
                                    u_c = weak_ids_g[wb[okf]]
                                    b_c = torch.full_like(u_c, b_id)
                                    chs_c = u_loc_chs_g[b_c, u_c]
                                    x_c = res_g[
                                        (t_c.unsqueeze(1) + offs21_g.unsqueeze(0)).unsqueeze(2), chs_c.unsqueeze(1)
                                    ]
                                    T27_c, m_c, _ = _gather_slots_27_gpu(b_c, u_c)
                                    seq_c, stat_c, xr_c, g_c, _, _ = _build_competitive_slot_features_gpu(
                                        x_c, T27_c, m_c, c_pad=c_loc
                                    )
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                        pr_c = F.softmax(net_a(seq_c, stat_c, xr_c, g_c, m_c).float(), dim=1)
                                    p_own_c = pr_c[:, 0]
                                    hi_p = p_own_c >= (min(taus_4b) - 0.02)
                                    if recover:
                                        accept = (p_own_c >= 0.45) & targets_g[u_c]
                                        if torch.any(accept):
                                            log_rate.parts.append(
                                                tuple(
                                                    x[accept].detach().cpu().numpy()
                                                    for x in (t_c + s0, u_c, afr[okf], p_own_c)
                                                )
                                            )
                                        hi_p &= original_g[wb[okf]]
                                    if torch.any(hi_p):
                                        ct_l.append(t_c[hi_p].cpu().numpy().astype(np.int64) + s0)
                                        cw_l.append(wb[okf][hi_p].cpu().numpy().astype(np.int32))
                                        ca_l.append(afr[okf][hi_p].cpu().numpy().astype(np.float32))
                                        cz_l.append(zfr[okf][hi_p].cpu().numpy().astype(np.float32))
                                        cp_l.append(p_own_c[hi_p].cpu().numpy().astype(np.float32))
                            del res_g, xp_g

                    del A_w_gpu, T_w_gpu, tchs_w_gpu, inv_sd_g, inv_n2_g, th_w_g, U_t12_g
                    if ct_l:
                        ct = np.concatenate(ct_l)
                        cw = np.concatenate(cw_l)
                        ca = np.concatenate(ca_l)
                        cz = np.concatenate(cz_l)
                        cp_own = np.concatenate(cp_l)
                        cu = weak_ids[cw]
                        keep_g = np.ones(len(ct), dtype=bool)
                        for w_i in range(W_u):
                            sl = np.flatnonzero(cw == w_i)
                            tu = tr_cur[int(weak_ids[w_i])]
                            if len(sl) and len(tu):
                                pos = np.searchsorted(tu, ct[sl])
                                dr = np.where(pos < len(tu), np.abs(tu[np.minimum(pos, len(tu) - 1)] - ct[sl]), 999999)
                                dl = np.where(pos > 0, np.abs(ct[sl] - tu[np.maximum(pos - 1, 0)]), 999999)
                                keep_g[sl] = np.minimum(dl, dr) > 18
                        ct, cw, cu, ca, cz, cp_own = (
                            ct[keep_g],
                            cw[keep_g],
                            cu[keep_g],
                            ca[keep_g],
                            cz[keep_g],
                            cp_own[keep_g],
                        )
                        if len(ct) > 0:
                            nl_35 = [
                                np.flatnonzero(dmat_ch[c] <= max(35.0, 1.75 * float(pitch))).astype(np.int32)
                                for c in range(n_ch)
                            ]
                            nptr_35 = np.zeros(n_ch + 1, dtype=np.int64)
                            for c, nl in enumerate(nl_35):
                                nptr_35[c + 1] = nptr_35[c] + len(nl)
                            nids_35 = np.concatenate(nl_35).astype(np.int32)
                            ord_t = np.argsort(ct, kind="mergesort")
                            ct, cw, cu, ca, cz, cp_own = (
                                ct[ord_t],
                                cw[ord_t],
                                cu[ord_t],
                                ca[ord_t],
                                cz[ord_t],
                                cp_own[ord_t],
                            )
                            kn = _spacetime_nms_numba(ct, unit_chs[cu].astype(np.int32), cp_own, nptr_35, nids_35, 10)
                            ct, cw, cu, ca, cz, cp_own = ct[kn], cw[kn], cu[kn], ca[kn], cz[kn], cp_own[kn]

                            acc_g = []
                            for w_i in range(W_u):
                                u_g = int(weak_ids[w_i])
                                g_idx = np.flatnonzero(cw == w_i)
                                if len(g_idx) == 0:
                                    continue
                                t0_u = tr_cur[u_g]
                                c0, nr0 = float(c0_2[u_g]), int(nr0_2[u_g])
                                c_lim = max(0.16, c0 + 0.025)
                                ct_u, ca_u, cz_u, cp_u = ct[g_idx], ca[g_idx], cz[g_idx], cp_own[g_idx]
                                acc_loc, acc_times, prev_tau = [], np.empty(0, dtype=np.int64), 2.0
                                for tau in taus_4b:
                                    sh_loc = np.flatnonzero(
                                        (cp_u >= tau)
                                        & (cp_u < prev_tau)
                                        & (cz_u >= float(th_floor))
                                        & (ca_u >= float(amp_min_weak))
                                    )
                                    if len(sh_loc) == 0:
                                        prev_tau = tau
                                        continue
                                    sh_loc = sh_loc[np.argsort(-cp_u[sh_loc])]
                                    if len(acc_times) > 0:
                                        pa = np.searchsorted(acc_times, ct_u[sh_loc])
                                        da = np.minimum(
                                            np.where(
                                                pa < len(acc_times),
                                                np.abs(acc_times[np.minimum(pa, len(acc_times) - 1)] - ct_u[sh_loc]),
                                                999999,
                                            ),
                                            np.where(
                                                pa > 0, np.abs(ct_u[sh_loc] - acc_times[np.maximum(pa - 1, 0)]), 999999
                                            ),
                                        )
                                        sh_loc = sh_loc[da > 15]
                                    kept_sh, sh_ts = [], []
                                    for li in sh_loc:
                                        ti = int(ct_u[li])
                                        if all(abs(ti - tk) > 15 for tk in sh_ts):
                                            sh_ts.append(ti)
                                            kept_sh.append(int(li))
                                    if not kept_sh:
                                        prev_tau = tau
                                        continue
                                    sh_arr = np.asarray(kept_sh, dtype=np.int32)
                                    tr_loc = np.asarray(acc_loc + kept_sh, dtype=np.int32)
                                    if len(tr_loc) > max(5 * len(t0_u), 400):
                                        break
                                    t_tr = np.sort(np.concatenate([t0_u, ct_u[tr_loc]]))
                                    nr_j, c_j, _ = refractory_stats(t_tr, fs, dur_s)
                                    if (
                                        c_j > c_lim
                                        or float(max(0, int(nr_j) - nr0)) / max(float(len(tr_loc)), 1.0) > 0.018
                                    ):
                                        break
                                    ts_tr = ct_u[tr_loc]
                                    obs_cr = int(
                                        np.sum(
                                            np.searchsorted(t0_u, ts_tr + ref_s, side="right")
                                            - np.searchsorted(t0_u, ts_tr - ref_s, side="left")
                                        )
                                        - np.sum(
                                            np.searchsorted(t0_u, ts_tr + 5, side="right")
                                            - np.searchsorted(t0_u, ts_tr - 5, side="left")
                                        )
                                    )
                                    e_cr = (
                                        2.0
                                        * float(len(tr_loc))
                                        * float(len(t0_u))
                                        * float(max(1, ref_s - 5))
                                        / max(float(n_samp), 1.0)
                                    )
                                    if e_cr >= 1.5:
                                        if float(obs_cr) / e_cr > 0.25:
                                            break
                                        if len(sh_arr) >= 15:
                                            ts_s = ct_u[sh_arr]
                                            obs_s = int(
                                                np.sum(
                                                    np.searchsorted(t0_u, ts_s + ref_s, side="right")
                                                    - np.searchsorted(t0_u, ts_s - ref_s, side="left")
                                                )
                                                - np.sum(
                                                    np.searchsorted(t0_u, ts_s + 5, side="right")
                                                    - np.searchsorted(t0_u, ts_s - 5, side="left")
                                                )
                                            )
                                            e_s = (
                                                2.0
                                                * float(len(sh_arr))
                                                * float(len(t0_u))
                                                * float(max(1, ref_s - 5))
                                                / max(float(n_samp), 1.0)
                                            )
                                            if e_s >= 1.2 and float(obs_s) / e_s > 0.32:
                                                break
                                    else:
                                        if tau < float(tau_lowfr):
                                            break
                                    acc_loc = list(tr_loc)
                                    acc_times = np.sort(ct_u[tr_loc])
                                    prev_tau = tau
                                if acc_loc:
                                    acc_g.append(g_idx[np.asarray(acc_loc, dtype=np.int32)])
                                    n_boosted += 1
                            if acc_g:
                                sg = np.concatenate(acc_g)
                                n_added = len(sg)
                                if n_wide_scanned:
                                    n_wide_added = int(np.count_nonzero(np.isin(cu[sg], wide_ids)))
                                st_cur = np.concatenate([st_cur, ct[sg]])
                                su_cur = np.concatenate([su_cur, cu[sg]])
                                sa_cur = np.concatenate([sa_cur, ca[sg]])
                                ord_f = np.argsort(st_cur, kind="mergesort")
                                st_cur, su_cur, sa_cur = st_cur[ord_f], su_cur[ord_f], sa_cur[ord_f]

    T_bank_g = None
    del net_a, cp_gpu_6f
    if device.type == "cuda":
        torch.cuda.empty_cache()
    dt_wall = time.perf_counter() - t0_wall
    if log_fn:
        log_fn(
            f"  [Stage 6f] Post-6d SpikeAttnRefiner 2.0 (val={val_acc:.3f}, tr={dt_tr:.1f}s) done in {dt_wall:.2f}s | "
            f"4A(re={n_re_ok:,}, pruned={n_pruned:,}) + 4B(weak_U={W_u}, boosted={n_boosted}, +{n_added:,} sp)"
        )
    return (
        st_cur,
        su_cur,
        sa_cur,
        dict(
            seconds=dt_wall,
            val_acc=round(val_acc, 4),
            n_reassigned=n_re_ok,
            n_pruned=n_pruned,
            n_weak_units=W_u,
            wide_candidates=len(wide_ids),
            wide_scanned=n_wide_scanned,
            wide_added=n_wide_added,
            n_boosted_units=n_boosted,
            n_added=n_added,
        ),
    )
