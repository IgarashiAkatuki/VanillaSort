"""Train a recording-specific spike verifier and score candidates."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist

from .progress import track
from .runtime import seed_torch
from .subtraction import (
    _apply_clean_peel_gpu,
    _prepare_clean_peel_gpu,
    compute_peeled_residual_chunk,
    prepare_deriv_templates,
)
from .windows import core_columns, selected_windows, verifier_blocks


class SpikeVerifierNet(nn.Module):
    """~32K-param prototype-conditioned 1D-CNN + physics-summary head."""

    def __init__(self, k_core: int = 6, hid: int = 48):
        super().__init__()
        in_c = 4 * k_core
        self.stem = nn.Sequential(
            nn.Conv1d(in_c, hid, kernel_size=5, padding=2),
            nn.GroupNorm(8, hid),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(hid, hid, kernel_size=3, padding=1),
            nn.GroupNorm(8, hid),
            nn.GELU(),
            nn.Conv1d(hid, hid, kernel_size=3, padding=1),
            nn.GroupNorm(8, hid),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(hid, hid, kernel_size=3, padding=1),
            nn.GroupNorm(8, hid),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hid + 8, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor, stat: torch.Tensor) -> torch.Tensor:
        h = self.stem(seq)
        h = F.gelu(h + self.block1(h))
        h = self.block2(h)
        h_all = h.mean(dim=2)
        h_cen_m = h[:, :, 7:14].mean(dim=2)
        h_cen_x = h[:, :, 7:14].amax(dim=2)
        feat = torch.cat([h_all, h_cen_m, h_cen_x, stat], dim=1)
        return self.head(feat).squeeze(1)


def _build_features_gpu(
    x_iso: torch.Tensor,  # [N, 21, k_core]
    T_core: torch.Tensor,  # [N, 21, k_core]
    r_win: torch.Tensor,  # [N, 21, k_core]
    a: torch.Tensor,  # [N]
    t_norm: torch.Tensor,  # [N]
    bg_med: torch.Tensor,  # [N]
    bg_sd: torch.Tensor,  # [N]
    n_act: torch.Tensor,  # [N]
    k_pad: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dual-scale spatiotemporal tensor [N, 4*k_pad, 21] + 8 physics scalars [N, 8]."""
    N, L, kc = x_iso.shape
    if kc < k_pad:
        pad_z = torch.zeros((N, L, k_pad - kc), device=x_iso.device, dtype=x_iso.dtype)
        x_iso = torch.cat([x_iso, pad_z], dim=2)
        T_core = torch.cat([T_core, pad_z], dim=2)
        r_win = torch.cat([r_win, pad_z], dim=2)
    inv_tn = (1.0 / t_norm.clamp_min(1.0)).view(N, 1, 1)
    r_sc = torch.sqrt(1.0 + (0.04 * a.clamp(0.5, 1.5) * t_norm) ** 2)
    x_hat = (x_iso * inv_tn).clamp(-3.0, 3.0)
    T_hat = T_core * inv_tn
    r_hat = (r_win * inv_tn).clamp(-3.0, 3.0)
    r_raw = ((r_win * 0.2) / r_sc.view(N, 1, 1)).clamp(-3.0, 3.0)
    seq = torch.cat(
        [
            x_hat.transpose(1, 2),
            T_hat.transpose(1, 2),
            r_hat.transpose(1, 2),
            r_raw.transpose(1, 2),
        ],
        dim=1,
    )

    e_r = (r_win * r_win).sum(dim=(1, 2))
    e_x = (x_iso * x_iso).sum(dim=(1, 2)).clamp_min(1e-8)
    dot_x = (x_iso * T_core).sum(dim=(1, 2))
    dot_cen = (x_iso[:, 8:13, :] * T_core[:, 8:13, :]).sum(dim=(1, 2))
    cos_iso = dot_x / (torch.sqrt(e_x) * t_norm.clamp_min(1e-4))
    # Heteroscedastic physical residual variance: true spikes carry ~10% unavoidable biological/
    # sub-sample/intra-bin-drift residual (negligible for weak ||T||=7 units, prevents false drops
    # of giant ||T||=80-120 units sitting at steep inter-electrode drift gradients!).
    sig_tol = (0.10 * a.clamp(0.5, 1.5) * t_norm) ** 2
    res_denom = torch.sqrt(bg_sd * bg_sd + sig_tol * sig_tol).clamp_min(1.0)
    z_res = ((e_r - bg_med) / res_denom).clamp(-5.0, 20.0) * 0.2
    snr_iso = (dot_x / t_norm.clamp_min(1e-4)).clamp(-5.0, 40.0) * 0.1
    log_tn = torch.log1p(t_norm) * 0.3
    cen_frac = (dot_cen / dot_x.clamp_min(1e-4)).clamp(-1.0, 2.0)
    max_r = ((r_win.abs().amax(dim=(1, 2)) * 0.2) / r_sc).clamp(0.0, 4.0)
    stat = torch.stack(
        [
            a.clamp(0.0, 3.0),
            cos_iso.clamp(-1.0, 1.0),
            z_res,
            snr_iso,
            log_tn,
            n_act / float(k_pad),
            cen_frac,
            max_r,
        ],
        dim=1,
    )
    return seq, stat


def filter_post_omp_neural_verifier(
    zca: np.ndarray,
    coords: np.ndarray,
    st: np.ndarray,
    su: np.ndarray,
    sa: np.ndarray,
    templates_or_bank: np.ndarray,
    tmpl_chs: np.ndarray,
    sp_states: np.ndarray | None = None,
    *,
    prob_thresh: float = 0.65,
    n_train_pos: int = 16000,
    train_steps: int = 240,
    batch_size: int = 256,
    n_bg_chunks: int = 4,
    chunk_samples: int = 131072,
    seed: int = 42,
    ks4_arch: bool = False,
    device: torch.device = torch.device("cuda"),
    return_model: bool = False,
    low_snr_cal: bool = False,
    score_mask: np.ndarray | None = None,
    verifier_windows=None,
    pass_label: str = "Stage 6a",
    log_fn: Callable[[str], None] | None = None,
):
    """Train per-recording `SpikeVerifierNet` on self-supervised peeled-residual mixtures
    and filter candidate OMP spikes by calibrated posterior `P(true spike) >= prob_thresh`.
    Supports both 4D drift-indexed `T_bank [B, U, 41, C_s]` and 3D static `templates [U, 41, C_s]`.
    """
    t0 = time.perf_counter()
    if templates_or_bank.ndim == 3:
        T_bank = templates_or_bank[None, :, :, :]
        sp_st = np.zeros(len(st), dtype=np.int32)
    else:
        T_bank = templates_or_bank
        sp_st = np.zeros(len(st), dtype=np.int32) if sp_states is None else np.asarray(sp_states, dtype=np.int32)

    B, U, W, C_s = T_bank.shape
    N = len(st)
    if N == 0 or U == 0 or len(zca) < 256:
        empty_r = (st, su, sa, np.ones(U, dtype=np.float32), dict(seconds=0.0, n_in=N, n_kept=N, n_dropped=0))
        return (*empty_r, None) if return_model else empty_r

    seed_torch(seed, device)
    rng = np.random.default_rng(seed)
    n_samp, n_ch = zca.shape
    hw = 10
    w_sl = slice(20 - hw, 20 + hw + 1)
    k_core = min(6, C_s)
    min_act = min(2, k_core)

    # 1) Per-(b, u) active core channels & masked templates
    core_loc, core_en, core_chs = core_columns(T_bank, tmpl_chs, w_sl, k_core)
    active_mask_f = (core_en >= 0.05 * np.maximum(core_en[:, :, :1], 1e-6)).astype(np.float32)
    active_mask_f[:, :, :min_act] = 1.0
    n_act_bu = active_mask_f.sum(axis=2).astype(np.float32)

    T_core41 = np.empty((B, U, W, k_core), dtype=np.float32)
    for b in range(B):
        for u in range(U):
            T_core41[b, u] = T_bank[b, u, :, :][:, core_loc[b, u]] * active_mask_f[b, u][None, :]
    T_core = T_core41[:, :, w_sl, :].copy()
    t_norm = np.sqrt(np.maximum(np.sum(T_core.astype(np.float64) ** 2, axis=(2, 3)), 1e-8)).astype(np.float32)
    valid_bu = t_norm > 1.5
    valid_b_idx, valid_u_idx = np.nonzero(valid_bu)
    if len(valid_u_idx) == 0:
        empty_r = (st, su, sa, np.ones(U, dtype=np.float32), dict(seconds=0.0, n_in=N, n_kept=N, n_dropped=0))
        return (*empty_r, None) if return_model else empty_r

    u_pchs = core_chs[B // 2, :, 0]
    dmat_u = cdist(coords[u_pchs], coords[u_pchs])
    nbr_pairs: list[tuple[int, int]] = []
    for u in range(U):
        vs = np.flatnonzero((dmat_u[u] <= 85.0) & (np.arange(U) != u))
        if len(vs) > 0:
            vs = vs[np.argsort(dmat_u[u, vs])[:6]]
            for v in vs:
                nbr_pairs.append((u, int(v)))

    # 2) Sample peeled residual pool across strided 32k-sample chunks
    dT, dn2 = prepare_deriv_templates(T_bank)
    res_pool_chunks = []
    win_len = min(32768, max(256, n_samp - 80))
    n_chunks_pool = min(max(1, int(n_bg_chunks)), max(1, (n_samp - 80) // win_len))
    pool_starts = np.linspace(40, max(40, n_samp - win_len - 40), n_chunks_pool, dtype=np.int64)
    for ps in pool_starts:
        pe = min(n_samp, int(ps) + win_len)
        res_pool_chunks.append(
            compute_peeled_residual_chunk(zca, int(ps), pe, st, su, sa, T_bank, tmpl_chs, dT, dn2, spike_states=sp_st)
        )
    res_pool = np.concatenate(res_pool_chunks, axis=0)
    L_pool = len(res_pool)

    offs21 = np.arange(-hw, hw + 1, dtype=np.int64)
    n_bg_cal = min(256, max(32, (L_pool - 60) // 16))
    bg_t = rng.integers(25, max(26, L_pool - 26), size=n_bg_cal, dtype=np.int64)
    bg_ch_e = np.sum(res_pool[bg_t[:, None] + offs21[None, :], :].astype(np.float32) ** 2, axis=1)
    bg_med = np.empty((B, U), dtype=np.float32)
    bg_sd = np.empty((B, U), dtype=np.float32)
    for b in range(B):
        es = np.sum(bg_ch_e[:, core_chs[b]] * active_mask_f[b][None, :, :], axis=2)
        med_b = np.median(es, axis=0)
        sd_b = np.maximum(np.median(np.abs(es - med_b[None, :]), axis=0) * 1.4826, 1.0)
        bg_med[b] = med_b.astype(np.float32)
        bg_sd[b] = sd_b.astype(np.float32)

    # 3) Synthesize self-supervised training examples directly on GPU
    t_syn = time.perf_counter()
    res_pool_g = torch.from_numpy(np.ascontiguousarray(res_pool)).to(device)
    T_bank_g = torch.from_numpy(T_bank).to(device)
    T_core41_g = torch.from_numpy(T_core41).to(device)
    T_core_g = torch.from_numpy(T_core).to(device)
    t_norm_g = torch.from_numpy(t_norm).to(device)
    core_loc_g = torch.from_numpy(core_loc.astype(np.int64)).to(device)
    core_chs_g = torch.from_numpy(core_chs.astype(np.int64)).to(device)
    act_mask_g = torch.from_numpy(active_mask_f).to(device)
    n_act_g = torch.from_numpy(n_act_bu).to(device)
    bg_med_g = torch.from_numpy(bg_med).to(device)
    bg_sd_g = torch.from_numpy(bg_sd).to(device)
    offs21_g = torch.from_numpy(offs21).to(device)

    n_valid_bu = len(valid_u_idx)
    if low_snr_cal:
        w_bu = 0.35 / n_valid_bu + 0.65 * (1.0 / np.maximum(t_norm[valid_b_idx, valid_u_idx], 2.0))
    else:
        w_bu = 0.5 / n_valid_bu + 0.5 * (1.0 / np.maximum(t_norm[valid_b_idx, valid_u_idx], 2.0))
    w_bu = w_bu / w_bu.sum()

    def _sample_bu(n: int):
        pick = rng.choice(n_valid_bu, size=n, replace=True, p=w_bu)
        return (
            torch.from_numpy(valid_b_idx[pick].astype(np.int64)).to(device),
            torch.from_numpy(valid_u_idx[pick].astype(np.int64)).to(device),
        )

    def _sample_bg_windows(b_idx: torch.Tensor, u_idx: torch.Tensor) -> torch.Tensor:
        t_r = torch.randint(25, max(26, L_pool - 26), (len(b_idx),), device=device)
        ch = core_chs_g[b_idx, u_idx]
        m = act_mask_g[b_idx, u_idx].unsqueeze(1)
        return res_pool_g[t_r[:, None, None] + offs21_g[None, :, None], ch[:, None, :]] * m

    with torch.no_grad():
        # Positives (y=1): exact channel-aligned intra-bin drift interpolation + continuous sub-sample phase jitter
        n_pos = int(n_train_pos)
        bp, up = _sample_bu(n_pos)
        loc_p = core_loc_g[bp, up]
        m_p = act_mask_g[bp, up].unsqueeze(1)
        u_ph = torch.rand(n_pos, device=device)
        dt_p = torch.where(
            u_ph < 0.15,
            torch.randint(0, 2, (n_pos,), device=device) * 2 - 1,
            torch.zeros(n_pos, device=device, dtype=torch.long),
        )
        t_idx_p = (20 + dt_p)[:, None] + offs21_g[None, :]
        T_src_p = T_bank_g[bp[:, None, None], up[:, None, None], t_idx_p[:, :, None], loc_p[:, None, :]] * m_p
        sub_m = (u_ph >= 0.15) & (u_ph < 0.80)
        sub_dir = torch.randint(0, 2, (n_pos,), device=device) * 2 - 1
        t_idx_s = (20 + sub_dir)[:, None] + offs21_g[None, :]
        T_sub_p = T_bank_g[bp[:, None, None], up[:, None, None], t_idx_s[:, :, None], loc_p[:, None, :]] * m_p
        w_sub = torch.where(sub_m, 0.5 * torch.rand(n_pos, device=device), torch.zeros(n_pos, device=device)).view(
            -1, 1, 1
        )
        T_src_p = (1.0 - w_sub) * T_src_p + w_sub * T_sub_p
        if B > 1:
            jit_b = (torch.rand(n_pos, device=device) < 0.40).long() * (
                torch.randint(0, 2, (n_pos,), device=device) * 2 - 1
            )
            bp_nb = (bp + jit_b).clamp(0, B - 1)
            valid_nb = (bp_nb != bp) & (t_norm_g[bp_nb, up] > 1.5)
            T_nb_p = T_bank_g[bp_nb[:, None, None], up[:, None, None], t_idx_p[:, :, None], loc_p[:, None, :]] * m_p
            w_dr = torch.where(
                valid_nb, 0.20 + 0.70 * torch.rand(n_pos, device=device), torch.zeros(n_pos, device=device)
            ).view(-1, 1, 1)
            T_src_p = (1.0 - w_dr) * T_src_p + w_dr * T_nb_p
        T_ref_p = T_core_g[bp, up]
        tn_p = t_norm_g[bp, up]
        use_st_cal = bool(ks4_arch and B == 1)
        sig_bio_v = 0.13 if use_st_cal else 0.18
        sig_a = torch.sqrt(sig_bio_v**2 + 1.0 / (tn_p * tn_p).clamp_min(4.0))
        if use_st_cal:
            a_lo_p = (1.0 - 2.35 * sig_a).clamp(0.55, 0.70)
            a_true = torch.minimum(
                torch.maximum(1.0 + torch.randn(n_pos, device=device) * sig_a, a_lo_p), torch.full_like(sig_a, 1.52)
            )
        else:
            a_true = (1.0 + torch.randn(n_pos, device=device) * sig_a).clamp(0.55, 1.55)
        bg_p = _sample_bg_windows(bp, up)
        x_pos = a_true.view(-1, 1, 1) * T_src_p + bg_p
        a_hat_p = ((x_pos * T_ref_p).sum(dim=(1, 2)) / (tn_p * tn_p).clamp_min(1e-4)).clamp(0.45, 1.95)
        r_pos = x_pos - a_hat_p.view(-1, 1, 1) * T_ref_p
        seq_pos, stat_pos = _build_features_gpu(
            x_pos, T_ref_p, r_pos, a_hat_p, tn_p, bg_med_g[bp, up], bg_sd_g[bp, up], n_act_g[bp, up]
        )

        # Hard Negatives 1 (40%): oversampled hardest real peeled-residual background peaks!
        n_neg_bg = int(0.40 * n_pos)
        n_sub = n_neg_bg * 12
        k_sub = (n_neg_bg + 3) // 4
        top_x_l, top_T_l, top_b_l, top_u_l = [], [], [], []
        for _ in range(4):
            b_c, u_c = _sample_bu(n_sub)
            bg_c = _sample_bg_windows(b_c, u_c)
            T_c = T_core_g[b_c, u_c]
            tn_c = t_norm_g[b_c, u_c]
            snr_bg = (bg_c * T_c).sum(dim=(1, 2)) / tn_c.clamp_min(1e-4)
            _, ti = torch.topk(snr_bg, k=k_sub)
            top_x_l.append(bg_c[ti])
            top_T_l.append(T_c[ti])
            top_b_l.append(b_c[ti])
            top_u_l.append(u_c[ti])
            del bg_c, T_c
        bn1 = torch.cat(top_b_l, dim=0)[:n_neg_bg]
        un1 = torch.cat(top_u_l, dim=0)[:n_neg_bg]
        x_n1 = torch.cat(top_x_l, dim=0)[:n_neg_bg]
        T_n1 = torch.cat(top_T_l, dim=0)[:n_neg_bg]
        tn_n1 = t_norm_g[bn1, un1]
        a_n1 = ((x_n1 * T_n1).sum(dim=(1, 2)) / (tn_n1 * tn_n1).clamp_min(1e-4)).clamp(0.45, 1.95)
        r_n1 = x_n1 - a_n1.view(-1, 1, 1) * T_n1
        seq_n1, stat_n1 = _build_features_gpu(
            x_n1, T_n1, r_n1, a_n1, tn_n1, bg_med_g[bn1, un1], bg_sd_g[bn1, un1], n_act_g[bn1, un1]
        )
        del top_x_l, top_T_l, top_b_l, top_u_l

        # Hard Negatives 2 (35%): Nearby wrong-unit neighbor spikes projected onto u's active core channels
        n_neg_nb = int(0.35 * n_pos)
        if len(nbr_pairs) > 0:
            n_cand_nb = n_neg_nb * 4
            p_pick = rng.integers(0, len(nbr_pairs), size=n_cand_nb)
            u_nb_np = np.asarray([nbr_pairs[i][0] for i in p_pick], dtype=np.int64)
            v_nb_np = np.asarray([nbr_pairs[i][1] for i in p_pick], dtype=np.int64)
            b_nb_np = rng.integers(0, B, size=n_cand_nb, dtype=np.int64)
            ch_to_loc = np.full((U, n_ch), -1, dtype=np.int16)
            for uu in range(U):
                ch_to_loc[uu, tmpl_chs[uu]] = np.arange(C_s, dtype=np.int16)
            u_chs_nb = core_chs[b_nb_np, u_nb_np]
            loc_in_v = ch_to_loc[v_nb_np[:, None], u_chs_nb]
            has_ch = loc_in_v >= 0
            loc_safe = np.maximum(loc_in_v, 0)
            lags_nb = rng.integers(-6, 7, size=n_cand_nb, dtype=np.int64)

            b_nb_g = torch.from_numpy(b_nb_np).to(device)
            u_nb_g = torch.from_numpy(u_nb_np).to(device)
            v_nb_g = torch.from_numpy(v_nb_np).to(device)
            loc_g = torch.from_numpy(loc_safe.astype(np.int64)).to(device)
            has_g = torch.from_numpy(has_ch.astype(np.float32)).to(device).unsqueeze(1)
            t_idx_nb = (20 + torch.from_numpy(lags_nb).to(device))[:, None] + offs21_g[None, :]
            v_wave = (
                T_bank_g[b_nb_g[:, None, None], v_nb_g[:, None, None], t_idx_nb[:, :, None], loc_g[:, None, :]] * has_g
            )
            v_wave = v_wave * act_mask_g[b_nb_g, u_nb_g].unsqueeze(1)
            del T_bank_g, core_loc_g

            a_v = (0.65 + 0.90 * torch.rand(n_cand_nb, device=device)).view(-1, 1, 1)
            bg_nb = _sample_bg_windows(b_nb_g, u_nb_g)
            x_nb_c = a_v * v_wave + bg_nb
            T_nb_c = T_core_g[b_nb_g, u_nb_g]
            tn_nb_c = t_norm_g[b_nb_g, u_nb_g]
            cos_uv = (v_wave * T_nb_c).sum(dim=(1, 2)) / (
                torch.sqrt((v_wave * v_wave).sum(dim=(1, 2)).clamp_min(1e-6)) * tn_nb_c.clamp_min(1e-4)
            )
            ok_nb = (cos_uv < 0.88) & (tn_nb_c > 1.5)
            k_nb = min(n_neg_nb, int(ok_nb.sum().item()))
            if k_nb > 0:
                snr_nb = (x_nb_c * T_nb_c).sum(dim=(1, 2)) / tn_nb_c.clamp_min(1e-4)
                snr_nb = torch.where(ok_nb, snr_nb, torch.full_like(snr_nb, -1e9))
                _, top_nb = torch.topk(snr_nb, k=k_nb)
                bn2, un2 = b_nb_g[top_nb], u_nb_g[top_nb]
                x_n2 = x_nb_c[top_nb]
                T_n2 = T_nb_c[top_nb]
                tn_n2 = tn_nb_c[top_nb]
                a_n2 = ((x_n2 * T_n2).sum(dim=(1, 2)) / (tn_n2 * tn_n2).clamp_min(1e-4)).clamp(0.45, 1.95)
                r_n2 = x_n2 - a_n2.view(-1, 1, 1) * T_n2
                seq_n2, stat_n2 = _build_features_gpu(
                    x_n2, T_n2, r_n2, a_n2, tn_n2, bg_med_g[bn2, un2], bg_sd_g[bn2, un2], n_act_g[bn2, un2]
                )
            else:
                seq_n2 = seq_n1[:0]
                stat_n2 = stat_n1[:0]
            del x_nb_c, v_wave, bg_nb
        else:
            del T_bank_g, core_loc_g
            seq_n2 = seq_n1[:0]
            stat_n2 = stat_n1[:0]

        # Hard Negatives 3 (remaining 25%): Shifted echoes + low-amplitude partial ghosts
        n_neg_ec = max(1, n_pos - n_neg_bg - len(seq_n2))
        bn3, un3 = _sample_bu(n_neg_ec)
        lags_ec = (torch.randint(4, 11, (n_neg_ec,), device=device)) * (
            torch.randint(0, 2, (n_neg_ec,), device=device) * 2 - 1
        )
        is_ghost = torch.rand(n_neg_ec, device=device) < 0.35
        lags_ec = torch.where(is_ghost, torch.zeros_like(lags_ec), lags_ec)
        t_idx_ec = (20 + lags_ec)[:, None] + offs21_g[None, :]
        T_src_ec = T_core41_g[bn3[:, None], un3[:, None], t_idx_ec]
        if use_st_cal:
            tn_ec = t_norm_g[bn3, un3]
            sig_ec = torch.sqrt(sig_bio_v**2 + 1.0 / (tn_ec * tn_ec).clamp_min(4.0))
            a_hi_gh = (1.0 - 2.8 * sig_ec).clamp(0.40, 0.58)
            a_gh = 0.25 + (a_hi_gh - 0.25) * torch.rand(n_neg_ec, device=device)
        else:
            a_gh = 0.25 + 0.15 * torch.rand(n_neg_ec, device=device)
        a_ec = torch.where(
            is_ghost,
            a_gh,
            0.70 + 0.70 * torch.rand(n_neg_ec, device=device),
        )
        bg_ec = _sample_bg_windows(bn3, un3)
        x_n3 = a_ec.view(-1, 1, 1) * T_src_ec + bg_ec
        T_n3 = T_core_g[bn3, un3]
        tn_n3 = t_norm_g[bn3, un3]
        a_n3 = ((x_n3 * T_n3).sum(dim=(1, 2)) / (tn_n3 * tn_n3).clamp_min(1e-4)).clamp(0.45, 1.95)
        r_n3 = x_n3 - a_n3.view(-1, 1, 1) * T_n3
        seq_n3, stat_n3 = _build_features_gpu(
            x_n3, T_n3, r_n3, a_n3, tn_n3, bg_med_g[bn3, un3], bg_sd_g[bn3, un3], n_act_g[bn3, un3]
        )

        X_seq = torch.cat([seq_pos, seq_n1, seq_n2, seq_n3], dim=0)
        X_stat = torch.cat([stat_pos, stat_n1, stat_n2, stat_n3], dim=0)
        Y_lbl = torch.cat(
            [
                torch.ones(len(seq_pos), device=device),
                torch.zeros(len(seq_n1) + len(seq_n2) + len(seq_n3), device=device),
            ],
            dim=0,
        )
        res_pool_g = None
        del seq_pos, seq_n1, seq_n2, seq_n3, stat_pos, stat_n1, stat_n2, stat_n3
    dt_syn = time.perf_counter() - t_syn

    # 4) Train SpikeVerifierNet on GPU in BF16 (~1s)
    t_tr = time.perf_counter()
    net = SpikeVerifierNet(k_core=6, hid=48).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(train_steps, 1), eta_min=2e-4)
    M_tot = len(Y_lbl)
    perm = torch.randperm(M_tot, device=device)
    n_val = min(2048, M_tot // 10)
    val_idx = perm[:n_val]
    trn_idx = perm[n_val:]
    n_trn = len(trn_idx)

    net.train()
    use_bf16 = device.type == "cuda"
    for _step in track(log_fn, range(train_steps), "Train verifier", 0.84, 0.86):
        bi = trn_idx[torch.randint(0, n_trn, (batch_size,), device=device)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lg = net(X_seq[bi], X_stat[bi]).float()
            yt = Y_lbl[bi] * 0.96 + 0.02
            loss = F.binary_cross_entropy_with_logits(lg, yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.inference_mode():
        v_lg = net(X_seq[val_idx], X_stat[val_idx])
        v_acc = float(((torch.sigmoid(v_lg) >= 0.5).float() == Y_lbl[val_idx]).float().mean().item())
    del X_seq, X_stat, Y_lbl
    dt_tr = time.perf_counter() - t_tr

    # 5) Score all candidate OMP spikes on exact prefetched CPU_E3 peeled residual + GPU window gather
    t_inf = time.perf_counter()
    p_true = np.ones(N, dtype=np.float32)
    pad = 40
    core_chs_g = torch.from_numpy(core_chs.astype(np.int64)).to(device)
    active_mask_g = torch.from_numpy(active_mask_f).to(device)
    offs21_g_inf = torch.arange(-hw, hw + 1, device=device, dtype=torch.long)

    v_chunks = []
    for s in range(0, n_samp, chunk_samples):
        e = min(n_samp, s + chunk_samples)
        lo_k = int(np.searchsorted(st, s, side="left"))
        hi_k = int(np.searchsorted(st, e, side="left"))
        if hi_k > lo_k and (score_mask is None or np.any(score_mask[lo_k:hi_k])):
            v_chunks.append((max(0, s - pad), min(n_samp, e + pad), lo_k, hi_k))

    cp_gpu_v = _prepare_clean_peel_gpu(
        dict(st=st, su=su, sa=sa, templates=T_bank, tmpl_chs=tmpl_chs, d_templates=dT, d_norm2=dn2, spike_states=sp_st),
        device,
    )

    try:
        with (
            torch.inference_mode(),
            verifier_blocks(
                zca, v_chunks, "verify_p1", device, verifier_windows, T_bank, tmpl_chs, st, su, sa, sp_st
            ) as blocks,
        ):
            for (s0, e0, lo_k, hi_k), (res_g, saved) in zip(
                track(log_fn, v_chunks, "Verify blocks", 0.86, 1.0), blocks
            ):
                L_r = e0 - s0
                tk = st[lo_k:hi_k] - s0
                uk = su[lo_k:hi_k]
                ak = sa[lo_k:hi_k]
                bk = sp_st[lo_k:hi_k]
                ok = (tk >= hw) & (tk < L_r - hw) & (t_norm[bk, uk] > 1e-3)
                if score_mask is not None:
                    ok &= score_mask[lo_k:hi_k]
                idx_ok = np.flatnonzero(ok)
                if len(idx_ok) == 0:
                    del res_g
                    continue
                t_v = tk[idx_ok]
                u_v = uk[idx_ok]
                a_v = ak[idx_ok]
                b_v = bk[idx_ok]
                gk = lo_k + idx_ok
                if saved is None:
                    _apply_clean_peel_gpu(res_g, s0, e0, cp_gpu_v)
                else:
                    res_g = selected_windows(saved, idx_ok, device)

                for sb in range(0, len(idx_ok), 8192):
                    eb = min(len(idx_ok), sb + 8192)
                    tg_i = torch.from_numpy(t_v[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                    bg_i = torch.from_numpy(b_v[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                    ug_i = torch.from_numpy(u_v[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                    ag = torch.from_numpy(a_v[sb:eb]).to(device, non_blocking=True)
                    ch_g = core_chs_g[bg_i, ug_i]
                    mg = active_mask_g[bg_i, ug_i].unsqueeze(1)
                    if saved is None:
                        rg = res_g[tg_i[:, None, None] + offs21_g_inf[None, :, None], ch_g[:, None, :]] * mg
                    else:
                        rg = res_g[sb:eb] * mg
                    Tg = T_core_g[bg_i, ug_i]
                    xg = rg + ag[:, None, None] * Tg
                    seq_b, stat_b = _build_features_gpu(
                        xg,
                        Tg,
                        rg,
                        ag,
                        t_norm_g[bg_i, ug_i],
                        bg_med_g[bg_i, ug_i],
                        bg_sd_g[bg_i, ug_i],
                        n_act_g[bg_i, ug_i],
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pr_b = torch.sigmoid(net(seq_b, stat_b).float())
                    p_true[gk[sb:eb]] = pr_b.cpu().numpy()
                del res_g
    finally:
        del cp_gpu_v

    if not return_model:
        del net
        net_out = None
    else:
        net_out = net
    dt_inf = time.perf_counter() - t_inf
    keep = p_true >= float(prob_thresh)
    n_kept = int(keep.sum())
    n_dropped = N - n_kept

    # Per-unit mean posterior probability
    mean_p_u = np.zeros(U, dtype=np.float32)
    ord_u = np.argsort(su, kind="mergesort")
    u_s = su[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    for u_val, s_i, cnt in zip(uniq_u, starts, counts):
        mean_p_u[int(u_val)] = float(np.mean(p_true[ord_u[int(s_i) : int(s_i + cnt)]]))

    dt = time.perf_counter() - t0
    info = dict(
        seconds=dt,
        syn_s=dt_syn,
        train_s=dt_tr,
        inf_s=dt_inf,
        val_acc=round(v_acc, 4),
        n_in=N,
        n_kept=n_kept,
        n_dropped=n_dropped,
        prob_thresh=float(prob_thresh),
    )
    if log_fn:
        n_eval = int(np.sum(score_mask)) if score_mask is not None else N
        log_fn(
            f"  [{pass_label}] Neural SpikeVerifierNet (p>={prob_thresh:.2f}, val={v_acc:.3f}) done in {dt:.2f}s "
            f"(syn={dt_syn:.2f}s+tr={dt_tr:.2f}s+inf={dt_inf:.2f}s) | "
            f"dropped={n_dropped:,}/{n_eval:,} ({100.0 * n_dropped / max(n_eval, 1):.1f}%)"
        )
    res_out = (st[keep], su[keep], sa[keep], mean_p_u, info)
    return (*res_out, net_out) if return_model else res_out


@torch.inference_mode()
def score_dirty_spikes_with_verifier_net(
    net: SpikeVerifierNet,
    zca: np.ndarray,
    st_joint: np.ndarray,
    su_joint: np.ndarray,
    sa_joint: np.ndarray,
    is_dirty_sp: np.ndarray,
    templates_or_bank: np.ndarray,
    tmpl_chs: np.ndarray,
    sp_states: np.ndarray | None = None,
    *,
    prob_thresh: float = 0.65,
    io_label: str = "verify_p2",
    verifier_windows=None,
    chunk_samples: int = 131072,
    seed: int = 42,
    ks4_arch: bool = False,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Zero-retraining Selective Pass 2 verification: reuses the Stage 6a trained SpikeVerifierNet
    to score ONLY newly re-matched dirty-unit spikes on the exact joint (clean + dirty) peeled
    residual, leaving all clean-unit spikes 100% untouched!"""
    t0 = time.perf_counter()
    if templates_or_bank.ndim == 3:
        T_bank = templates_or_bank[None, :, :, :]
        sp_st = np.zeros(len(st_joint), dtype=np.int32)
    else:
        T_bank = templates_or_bank
        sp_st = np.zeros(len(st_joint), dtype=np.int32) if sp_states is None else np.asarray(sp_states, dtype=np.int32)

    B, U, W, C_s = T_bank.shape
    N = len(st_joint)
    n_dirty = int(np.sum(is_dirty_sp))
    if N == 0 or U == 0 or n_dirty == 0 or len(zca) < 256:
        return (
            st_joint,
            su_joint,
            sa_joint,
            np.zeros(U, dtype=np.float32),
            np.zeros(U, dtype=np.float32),
            np.zeros(U, dtype=bool),
            dict(seconds=0.0, n_dirty_in=n_dirty, n_dirty_dropped=0),
        )

    rng = np.random.default_rng(seed + 17)
    n_samp = len(zca)
    hw = 10
    w_sl = slice(20 - hw, 20 + hw + 1)
    k_core = min(6, C_s)
    min_act = min(2, k_core)

    core_loc, core_en, core_chs = core_columns(T_bank, tmpl_chs, w_sl, k_core)
    active_mask_f = (core_en >= 0.05 * np.maximum(core_en[:, :, :1], 1e-6)).astype(np.float32)
    active_mask_f[:, :, :min_act] = 1.0
    n_act_bu = active_mask_f.sum(axis=2).astype(np.float32)

    T_core = np.empty((B, U, 2 * hw + 1, k_core), dtype=np.float32)
    for b in range(B):
        for u in range(U):
            T_core[b, u] = T_bank[b, u, w_sl, :][:, core_loc[b, u]] * active_mask_f[b, u][None, :]
    t_norm = np.sqrt(np.maximum(np.sum(T_core.astype(np.float64) ** 2, axis=(2, 3)), 1e-8)).astype(np.float32)

    # Calibrate fresh bg_med / bg_sd on 4 strided 32k exact joint peeled residual chunks (~0.15s)
    dT, dn2 = prepare_deriv_templates(T_bank)
    res_pool_chunks = []
    win_len = min(32768, max(256, n_samp - 80))
    n_chunks_pool = min(4, max(1, (n_samp - 80) // win_len))
    pool_starts = np.linspace(40, max(40, n_samp - win_len - 40), n_chunks_pool, dtype=np.int64)
    for ps in pool_starts:
        pe = min(n_samp, int(ps) + win_len)
        res_pool_chunks.append(
            compute_peeled_residual_chunk(
                zca, int(ps), pe, st_joint, su_joint, sa_joint, T_bank, tmpl_chs, dT, dn2, spike_states=sp_st
            )
        )
    res_pool = np.concatenate(res_pool_chunks, axis=0)
    L_pool = len(res_pool)
    offs21 = np.arange(-hw, hw + 1, dtype=np.int64)
    n_bg_cal = min(256, max(32, (L_pool - 60) // 16))
    bg_t = rng.integers(25, max(26, L_pool - 26), size=n_bg_cal, dtype=np.int64)
    bg_ch_e = np.sum(res_pool[bg_t[:, None] + offs21[None, :], :].astype(np.float32) ** 2, axis=1)
    bg_med = np.empty((B, U), dtype=np.float32)
    bg_sd = np.empty((B, U), dtype=np.float32)
    for b in range(B):
        es = np.sum(bg_ch_e[:, core_chs[b]] * active_mask_f[b][None, :, :], axis=2)
        med_b = np.median(es, axis=0)
        sd_b = np.maximum(np.median(np.abs(es - med_b[None, :]), axis=0) * 1.4826, 1.0)
        bg_med[b] = med_b.astype(np.float32)
        bg_sd[b] = sd_b.astype(np.float32)
    del res_pool, res_pool_chunks

    t_norm_g = torch.from_numpy(t_norm).to(device)
    bg_med_g = torch.from_numpy(bg_med).to(device)
    bg_sd_g = torch.from_numpy(bg_sd).to(device)
    n_act_g = torch.from_numpy(n_act_bu).to(device)

    net.eval()
    use_bf16 = device.type == "cuda"
    p_true = np.ones(N, dtype=np.float32)
    pad = 40
    T_core_g = torch.from_numpy(T_core).to(device)
    core_chs_g = torch.from_numpy(core_chs.astype(np.int64)).to(device)
    active_mask_g = torch.from_numpy(active_mask_f).to(device)
    offs21_g_d = torch.arange(-hw, hw + 1, device=device, dtype=torch.long)

    d_chunks = []
    for s in range(0, n_samp, chunk_samples):
        e = min(n_samp, s + chunk_samples)
        lo_k = int(np.searchsorted(st_joint, s, side="left"))
        hi_k = int(np.searchsorted(st_joint, e, side="left"))
        if hi_k > lo_k and np.any(is_dirty_sp[lo_k:hi_k]):
            d_chunks.append((max(0, s - pad), min(n_samp, e + pad), lo_k, hi_k))

    cp_gpu_d = _prepare_clean_peel_gpu(
        dict(
            st=st_joint,
            su=su_joint,
            sa=sa_joint,
            templates=T_bank,
            tmpl_chs=tmpl_chs,
            d_templates=dT,
            d_norm2=dn2,
            spike_states=sp_st,
        ),
        device,
    )

    try:
        with verifier_blocks(
            zca,
            d_chunks,
            io_label,
            device,
            verifier_windows,
            T_bank,
            tmpl_chs,
            st_joint,
            su_joint,
            sa_joint,
            sp_st,
            is_dirty_sp,
        ) as blocks:
            for (s0, e0, lo_k, hi_k), (res_g, saved) in zip(
                track(log_fn, d_chunks, "Verify blocks", 0.74, 0.88), blocks
            ):
                L_r = e0 - s0
                tk = st_joint[lo_k:hi_k] - s0
                uk = su_joint[lo_k:hi_k]
                ak = sa_joint[lo_k:hi_k]
                bk = sp_st[lo_k:hi_k]
                ok = is_dirty_sp[lo_k:hi_k] & (tk >= hw) & (tk < L_r - hw) & (t_norm[bk, uk] > 1e-3)
                idx_ok = np.flatnonzero(ok)
                if len(idx_ok) == 0:
                    del res_g
                    continue
                t_v = tk[idx_ok]
                u_v = uk[idx_ok]
                a_v = ak[idx_ok]
                b_v = bk[idx_ok]
                gk = lo_k + idx_ok
                if saved is None:
                    _apply_clean_peel_gpu(res_g, s0, e0, cp_gpu_d)
                else:
                    res_g = selected_windows(saved, idx_ok, device)

                for sb in range(0, len(idx_ok), 8192):
                    eb = min(len(idx_ok), sb + 8192)
                    tg_i = torch.from_numpy(t_v[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                    bg_i = torch.from_numpy(b_v[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                    ug_i = torch.from_numpy(u_v[sb:eb].astype(np.int64)).to(device, non_blocking=True)
                    ag = torch.from_numpy(a_v[sb:eb]).to(device, non_blocking=True)
                    ch_g = core_chs_g[bg_i, ug_i]
                    mg = active_mask_g[bg_i, ug_i].unsqueeze(1)
                    if saved is None:
                        rg = res_g[tg_i[:, None, None] + offs21_g_d[None, :, None], ch_g[:, None, :]] * mg
                    else:
                        rg = res_g[sb:eb] * mg
                    Tg = T_core_g[bg_i, ug_i]
                    xg = rg + ag[:, None, None] * Tg
                    seq_b, stat_b = _build_features_gpu(
                        xg,
                        Tg,
                        rg,
                        ag,
                        t_norm_g[bg_i, ug_i],
                        bg_med_g[bg_i, ug_i],
                        bg_sd_g[bg_i, ug_i],
                        n_act_g[bg_i, ug_i],
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pr_b = torch.sigmoid(net(seq_b, stat_b).float())
                    p_true[gk[sb:eb]] = pr_b.cpu().numpy()
                del res_g
    finally:
        del cp_gpu_d

    keep = (~is_dirty_sp) | (p_true >= float(prob_thresh))
    n_dirty_kept = int(np.sum(is_dirty_sp & keep))
    n_dirty_dropped = n_dirty - n_dirty_kept

    # Fresh per-unit mean_p and keep_frac strictly for dirty units
    dirty_mean_p = np.zeros(U, dtype=np.float32)
    dirty_keep_frac = np.zeros(U, dtype=np.float32)
    dirty_scored = np.zeros(U, dtype=bool)
    d_idx = np.flatnonzero(is_dirty_sp)
    if len(d_idx) > 0:
        su_d = su_joint[d_idx]
        p_d = p_true[d_idx]
        k_d = keep[d_idx]
        ord_d = np.argsort(su_d, kind="mergesort")
        ud_s = su_d[ord_d]
        uniq_d, starts_d, cnts_d = np.unique(ud_s, return_index=True, return_counts=True)
        for u_val, s_i, cnt in zip(uniq_d, starts_d, cnts_d):
            sl = ord_d[int(s_i) : int(s_i + cnt)]
            dirty_mean_p[int(u_val)] = float(np.mean(p_d[sl]))
            dirty_keep_frac[int(u_val)] = float(np.mean(k_d[sl]))
            dirty_scored[int(u_val)] = True

    dt = time.perf_counter() - t0
    info = dict(
        seconds=dt,
        n_dirty_in=n_dirty,
        n_dirty_kept=n_dirty_kept,
        n_dirty_dropped=n_dirty_dropped,
        prob_thresh=float(prob_thresh),
    )
    if log_fn:
        log_fn(
            f"  [Stage 6b+] Selective Pass-2 Verifier (reused net, p>={prob_thresh:.2f}) done in {dt:.2f}s | "
            f"dropped={n_dirty_dropped:,}/{n_dirty:,} dirty spikes ({100.0 * n_dirty_dropped / max(n_dirty, 1):.1f}%)"
        )
    return st_joint[keep], su_joint[keep], sa_joint[keep], dirty_mean_p, dirty_keep_frac, dirty_scored, info
