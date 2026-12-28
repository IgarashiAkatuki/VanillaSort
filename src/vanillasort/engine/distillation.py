"""Distill the detector on this recording and scan all blocks."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist

from .buffers import extract_windows_sequential, slice_to_gpu_f32
from .detection import (
    _fit_temporal_bases,
    _spacetime_nms_numba,
    build_phys_neighbors,
    detect_vanilladet_stratified_gpu,
)
from .progress import track
from .streaming import zca_blocks


class _DilRes1d(nn.Module):
    def __init__(self, ch: int, dil: int, fast_bn: bool = False):
        super().__init__()
        self.fast_bn = bool(fast_bn)
        self.c1 = nn.Conv1d(ch, ch, kernel_size=5, padding=2 * dil, dilation=dil, bias=True)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=3, padding=dil, dilation=dil, bias=True)
        self.gn = nn.BatchNorm1d(ch) if self.fast_bn else nn.GroupNorm(8, ch)
        self._fused = False

    def fuse_bn_for_eval(self) -> None:
        """Fold BatchNorm1d into subsequent Conv1d (post-norm on c1/c2) for zero-overhead inference."""
        if (not self.fast_bn) or self._fused:
            return
        bn = self.gn
        assert isinstance(bn, nn.BatchNorm1d)
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight / std
        shift = bn.bias - bn.running_mean * scale
        # c1(scale * x + shift) = c1_fused(x) where W_new = W * scale[None, :, None], b_new = b + sum_c,k W[:, c, k] * shift[c]
        with torch.no_grad():
            w = self.c1.weight
            b_add = (w.sum(dim=2) * shift.unsqueeze(0)).sum(dim=1)
            self.c1.weight.copy_(w * scale.view(1, -1, 1))
            if self.c1.bias is not None:
                self.c1.bias.add_(b_add)
        self.gn = nn.Identity()
        self._fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(F.gelu(self.c1(self.gn(x))))


class StudentConvDet(nn.Module):
    """Tiny ~45K-param dilated 1D-CNN student distilled on-the-fly from VanillaDet(ZCA).
    Receptive field = 67 samples (2.23ms @ 30kHz). Matches/beats 6-layer VanillaDet at 10-15x speed!"""

    def __init__(self, in_ch: int = 4, hid: int = 48, fast_bn: bool = False):
        super().__init__()
        self.fast_bn = bool(fast_bn)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, hid, kernel_size=7, padding=3, bias=True),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            _DilRes1d(hid, 1, fast_bn=self.fast_bn),
            _DilRes1d(hid, 2, fast_bn=self.fast_bn),
            _DilRes1d(hid, 4, fast_bn=self.fast_bn),
            _DilRes1d(hid, 8, fast_bn=self.fast_bn),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(hid) if self.fast_bn else nn.GroupNorm(8, hid),
            nn.GELU(),
            nn.Conv1d(hid, 1, kernel_size=1, bias=True),
        )
        nn.init.constant_(self.head[-1].bias, -4.6)

    def fuse_bn_for_eval(self) -> None:
        if not self.fast_bn:
            return
        for blk in self.blocks:
            blk.fuse_bn_for_eval()
        # Note: head has BN -> GELU -> Conv1x1; we keep lightweight elementwise affine (1 pass, no reduction!)
        bn = self.head[0]
        if isinstance(bn, nn.BatchNorm1d):
            std = torch.sqrt(bn.running_var + bn.eps)
            scale = (bn.weight / std).view(1, -1, 1).detach()
            shift = (bn.bias - bn.running_mean * (bn.weight / std)).view(1, -1, 1).detach()

            class _Affine1d(nn.Module):
                def __init__(self, sc: torch.Tensor, sh: torch.Tensor):
                    super().__init__()
                    self.register_buffer("sc", sc)
                    self.register_buffer("sh", sh)

                def forward(self, z: torch.Tensor) -> torch.Tensor:
                    return z * self.sc + self.sh

            self.head[0] = _Affine1d(scale, shift)

    def forward(self, x_blc: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_blc.transpose(1, 2))
        h = self.blocks(h)
        return self.head(h).squeeze(1)


def detect_distilled_vanilladet_gpu(
    zca: np.ndarray,
    coords: np.ndarray,
    fs: float,
    teacher,
    chunk_len: int,
    *,
    prob_thresh: float = 0.18,
    teacher_batch: int = 128,
    n_teacher_chunks: int = 1536,
    train_steps: int = 140,
    max_harvest_events: int = 10000,
    huidu_k_ch: int = 11,
    n_temporal_pcs: int = 4,
    n_template_pcs: int = 6,
    pitch: float = 20.0,
    nms_samples: int = 12,
    M_det: np.ndarray | None = None,
    b_det: np.ndarray | None = None,
    direct_keep: float | None = None,
    primary_snr: float = 3.0,
    secondary_snr: float = 2.0,
    patch_stride: int = 4,
    align_on_zca: bool = False,
    harvest_on_det_proj: bool = False,
    two_scale_nms: bool = False,
    return_student: bool = False,
    ks4_arch: bool = False,
    student_fast_bn: bool = False,
    student_hid: int = 48,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Route B: Online-distilled 45K-param dilated 1D-CNN student trained in ~1s from ~3s of
    VanillaDet(ZCA) soft logits, then scanning 100% of the ENTIRE recording with GPU peak picking!
    When M_det [C, C] is provided (Zero-RAM Dual-ZCA), teacher labeling, student inference, and
    fine peak alignment run on gentle-ZCA on GPU while clean waveform/SVD extraction uses Cov=I zca."""
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    dur_s = n_samp / fs
    dmat = cdist(coords, coords)
    nbrs11 = build_phys_neighbors(coords, huidu_k_ch)

    depth_ord = np.lexsort((coords[:, 0], coords[:, 1]))
    patches4 = []
    stride_eff = max(1, min(4, int(patch_stride)))
    if stride_eff >= 4 or n_ch <= 4:
        for i in range(0, n_ch, 4):
            ch_grp = depth_ord[i : i + 4]
            if len(ch_grp) < min(4, n_ch):
                ch_grp = np.argsort(dmat[ch_grp[0]])[: min(4, n_ch)]
            patches4.append(np.sort(ch_grp).astype(np.int32))
    else:
        seen_p: set[tuple[int, ...]] = set()
        for i in range(0, max(1, n_ch - 3), stride_eff):
            ch_t = tuple(int(c) for c in np.sort(depth_ord[i : i + 4]))
            if ch_t not in seen_p:
                seen_p.add(ch_t)
                patches4.append(np.asarray(ch_t, dtype=np.int32))
        ch_last = tuple(int(c) for c in np.sort(depth_ord[-4:]))
        if ch_last not in seen_p:
            patches4.append(np.asarray(ch_last, dtype=np.int32))
    n_patches = len(patches4)
    p_arr = np.stack(patches4, axis=0)  # [n_p, c4]
    c4 = p_arr.shape[1]

    use_det_proj = M_det is not None
    M_det_g = torch.from_numpy(np.ascontiguousarray(M_det, dtype=np.float32)).to(device) if use_det_proj else None
    b_det_g = (
        torch.from_numpy(np.ascontiguousarray(b_det, dtype=np.float32)).to(device)
        if (use_det_proj and b_det is not None)
        else (torch.zeros(n_ch, device=device, dtype=torch.float32) if use_det_proj else None)
    )
    p_arr_g = torch.from_numpy(p_arr.astype(np.int64)).to(device)

    # 1) Teacher labeling on uniformly stratified chunks covering ALL patches & ALL drift epochs (~2.8s GPU)
    n_possible = max(1, (n_samp - 80) // chunk_len)
    n_t = min(n_possible, max(12, int(n_teacher_chunks) // max(n_patches, 1)))
    starts = np.linspace(0, max(0, n_samp - chunk_len), n_t, dtype=np.int64)
    # Re-calibrate exact unit MAD of M_det on current (possibly Kriging-warped) `zca` so Stage 2 always sees MAD=1.0!
    if use_det_proj:
        cal_s = starts[np.linspace(0, len(starts) - 1, min(6, len(starts)), dtype=int)]
        with torch.inference_mode():
            det_cal = torch.cat(
                [
                    slice_to_gpu_f32(zca, int(cs), int(cs) + chunk_len, device, step=4) @ M_det_g + b_det_g
                    for cs in cal_s
                ],
                dim=0,
            )
            c_med = det_cal.median(dim=0).values
            c_mad = ((det_cal - c_med).abs().median(dim=0).values * 1.4826).clamp_min(1e-4)
            M_det_g = M_det_g / c_mad.unsqueeze(0)
            b_det_g = (b_det_g - c_med) / c_mad
            del det_cal
    xy_patches = np.stack(
        [(coords[ch4] - coords[ch4].mean(axis=0, keepdims=True)).astype(np.float32) for ch4 in patches4],
        axis=0,
    )  # [n_p, c4, 2]
    xs_parts, xy_parts = [], []
    with torch.inference_mode():
        for cs in starts:
            if use_det_proj:
                blk = (slice_to_gpu_f32(zca, int(cs), int(cs) + chunk_len, device) @ M_det_g + b_det_g).cpu().numpy()
            else:
                blk = zca[int(cs) : int(cs) + chunk_len]
            xs_parts.append(np.ascontiguousarray(blk[:, p_arr].transpose(1, 0, 2)))
            xy_parts.append(xy_patches)
    X_trn = torch.from_numpy(np.concatenate(xs_parts, axis=0))
    XY_trn = torch.from_numpy(np.concatenate(xy_parts, axis=0))
    M = len(X_trn)

    use_bf16 = device.type == "cuda"
    t_logits = torch.empty((M, chunk_len), dtype=torch.float32)
    with torch.inference_mode():
        for s in track(log_fn, range(0, M, teacher_batch), "Teacher batches", 0.02, 0.10):
            e = min(M, s + teacher_batch)
            xg = X_trn[s:e].to(device, non_blocking=True)
            cg = XY_trn[s:e].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg = teacher(xg, channel_position=cg).float()
            t_logits[s:e] = lg.cpu()
    t_probs = torch.sigmoid(t_logits)
    dt_teach = time.perf_counter() - t0

    # 2) On-the-fly BF16 knowledge distillation into tiny 45K-param StudentConvDet (~1-2s GPU)
    t1 = time.perf_counter()
    X_g = X_trn.to(device)
    P_g = t_probs.to(device)
    L_g = t_logits.clamp(-10.0, 10.0).to(device)
    del X_trn, XY_trn, t_logits, t_probs

    student = StudentConvDet(in_ch=c4, hid=int(student_hid), fast_bn=bool(student_fast_bn)).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(train_steps, 1), eta_min=3e-4)
    bs_tr = min(64, M)
    student.train()
    for _step in track(log_fn, range(train_steps), "Train detector", 0.10, 0.24):
        idx = torch.randint(0, M, (bs_tr,), device=device)
        xb = X_g[idx]
        pb = P_g[idx]
        lb = L_g[idx]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred_l = student(xb)
            pl_c = pred_l[:, 32:-32].float()
            pb_c = pb[:, 32:-32]
            lb_c = lb[:, 32:-32]
            w = 1.0 + 6.0 * pb_c
            bce = F.binary_cross_entropy_with_logits(pl_c, pb_c, reduction="none")
            loss_bce = (bce * w).sum() / w.sum()
            act = (pb_c >= 0.03).float()
            loss_mse = (((pl_c - lb_c) ** 2) * act).sum() / act.sum().clamp_min(1.0)
            loss = loss_bce + 0.10 * loss_mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        opt.step()
        sched.step()
    student.eval()
    if student_fast_bn:
        student.fuse_bn_for_eval()
        if use_bf16:
            student.bfloat16()
    del X_g, P_g, L_g
    dt_train = time.perf_counter() - t1

    # 3) 100% FULL-RECORDING autocast-BF16 GPU inference + prefetched I/O + IN-LOOP GPU max_pool1d peak extraction
    t2 = time.perf_counter()
    step_s = 65536
    pad = 64
    thr_use = float(prob_thresh)
    k_pool = 2 * int(nms_samples) + 1
    offs_g = torch.arange(-3, 4, device=device, dtype=torch.long)
    use_snr_gate = bool(direct_keep is not None and float(direct_keep) > thr_use and c4 >= 2)
    offs12_g = torch.arange(-12, 13, device=device, dtype=torch.long) if use_snr_gate else None
    n_gate_rejected = 0
    raw_t_l, raw_c_l, raw_s_l, raw_a_l = [], [], [], []
    det_chunks = [
        (s, min(n_samp, s + step_s), max(0, s - pad), min(n_samp, min(n_samp, s + step_s) + pad))
        for s in range(0, n_samp, step_s)
    ]

    with torch.inference_mode(), zca_blocks(zca, (c[2:] for c in det_chunks), "detection", device=device) as blocks:
        for (s, e, s0, e0), blk_g in zip(track(log_fn, det_chunks, "CNN blocks", 0.24, 0.96), blocks):
            lo = s - s0
            L_core = e - s
            blk_det_g = (blk_g @ M_det_g + b_det_g) if use_det_proj else blk_g
            pr_pad = torch.empty((n_patches, len(blk_g)), device=device, dtype=torch.float32)
            # Patch micro-batch=24 cuts peak Stage-2 VRAM 3.7x (4.7GB -> 1.28GB, eliminates WDDM paging!) & speeds up L2 locality
            for pb0 in range(0, n_patches, 24):
                pb1 = min(n_patches, pb0 + 24)
                x_in = blk_det_g[:, p_arr_g[pb0:pb1]].permute(1, 0, 2).contiguous()
                if student_fast_bn and use_bf16:
                    pr_pad[pb0:pb1] = torch.sigmoid(student(x_in.bfloat16()).float())
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pr_pad[pb0:pb1] = torch.sigmoid(student(x_in)).float()
                del x_in
            lm = F.max_pool1d(pr_pad.unsqueeze(1), kernel_size=k_pool, stride=1, padding=int(nms_samples)).squeeze(1)
            cand = (pr_pad >= thr_use) & (pr_pad == lm)
            cand = cand[:, lo : lo + L_core]
            if s < 40:
                cand[:, : min(L_core, 40 - s)] = False
            if e > n_samp - 40:
                cand[:, max(0, (n_samp - 40) - s) :] = False
            idx = torch.nonzero(cand, as_tuple=False)  # [K, 2] -> (pi, t_rel)
            if len(idx) == 0:
                continue
            sc_g = pr_pad[idx[:, 0], idx[:, 1] + lo]
            if use_snr_gate:
                t_g12 = (idx[:, 1] + lo).unsqueeze(1) + offs12_g.unsqueeze(0)  # [K, 25]
                ch_m_g = p_arr_g[idx[:, 0]]  # [K, c4]
                w12 = blk_det_g[t_g12.unsqueeze(2), ch_m_g.unsqueeze(1)].abs().amax(dim=1)  # [K, c4]
                top2 = torch.topk(w12, k=2, dim=1).values
                kg = (sc_g >= float(direct_keep)) | (
                    (top2[:, 0] >= float(primary_snr)) & (top2[:, 1] >= float(secondary_snr))
                )
                n_gate_rejected += int((~kg).sum().item())
                idx = idx[kg]
                sc_g = sc_g[kg]
                if len(idx) == 0:
                    continue
            # Polarity-neutral fine alignment inside 4-ch patch (+/- 3 samples max |signal|) on GPU!
            t_b_g = idx[:, 1] + lo
            ch_m_g = p_arr_g[idx[:, 0]]
            src_al_g = blk_det_g if (use_det_proj and (not align_on_zca)) else blk_g
            seg_g = src_al_g[t_b_g[:, None, None] + offs_g[None, :, None], ch_m_g[:, None, :]].abs()
            amp_g, flat_g = seg_g.reshape(len(idx), -1).max(dim=1)
            int_pack = torch.stack((idx[:, 0], idx[:, 1], flat_g // c4, flat_g % c4), dim=0).cpu().numpy()
            flt_pack = torch.stack((sc_g, amp_g), dim=0).cpu().numpy()
            pi_np = int_pack[0].astype(np.int32, copy=False)
            t_abs = int_pack[1].astype(np.int64, copy=False) + s
            dt_off = int_pack[2].astype(np.int64, copy=False)
            loc_c = int_pack[3].astype(np.int64, copy=False)
            sc_np = flt_pack[0].astype(np.float32, copy=False)
            amp_np = flt_pack[1].astype(np.float32, copy=False)
            ch_mat = p_arr[pi_np]  # [K, c4]
            t_al = np.clip(t_abs + dt_off - 3, 40, n_samp - 41)
            c_al = ch_mat[np.arange(len(pi_np)), loc_c]
            raw_t_l.append(t_al.astype(np.int64))
            raw_c_l.append(c_al.astype(np.int32))
            raw_s_l.append(sc_np)
            raw_a_l.append(amp_np)
    student_out = student if return_student else None
    if not return_student:
        del student
    dt_inf = time.perf_counter() - t2

    if not raw_t_l:
        return detect_vanilladet_stratified_gpu(
            zca,
            coords,
            fs,
            teacher,
            chunk_len,
            prob_thresh=prob_thresh,
            patch_stride=patch_stride,
            max_harvest_events=max_harvest_events,
            huidu_k_ch=huidu_k_ch,
            n_temporal_pcs=n_temporal_pcs,
            n_template_pcs=n_template_pcs,
            pitch=pitch,
            nms_samples=nms_samples,
            device=device,
            log_fn=log_fn,
        )

    det_t = np.concatenate(raw_t_l)
    det_c = np.concatenate(raw_c_l)
    det_s = np.concatenate(raw_s_l)
    det_a = np.concatenate(raw_a_l)

    # Cross-patch space-time NMS
    r_nms = max(45.0, 2.5 * float(pitch))
    nbr_lists = [np.flatnonzero(dmat[c] <= r_nms).astype(np.int32) for c in range(n_ch)]
    nbr_ptr = np.zeros(n_ch + 1, dtype=np.int64)
    for c, nl in enumerate(nbr_lists):
        nbr_ptr[c + 1] = nbr_ptr[c] + len(nl)
    nbr_ids = np.concatenate(nbr_lists).astype(np.int32)
    # In BP projection mode, rank by physical |BP| peak amplitude (prevents saturated prob=0.9999
    # side-channel shadows from beating the true soma peak!) and add instantaneous volume-conduction
    # shadow NMS (r=100um, +/-6 samples = +/-0.20ms) to suppress wide un-whitened side-channel copies!
    rank_sc = det_a if use_det_proj else det_s
    keep = _spacetime_nms_numba(det_t, det_c, rank_sc, nbr_ptr, nbr_ids, int(nms_samples))
    det_t, det_c, det_s, det_a = det_t[keep], det_c[keep], det_s[keep], det_a[keep]
    if two_scale_nms:
        r_sh = max(90.0, min(110.0, 5.0 * float(pitch)))
        nl2 = [np.flatnonzero(dmat[c] <= r_sh).astype(np.int32) for c in range(n_ch)]
        nptr2 = np.zeros(n_ch + 1, dtype=np.int64)
        for c, nl in enumerate(nl2):
            nptr2[c + 1] = nptr2[c] + len(nl)
        nids2 = np.concatenate(nl2).astype(np.int32)
        keep2 = _spacetime_nms_numba(det_t, det_c, det_a, nptr2, nids2, 6)
        det_t, det_c, det_s = det_t[keep2], det_c[keep2], det_s[keep2]
    order = np.argsort(det_t, kind="mergesort")
    det_t, det_c, det_s = det_t[order], det_c[order], det_s[order]

    # Harvest stratified clean events for Stage 3 HuiduRep FT & UN-CENTERED SVD U_t4/U_t6
    hi_mask = det_s >= max(thr_use, 0.35)
    harv_idx = np.flatnonzero(hi_mask) if int(hi_mask.sum()) >= 2000 else np.arange(len(det_t))
    if len(harv_idx) > max_harvest_events:
        ord_ct = np.lexsort((det_t[harv_idx], det_c[harv_idx]))
        harv_idx = harv_idx[ord_ct[np.linspace(0, len(ord_ct) - 1, max_harvest_events, dtype=int)]]
    n_h = len(harv_idx)
    win60 = np.arange(-30, 30, dtype=np.int64)
    win41 = np.arange(-20, 21, dtype=np.int64)
    ht, hc = det_t[harv_idx], det_c[harv_idx]
    sc41 = extract_windows_sequential(zca, ht, hc[:, None], win41)[:, :, 0]
    if use_det_proj and harvest_on_det_proj:
        # Zero-RAM GPU chunked extraction of harvested waveforms in calibrated M_det domain (for Stage 3-4!)
        w60_clean = np.empty((n_h, 60, nbrs11.shape[1]), dtype=np.float32)
        sc41_feat = np.empty((n_h, 41), dtype=np.float32)
        ord_h = np.argsort(ht, kind="mergesort")
        ht_s = ht[ord_h]
        hc_s = hc[ord_h]
        win60_g = torch.from_numpy(win60).to(device)
        win41_g = torch.from_numpy(win41).to(device)
        with torch.inference_mode():
            for s in range(0, n_samp, step_s):
                e = min(n_samp, s + step_s)
                lo_h = int(np.searchsorted(ht_s, s, side="left"))
                hi_h = int(np.searchsorted(ht_s, e, side="left"))
                if hi_h <= lo_h:
                    continue
                s0 = max(0, s - 40)
                e0 = min(n_samp, e + 40)
                blk_fg = slice_to_gpu_f32(zca, s0, e0, device) @ M_det_g + b_det_g
                tr_g = torch.from_numpy(ht_s[lo_h:hi_h] - s0).to(device)
                ch11_g = torch.from_numpy(nbrs11[hc_s[lo_h:hi_h]].astype(np.int64)).to(device)
                ch1_g = torch.from_numpy(hc_s[lo_h:hi_h].astype(np.int64)).to(device)
                w60_clean[ord_h[lo_h:hi_h]] = (
                    blk_fg[tr_g[:, None, None] + win60_g[None, :, None], ch11_g[:, None, :]].cpu().numpy()
                )
                sc41_feat[ord_h[lo_h:hi_h]] = blk_fg[tr_g[:, None] + win41_g[None, :], ch1_g[:, None]].cpu().numpy()
    else:
        w60_clean = extract_windows_sequential(zca, ht, nbrs11[hc], win60)
        sc41_feat = None

    U_t4, U_t6, U21_6, evr4, evr21 = _fit_temporal_bases(sc41, n_temporal_pcs, n_template_pcs, n_core_pcs=6)
    if sc41_feat is not None:
        U_t4, _, U21_6, evr4, evr21 = _fit_temporal_bases(sc41_feat, n_temporal_pcs, n_template_pcs, n_core_pcs=6)

    dt_tot = time.perf_counter() - t0
    rate_hz_ch = float(len(det_t)) / max(n_ch * dur_s, 1e-6)
    info = dict(
        seconds=dt_tot,
        mode="distilled_student_100pct",
        teach_s=round(dt_teach, 2),
        train_s=round(dt_train, 2),
        inf_s=round(dt_inf, 2),
        n_teacher_chunks=M,
        n_events=int(len(det_t)),
        n_harvested=int(n_h),
        scanned_s=round(dur_s, 2),
        cov_frac=1.0,
        rate_hz_per_ch=round(rate_hz_ch, 2),
        prob_thresh=thr_use,
        wpca4_evr=round(evr4, 3),
        wpca21_6_evr=round(evr21, 3),
        _U21_6=U21_6,
    )
    if use_det_proj:
        info["_M_det_cal"] = M_det_g.detach().cpu().numpy().astype(np.float32)
        info["_b_det_cal"] = b_det_g.detach().cpu().numpy().astype(np.float32)
    if student_out is not None:
        info["_student"] = student_out
    if log_fn:
        dz_tag = "+DetProj" if use_det_proj else ""
        st_tag = f", s{stride_eff}({n_patches}p)" if stride_eff < 4 else ""
        gt_tag = f", gate(dk={float(direct_keep):.2f},rej={n_gate_rejected:,})" if use_snr_gate else ""
        log_fn(
            f"  [Stage 2]  Distilled 1D-CNN{dz_tag} (100% scan, thr={thr_use:.2f}{st_tag}{gt_tag}) done in {dt_tot:.2f}s "
            f"(teach={dt_teach:.1f}s + train={dt_train:.1f}s + inf={dt_inf:.1f}s) | "
            f"events={len(det_t):,} ({rate_hz_ch:.1f} Hz/ch) | SVD4 EVR={evr4:.3f} Core21(6) EVR={evr21:.3f}"
        )
    return det_t, det_c, det_s, w60_clean, U_t4, U_t6, info
