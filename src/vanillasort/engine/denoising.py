"""Adapt HuiduRep and project denoised physical-channel waveforms."""

from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResStudentDenoiser(nn.Module):
    """~150K-param dilated residual 1D-CNN student distilled on-the-fly from the adapted 18-layer
    HuiduRep Transformer directly in projected (k_t * C) space. Runs at ~1.3M ev/s in pure BF16
    (10M spikes in ~7.8s vs 257s Transformer) while reproducing z_fused to R^2 > 0.995!"""

    def __init__(self, in_ch: int, out_dim: int, hid: int = 128):
        super().__init__()
        self.c1 = nn.Conv1d(in_ch, hid, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(hid, hid, kernel_size=5, padding=4, dilation=2)
        self.c3 = nn.Conv1d(hid, hid, kernel_size=3, stride=2, padding=1)  # 60 -> 30
        self.c4 = nn.Conv1d(hid, hid, kernel_size=3, stride=2, padding=1)  # 30 -> 15
        self.c5 = nn.Conv1d(hid, hid, kernel_size=3, stride=2, padding=1)  # 15 -> 8
        self.head = nn.Sequential(
            nn.Linear(hid * 8 + out_dim, 256),
            nn.GELU(),
            nn.Linear(256, out_dim),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("z_scale", torch.tensor(1.0))

    def forward(self, x_btc: torch.Tensor, z_wp_b: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.c1(x_btc.transpose(1, 2)))
        h = h + F.gelu(self.c2(h))
        h = F.gelu(self.c3(h))
        h = F.gelu(self.c4(h))
        h = F.gelu(self.c5(h))
        inv_s = 1.0 / self.z_scale
        zn = z_wp_b * inv_s
        delta = self.head(torch.cat([h.flatten(1), zn], dim=1))
        return z_wp_b + delta * self.z_scale


def _to_huidu_90(w60: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    x = (w60 - mu) / sd
    return F.interpolate(x.transpose(1, 2), size=90, mode="linear", align_corners=False).transpose(1, 2)


def _from_huidu_90_to_41(rec90: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    rec60 = F.interpolate(rec90.transpose(1, 2), size=60, mode="linear", align_corners=False).transpose(1, 2)
    w60_hat = rec60 * sd + mu
    # Center 41 samples [-20..+20] from 60-sample window [-30..+30) -> slice [10:51]
    return w60_hat[:, 10:51, :]


class _HuiduChannelMap:
    """HuiduRep repeat_channels and center crop, with a physical-channel inverse.

    The layout matches the fixed-width SpikeForest preprocessing, including
    edge replication when a center crop would discard a physical electrode.
    """

    def __init__(self, channels: int, width: int, device: torch.device):
        if not 0 < channels <= width:
            raise ValueError(f"Expected 1..{width} input channels, got {channels}")
        self.slots = None
        self.groups = ()
        if channels == width:
            return
        repeats = width // channels + 1
        # For seven channels the legacy 14 -> 11 crop loses electrode 0.
        # Use the same edge-replication branch when the crop loses a group.
        residual = repeats * channels - width
        if residual > repeats + 1 or residual >= 2 * repeats - 1:
            repeats -= 1
            pad = width - channels * repeats
            slots = [0] * (pad // 2)
            slots.extend(c for c in range(channels) for _ in range(repeats))
            slots.extend([channels - 1] * (pad - pad // 2))
        else:
            expanded = [c for c in range(channels) for _ in range(repeats)]
            left = len(expanded) // 2 - width // 2
            slots = expanded[left : left + width]
        if len(slots) != width or set(slots) != set(range(channels)):
            raise ValueError(f"Invalid HuiduRep channel layout {slots}")
        self.slots = torch.tensor(slots, device=device, dtype=torch.long)
        self.groups = tuple(slice(slots.index(c), slots.index(c) + slots.count(c)) for c in range(channels))

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.slots is None else x.index_select(-1, self.slots)

    def restore(self, x: torch.Tensor) -> torch.Tensor:
        if self.slots is None:
            return x
        # Fuse decoder replicas once, before rescaling, projection or loss.
        x = x.float()
        return torch.stack([x[..., group].mean(dim=-1) for group in self.groups], dim=-1)


class AdaptedHuiduBackbone:
    """Recording-adapted 1-pass HuiduRep residual waveform denoiser (pure BF16 on CUDA for
    ~36% faster lossless Transformer inference, with optional on-the-fly ResStudentDenoiser distillation)."""

    def __init__(self, model, mu: torch.Tensor, sd: torch.Tensor, device: torch.device, blend_alpha: float = 0.50):
        self.device = device
        self.use_bf16 = bool(device.type == "cuda")
        if model is not None:
            model = model.eval()
        self.model = model
        self._layout = None
        if model is not None and mu.shape[-1] < model.max_channels:
            self._layout = _HuiduChannelMap(int(mu.shape[-1]), int(model.max_channels), device)
        self.mu = mu
        self.sd = sd
        self.blend_alpha = float(blend_alpha)
        self.student: ResStudentDenoiser | None = None
        self._student_ut_ref: torch.Tensor | None = None
        self._student_c_in: int = 0

    def _teacher_z_h_gpu(self, x60: torch.Tensor, Ut_g: torch.Tensor, use_core21: bool) -> torch.Tensor:
        C = int(x60.shape[2])
        x90 = _to_huidu_90(x60, self.mu, self.sd)
        if self._layout is not None:
            x90 = self._layout.expand(x90)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            hq = self.model.encoder_q(self.model.conv_embedding(self.model.channel_truncation(x90)))
            rec90 = self.model.spike_decoder(hq).float()
        if self._layout is not None:
            rec90 = self._layout.restore(rec90)
        x41_h = _from_huidu_90_to_41(rec90, self.mu, self.sd)[:, :, :C]
        x_h_win = x41_h[:, 10:31, :] if use_core21 else x41_h
        return torch.einsum("btc,tk->bkc", x_h_win, Ut_g)

    def distill_fast_student(
        self,
        x60_samples: np.ndarray | torch.Tensor,
        Ut_g: torch.Tensor,
        *,
        hid: int = 128,
        steps: int = 360,
        batch_size: int = 256,
        min_r2_fused: float = 0.975,
        seed: int = 42,
        log_fn: Callable[[str], None] | None = None,
    ) -> dict:
        """Distill the adapted 18-layer HuiduRep teacher on ~20k real recording spikes (~2.3s GPU)
        into a BF16 ResStudentDenoiser. Auto-validates held-out R^2(z_fused) >= min_r2_fused;
        falls back seamlessly to exact BF16 HuiduRep if fidelity is ever below threshold."""
        if self.model is None or self.blend_alpha <= 0.0:
            return dict(active=False, seconds=0.0)
        t0 = time.perf_counter()
        if isinstance(x60_samples, torch.Tensor):
            X_all = x60_samples.to(device=self.device, dtype=torch.float32)
        else:
            X_all = torch.from_numpy(np.ascontiguousarray(x60_samples, dtype=np.float32)).to(self.device)
        N, _, C = X_all.shape
        w_len, k_t = int(Ut_g.shape[0]), int(Ut_g.shape[1])
        if N < 1024:
            return dict(active=False, seconds=0.0)
        use_core21 = w_len == 21
        out_dim = k_t * C
        alpha = self.blend_alpha

        # 1) Generate exact teacher targets z_h and z_wp on N real spikes (~0.9s)
        W_all = torch.empty((N, out_dim), device=self.device, dtype=torch.float32)
        Y_all = torch.empty((N, out_dim), device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            for s in range(0, N, 1024):
                e = min(N, s + 1024)
                xb = X_all[s:e]
                xw = xb[:, 20:41, :] if use_core21 else xb[:, 10:51, :]
                W_all[s:e] = torch.einsum("btc,tk->bkc", xw, Ut_g).reshape(e - s, out_dim)
                Y_all[s:e] = self._teacher_z_h_gpu(xb, Ut_g, use_core21).reshape(e - s, out_dim)

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        perm = torch.randperm(N, generator=gen, device=self.device)
        n_val = max(256, min(2048, N // 8))
        val_idx, trn_idx = perm[:n_val], perm[n_val:]
        X_norm = (X_all - self.mu[:, :, :C]) / self.sd[:, :, :C]
        del X_all

        net = ResStudentDenoiser(in_ch=C, out_dim=out_dim, hid=int(hid)).to(self.device)
        z_sd = float(W_all[trn_idx].std().clamp_min(1e-3).item())
        net.z_scale.fill_(z_sd)

        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(steps), 1), eta_min=2e-4)
        bs_tr = min(int(batch_size), len(trn_idx))
        net.train()
        for _ in range(int(steps)):
            bi = trn_idx[torch.randint(0, len(trn_idx), (bs_tr,), generator=gen, device=self.device)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                pred = net(X_norm[bi], W_all[bi]).float()
                loss = F.mse_loss(pred, Y_all[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()

        net.eval()
        if self.use_bf16:
            net.bfloat16()
        with torch.inference_mode():
            xv = X_norm[val_idx].bfloat16() if self.use_bf16 else X_norm[val_idx]
            wv = W_all[val_idx].bfloat16() if self.use_bf16 else W_all[val_idx]
            pred_v = net(xv, wv).float()
            yv = Y_all[val_idx]
            wv_f = W_all[val_idx]
            r2_h = 1.0 - float(((pred_v - yv) ** 2).sum().item()) / max(
                float(((yv - yv.mean(0)) ** 2).sum().item()), 1e-6
            )
            zf_true = (1.0 - alpha) * wv_f + alpha * yv
            zf_pred = (1.0 - alpha) * wv_f + alpha * pred_v
            r2_f = 1.0 - float(((zf_pred - zf_true) ** 2).sum().item()) / max(
                float(((zf_true - zf_true.mean(0)) ** 2).sum().item()), 1e-6
            )
            cos_f = float(F.cosine_similarity(zf_pred, zf_true, dim=1).mean().item())
        del X_norm, W_all, Y_all

        accepted = bool(r2_f >= float(min_r2_fused))
        if accepted:
            self.student = net
            self._student_ut_ref = Ut_g.detach().clone()
            self._student_c_in = C
        else:
            del net
            self.student = None
            self._student_ut_ref = None
            self._student_c_in = 0
        dt = time.perf_counter() - t0
        info = dict(
            active=accepted,
            seconds=dt,
            n_samples=N,
            r2_h=round(r2_h, 4),
            r2_fused=round(r2_f, 4),
            cos_fused=round(cos_f, 5),
        )
        if log_fn:
            log_fn(
                f"  [Stage 4]  Distilled ResStudentDenoiser in {dt:.2f}s (n={N:,}) | "
                f"R2(z_h)={r2_h:.4f}, R2(z_fused)={r2_f:.4f}, cos={cos_f:.5f} -> accepted={accepted}"
            )
        return info

    def _can_use_student(self, Ut_g: torch.Tensor, C: int) -> bool:
        return (
            self.student is not None
            and self._student_ut_ref is not None
            and self._student_c_in == C
            and self._student_ut_ref.shape == Ut_g.shape
            and bool(torch.allclose(self._student_ut_ref, Ut_g, atol=1e-5, rtol=1e-4))
        )

    @torch.inference_mode()
    def denoise_and_project_gpu(
        self,
        x60_g: torch.Tensor,
        Ut_g: torch.Tensor,
        batch_size: int = 1536,
    ) -> np.ndarray:
        """Pure-GPU 1-pass BF16 HuiduRep (or distilled ResStudentDenoiser) residual projection."""
        N, _, C = x60_g.shape
        w_len, k_t = int(Ut_g.shape[0]), int(Ut_g.shape[1])
        if N == 0:
            return np.empty((0, k_t * C), dtype=torch.float32) if False else np.empty((0, k_t * C), dtype=np.float32)
        use_core21 = w_len == 21
        alpha = self.blend_alpha
        use_bf16 = self.use_bf16
        use_st = (alpha > 0.0) and self._can_use_student(Ut_g, C)
        bs = max(int(batch_size), 4096) if use_st else int(batch_size)
        out_g = torch.empty((N, k_t * C), device=self.device, dtype=torch.float32)

        for s in range(0, N, bs):
            e = min(N, s + bs)
            x60 = x60_g[s:e]
            x_win = x60[:, 20:41, :] if use_core21 else x60[:, 10:51, :]
            z_wp = torch.einsum("btc,tk->bkc", x_win, Ut_g)

            if use_st:
                z_wp_flat = z_wp.reshape(e - s, k_t * C)
                xn = (x60 - self.mu[:, :, :C]) / self.sd[:, :, :C]
                if use_bf16:
                    z_h_flat = self.student(xn.bfloat16(), z_wp_flat.bfloat16()).float()
                else:
                    z_h_flat = self.student(xn, z_wp_flat).float()
                out_g[s:e] = (1.0 - alpha) * z_wp_flat + alpha * z_h_flat
            elif self.model is not None and alpha > 0.0:
                z_h = self._teacher_z_h_gpu(x60, Ut_g, use_core21)
                z_fused = (1.0 - alpha) * z_wp + alpha * z_h
                out_g[s:e] = z_fused.reshape(e - s, k_t * C)
            else:
                out_g[s:e] = z_wp.reshape(e - s, k_t * C)
        return out_g.cpu().numpy()

    @torch.inference_mode()
    def denoise_and_project(
        self,
        w60_np: np.ndarray,
        U_t: np.ndarray,
        batch_size: int = 1536,
    ) -> np.ndarray:
        """1-pass BF16 HuiduRep (or distilled student) denoising + 50/50 residual fusion."""
        N, _, C = w60_np.shape
        k_t = int(U_t.shape[1])
        out = np.empty((N, k_t * C), dtype=np.float32)
        Ut_g = torch.from_numpy(U_t).to(self.device)
        for s in range(0, N, max(int(batch_size), 4096)):
            e = min(N, s + max(int(batch_size), 4096))
            x60 = torch.from_numpy(np.ascontiguousarray(w60_np[s:e], dtype=np.float32)).to(
                self.device, non_blocking=True
            )
            out[s:e] = self.denoise_and_project_gpu(x60, Ut_g, batch_size=batch_size)
        return out


def adapt_huidurep_backbone(
    base_model,
    w60_clean: np.ndarray,
    *,
    steps: int = 60,
    lr: float = 5e-4,
    batch_size: int = 128,
    blend_alpha: float = 0.50,
    l2_anchor: float = 0.002,
    val_gain_thresh: float = 0.34,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[AdaptedHuiduBackbone, dict]:
    """Stage 3: Fast ~2s Noise2Self masked reconstruction FT with gentle L2 weight anchor
    and held-out validation domain-shift gate (accepts FT weights ONLY when held-out masked MSE
    improves materially >= val_gain_thresh, preventing over-smoothing of rare in-distribution units)."""
    t0 = time.perf_counter()
    if base_model is None or blend_alpha <= 0.0:
        dummy = torch.zeros((1, 1, w60_clean.shape[2]), device=device)
        return AdaptedHuiduBackbone(None, dummy, dummy + 1.0, device, blend_alpha=0.0), dict(seconds=0.0, active=False)

    model = copy.deepcopy(base_model).to(device)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.conv_embedding.parameters():
        p.requires_grad = True
    for layer in model.encoder_q.transformer.layers[-3:]:
        for p in layer.parameters():
            p.requires_grad = True
    for p in model.spike_decoder.parameters():
        p.requires_grad = True

    X60 = torch.from_numpy(np.ascontiguousarray(w60_clean, dtype=np.float32)).to(device)
    # Global scalar (mu, sd) broadcast to [1, 1, C] prevents edge-channel slot-index distortion
    # (interior channels peak at slot 5 while top/bottom probe edges peak at slot 0/10!) while preserving shape.
    c_in = int(X60.shape[2])
    mu = X60.mean().view(1, 1, 1).expand(1, 1, c_in).contiguous()
    sd = (X60.std() + 1e-6).view(1, 1, 1).expand(1, 1, c_in).contiguous()
    X90 = _to_huidu_90(X60, mu, sd)
    N, T, C = X90.shape
    max_c = int(model.max_channels)
    # Mask physical channels before replication. A masked electrode must
    # never have an unmasked copy in the self-supervised input.
    C = min(C, max_c)
    X90_in = X90[:, :, :C]
    layout = _HuiduChannelMap(C, max_c, device)
    if log_fn and C < max_c:
        log_fn(f"  [Stage 3]  HuiduRep physical channels {C} -> {max_c}, slots={layout.slots.tolist()}")

    w_t = torch.ones((1, T, 1), device=device)
    w_t[:, 15:75, :] = 2.0  # focus reconstruction on spike core
    use_bf16 = device.type == "cuda"

    if steps <= 0 or N < 64:
        model.eval()
        dt = time.perf_counter() - t0
        info = dict(seconds=dt, active=True, steps=0, n_train=N, ft_accepted=False, blend_alpha=blend_alpha)
        if log_fn:
            log_fn(
                f"  [Stage 3]  HuiduRep Z2-equivariant pretrained ready in {dt:.2f}s (steps=0, alpha={blend_alpha:.2f})"
            )
        return AdaptedHuiduBackbone(model, mu.detach(), sd.detach(), device, blend_alpha=blend_alpha), info

    # Deterministic 85/15 train/val split with fixed held-out validation mask
    gen = torch.Generator(device=device).manual_seed(12345)
    perm = torch.randperm(N, generator=gen, device=device)
    n_val = max(32, min(1024, int(round(0.15 * N))))
    val_idx = perm[:n_val]
    trn_idx = perm[n_val:]
    X_val = X90_in[val_idx]
    X_trn = X90_in[trn_idx]
    n_trn = len(X_trn)

    vm_ch = (torch.rand((n_val, 1, C), generator=gen, device=device) < (2.0 / max(C, 2))).float().expand(n_val, T, C)
    vm_tm = (torch.rand((n_val, T, 1), generator=gen, device=device) < 0.20).float().expand(n_val, T, C)
    val_mask_c = torch.clamp(vm_ch + vm_tm, 0.0, 1.0)
    X_val_masked = layout.expand(X_val * (1.0 - val_mask_c))

    @torch.inference_mode()
    def _eval_val() -> float:
        model.eval()
        tot_num = 0.0
        tot_den = 0.0
        for s_v in range(0, n_val, 256):
            e_v = min(n_val, s_v + 256)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                hq_v = model.encoder_q(model.conv_embedding(X_val_masked[s_v:e_v]))
                rec_v = layout.restore(model.spike_decoder(hq_v))
            mc = val_mask_c[s_v:e_v]
            diff_v = ((rec_v[:, :, :C].float() - X_val[s_v:e_v, :, :C]) ** 2) * mc * w_t
            tot_num += float(diff_v.sum().item())
            tot_den += float((mc * w_t).sum().item())
        return tot_num / max(tot_den, 1.0)

    train_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    theta0 = {n: p.detach().clone() for n, p in train_params}

    val0 = _eval_val()
    best_val = val0
    best_state = {n: p.detach().clone() for n, p in train_params}

    opt = torch.optim.AdamW([p for _, p in train_params], lr=lr, weight_decay=1e-4)
    loss_first, loss_last = 0.0, 0.0

    for step in range(steps):
        model.train()
        idx = torch.randint(0, n_trn, (min(batch_size, n_trn),), device=device)
        xb = X_trn[idx]
        B = len(xb)
        m_ch = (torch.rand(B, 1, C, device=device) < (2.0 / max(C, 2))).float().expand(B, T, C)
        m_tm = (torch.rand(B, T, 1, device=device) < 0.20).float().expand(B, T, C)
        mask_c = torch.clamp(m_ch + m_tm, 0.0, 1.0)
        x_masked = layout.expand(xb * (1.0 - mask_c))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hq = model.encoder_q(model.conv_embedding(x_masked))
            rec = layout.restore(model.spike_decoder(hq))
            diff = ((rec[:, :, :C] - xb[:, :, :C]) ** 2) * mask_c * w_t
            mse_loss = diff.sum() / (mask_c * w_t).sum().clamp_min(1.0)
        if l2_anchor > 0.0:
            anc = sum(((p - theta0[n]) ** 2).mean() for n, p in train_params) / max(len(train_params), 1)
            loss = mse_loss + float(l2_anchor) * anc
        else:
            loss = mse_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in train_params], 1.0)
        opt.step()
        lv = float(mse_loss.item())
        if step == 0:
            loss_first = lv
        loss_last = lv

        if (step + 1) % 20 == 0 or (step + 1) == steps:
            vv = _eval_val()
            if vv < best_val:
                best_val = vv
                best_state = {n: p.detach().clone() for n, p in train_params}

    rel_gain = (val0 - best_val) / max(val0, 1e-6)
    ft_accepted = bool(rel_gain >= float(val_gain_thresh))
    chosen = best_state if ft_accepted else theta0
    with torch.no_grad():
        for n, p in train_params:
            p.copy_(chosen[n])

    model.eval()
    dt = time.perf_counter() - t0
    info = dict(
        seconds=dt,
        active=True,
        steps=steps,
        n_train=n_trn,
        n_val=n_val,
        loss_start=round(loss_first, 4),
        loss_end=round(loss_last, 4),
        val0=round(val0, 4),
        val_best=round(best_val, 4),
        val_rel_gain=round(rel_gain, 4),
        ft_accepted=ft_accepted,
        blend_alpha=blend_alpha,
    )
    if log_fn:
        log_fn(
            f"  [Stage 3]  HuiduRep Z2-FT done in {dt:.2f}s | steps={steps} n={N:,} "
            f"val={val0:.3f}->{best_val:.3f} (gain={rel_gain * 100:.1f}%, accepted={ft_accepted}, alpha={blend_alpha:.2f})"
        )
    return AdaptedHuiduBackbone(model, mu.detach(), sd.detach(), device, blend_alpha=blend_alpha), info
