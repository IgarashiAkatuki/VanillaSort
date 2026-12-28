"""Subtract fitted spikes and compute local residuals."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit


def _prepare_clean_peel_gpu(clean_peel: dict | None, device: torch.device) -> dict | None:
    """Upload compact clean-unit template tables once to GPU for zero-CPU-copy Pass-2 clean peeling."""
    if clean_peel is None or len(clean_peel.get("st", ())) == 0:
        return None
    T_cl = np.ascontiguousarray(clean_peel["templates"], dtype=np.float32)
    dT_cl = clean_peel.get("d_templates")
    dn2_cl = clean_peel.get("d_norm2")
    if dT_cl is None or dn2_cl is None:
        dT_cl, dn2_cl = prepare_deriv_templates(T_cl)
    W = int(T_cl.shape[2] if T_cl.ndim == 4 else T_cl.shape[1])
    return dict(
        st=np.asarray(clean_peel["st"], dtype=np.int64),
        su=np.asarray(clean_peel["su"], dtype=np.int32),
        sa=np.asarray(clean_peel["sa"], dtype=np.float32),
        sp_st=(
            np.asarray(clean_peel["spike_states"], dtype=np.int32)
            if clean_peel.get("spike_states") is not None
            else None
        ),
        use_bank=bool(T_cl.ndim == 4 and clean_peel.get("spike_states") is not None),
        hw=W // 2,
        offs_g=torch.arange(-(W // 2), W - (W // 2), device=device, dtype=torch.long),
        T_g=torch.from_numpy(T_cl).to(device),
        dT_g=torch.from_numpy(np.ascontiguousarray(dT_cl, dtype=np.float32)).to(device),
        dn2_g=torch.from_numpy(np.ascontiguousarray(dn2_cl, dtype=np.float32)).to(device),
        tchs_g=torch.from_numpy(np.ascontiguousarray(clean_peel["tmpl_chs"], dtype=np.int64)).to(device),
    )


def _add_flat_(dst: torch.Tensor, index: torch.Tensor, values: torch.Tensor) -> None:
    """Ordered CUDA accumulation for the flat OMP and residual buffers.

    The reference run used deterministic index_add_ for repeated indices.
    Use its accumulating indexed-write path locally, leaving the caller's
    process-wide deterministic setting and Tensor methods untouched.
    """
    if dst.is_cuda:
        dst.index_put_((index,), values, accumulate=True)
    else:
        dst.index_add_(0, index, values)


def _apply_clean_peel_gpu(xg_lc: torch.Tensor, s0: int, e0: int, cp: dict | None) -> None:
    """In-place zero-sync GPU subtraction of spikes (+ bounded dh/dt) directly on xg [L_pad, C]."""
    if cp is None:
        return
    hw = cp["hw"]
    st = cp["st"]
    lo = int(np.searchsorted(st, s0 - hw, side="left"))
    hi = int(np.searchsorted(st, e0 + hw, side="right"))
    if hi <= lo:
        return
    L_pad, n_ch = int(xg_lc.shape[0]), int(xg_lc.shape[1])
    dev = xg_lc.device
    offs_g = cp["offs_g"]
    use_bank = cp["use_bank"]
    T_g, dT_g, dn2_g, tchs_g = cp["T_g"], cp["dT_g"], cp["dn2_g"], cp["tchs_g"]
    su_a, sa_a, sp_a = cp["su"], cp["sa"], cp["sp_st"]

    tk_all = st[lo:hi] - s0
    su_all = su_a[lo:hi]
    sa_all = sa_a[lo:hi]
    sp_all = sp_a[lo:hi] if use_bank else None
    is_inb_full = (tk_all >= hw) & (tk_all < L_pad - hw)
    inb_idx = np.flatnonzero(is_inb_full)
    bnd_idx = np.flatnonzero(~is_inb_full)

    flat_xg = xg_lc.view(-1)
    # Pass 1a: Interior spikes (99.9%+): zero boolean-mask CUDA syncs!
    for sb in range(0, len(inb_idx), 2048):
        sel = inb_idx[sb : sb + 2048]
        tk_g = torch.from_numpy(tk_all[sel].astype(np.int64)).to(dev, non_blocking=True)
        uk_g = torch.from_numpy(su_all[sel].astype(np.int64)).to(dev, non_blocking=True)
        ak_g = torch.from_numpy(sa_all[sel]).to(dev, non_blocking=True)
        if use_bank:
            bk_g = torch.from_numpy(sp_all[sel].astype(np.int64)).to(dev, non_blocking=True)
            vals = T_g[bk_g, uk_g] * ak_g[:, None, None]
        else:
            vals = T_g[uk_g] * ak_g[:, None, None]
        t_mat = tk_g[:, None] + offs_g[None, :]
        ch_mat = tchs_g[uk_g]
        flat_idx = (t_mat.unsqueeze(2) * n_ch + ch_mat.unsqueeze(1)).reshape(-1)
        _add_flat_(flat_xg, flat_idx, -vals.reshape(-1))

    # Pass 1b: Rare boundary spikes overlapping [s0, e0) edges
    if len(bnd_idx) > 0:
        tk_g = torch.from_numpy(tk_all[bnd_idx].astype(np.int64)).to(dev, non_blocking=True)
        uk_g = torch.from_numpy(su_all[bnd_idx].astype(np.int64)).to(dev, non_blocking=True)
        ak_g = torch.from_numpy(sa_all[bnd_idx]).to(dev, non_blocking=True)
        if use_bank:
            bk_g = torch.from_numpy(sp_all[bnd_idx].astype(np.int64)).to(dev, non_blocking=True)
            vals = T_g[bk_g, uk_g] * ak_g[:, None, None]
        else:
            vals = T_g[uk_g] * ak_g[:, None, None]
        t_mat = tk_g[:, None] + offs_g[None, :]
        ch_mat = tchs_g[uk_g]
        inb = (t_mat >= 0) & (t_mat < L_pad)
        m3 = inb.unsqueeze(2).expand_as(vals)
        t_exp = t_mat.unsqueeze(2).expand_as(vals)[m3]
        c_exp = ch_mat.unsqueeze(1).expand_as(vals)[m3]
        _add_flat_(flat_xg, t_exp * n_ch + c_exp, -vals[m3])

    # Pass 2: Bounded 1st-order dh/dt sub-sample derivative peeling (zero CUDA syncs!)
    d_idx = np.flatnonzero(is_inb_full & (sa_all > 0.25))
    for sb in range(0, len(d_idx), 2048):
        sel = d_idx[sb : sb + 2048]
        tk_g = torch.from_numpy(tk_all[sel].astype(np.int64)).to(dev, non_blocking=True)
        uk_g = torch.from_numpy(su_all[sel].astype(np.int64)).to(dev, non_blocking=True)
        ak_g = torch.from_numpy(sa_all[sel]).to(dev, non_blocking=True)
        if use_bank:
            bk_g = torch.from_numpy(sp_all[sel].astype(np.int64)).to(dev, non_blocking=True)
            dT_sub = dT_g[bk_g, uk_g]
            dn2_sub = dn2_g[bk_g, uk_g]
        else:
            dT_sub = dT_g[uk_g]
            dn2_sub = dn2_g[uk_g]
        t_mat = tk_g[:, None] + offs_g[None, :]
        ch_mat = tchs_g[uk_g]
        r_sub = xg_lc[t_mat.unsqueeze(2), ch_mat.unsqueeze(1)]
        dot_d = (r_sub * dT_sub).sum(dim=(1, 2))
        c1 = torch.where(
            dn2_sub > 1e-4,
            (dot_d / (ak_g * dn2_sub.clamp_min(1e-4))).clamp(-0.60, 0.60),
            torch.zeros_like(dot_d),
        )
        dvals = (ak_g * c1)[:, None, None] * dT_sub
        flat_idx = (t_mat.unsqueeze(2) * n_ch + ch_mat.unsqueeze(1)).reshape(-1)
        _add_flat_(flat_xg, flat_idx, -dvals.reshape(-1))


@njit(cache=True, nogil=True)
def _subtract_spikes_numba(
    res: np.ndarray,
    s: int,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    templates: np.ndarray,
    d_templates: np.ndarray,
    d_norm2: np.ndarray,
    tmpl_chs: np.ndarray,
    lo: int,
    hi: int,
):
    """Exact peeled subtraction + bounded 1st-order dh/dt sub-sample derivative peeling (eliminates
    sub-sample jitter residual shadows around high-SNR spikes!)."""
    L = res.shape[0]
    W = templates.shape[1]
    C_s = templates.shape[2]
    hw = W // 2
    for k in range(lo, hi):
        t = times[k] - s
        u = units[k]
        a = amps[k]
        t0 = 0 if t - hw < 0 else t - hw
        t1 = L if t + hw + 1 > L else t + hw + 1
        w0 = t0 - (t - hw)
        for dt in range(t1 - t0):
            ti = t0 + dt
            wi = w0 + dt
            for j in range(C_s):
                ch = tmpl_chs[u, j]
                res[ti, ch] -= a * templates[u, wi, j]
        # Bounded sub-sample dh/dt projection for interior spikes
        dn2 = d_norm2[u]
        if t - hw >= 0 and t + hw + 1 <= L and dn2 > 1e-4 and a > 0.25:
            dot_d = np.float32(0.0)
            base_t = t - hw
            for wi in range(W):
                ti = base_t + wi
                for j in range(C_s):
                    ch = tmpl_chs[u, j]
                    dot_d += res[ti, ch] * d_templates[u, wi, j]
            c1 = dot_d / (a * dn2)
            if c1 > 0.60:
                c1 = np.float32(0.60)
            elif c1 < -0.60:
                c1 = np.float32(-0.60)
            ac1 = a * c1
            if ac1 != 0.0:
                for wi in range(W):
                    ti = base_t + wi
                    for j in range(C_s):
                        ch = tmpl_chs[u, j]
                        res[ti, ch] -= ac1 * d_templates[u, wi, j]


@njit(cache=True, nogil=True)
def _subtract_spikes_bank_numba(
    res: np.ndarray,
    s: int,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    spike_states: np.ndarray,
    T_bank: np.ndarray,
    d_bank: np.ndarray,
    dn2_bank: np.ndarray,
    tmpl_chs: np.ndarray,
    lo: int,
    hi: int,
):
    """Drift-state-aware peeled subtraction + bounded dh/dt peeling directly on un-warped zca_raw."""
    L = res.shape[0]
    W = T_bank.shape[2]
    C_s = T_bank.shape[3]
    hw = W // 2
    for k in range(lo, hi):
        t = times[k] - s
        u = units[k]
        a = amps[k]
        b = spike_states[k]
        t0 = 0 if t - hw < 0 else t - hw
        t1 = L if t + hw + 1 > L else t + hw + 1
        w0 = t0 - (t - hw)
        for dt in range(t1 - t0):
            ti = t0 + dt
            wi = w0 + dt
            for j in range(C_s):
                ch = tmpl_chs[u, j]
                res[ti, ch] -= a * T_bank[b, u, wi, j]
        dn2 = dn2_bank[b, u]
        if t - hw >= 0 and t + hw + 1 <= L and dn2 > 1e-4 and a > 0.25:
            dot_d = np.float32(0.0)
            base_t = t - hw
            for wi in range(W):
                ti = base_t + wi
                for j in range(C_s):
                    ch = tmpl_chs[u, j]
                    dot_d += res[ti, ch] * d_bank[b, u, wi, j]
            c1 = dot_d / (a * dn2)
            if c1 > 0.60:
                c1 = np.float32(0.60)
            elif c1 < -0.60:
                c1 = np.float32(-0.60)
            ac1 = a * c1
            if ac1 != 0.0:
                for wi in range(W):
                    ti = base_t + wi
                    for j in range(C_s):
                        ch = tmpl_chs[u, j]
                        res[ti, ch] -= ac1 * d_bank[b, u, wi, j]


def prepare_deriv_templates(templates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered temporal derivative dT/dt and its L2 norm^2 per template (supports 3D or 4D bank)."""
    dT = np.zeros_like(templates, dtype=np.float32)
    if templates.ndim == 4:
        if templates.shape[1] > 0 and templates.shape[2] >= 3:
            dT[:, :, 1:-1, :] = 0.5 * (templates[:, :, 2:, :] - templates[:, :, :-2, :])
        dn2 = np.sum(dT * dT, axis=(2, 3)).astype(np.float32)
        return dT, dn2
    if templates.shape[0] > 0 and templates.shape[1] >= 3:
        dT[:, 1:-1, :] = 0.5 * (templates[:, 2:, :] - templates[:, :-2, :])
    dn2 = np.sum(dT * dT, axis=(1, 2)).astype(np.float32)
    return dT, dn2


_PEEL_POOL: ThreadPoolExecutor | None = None

_PEEL_POOL_W: int = 0


def _get_peel_pool() -> ThreadPoolExecutor | None:
    global _PEEL_POOL, _PEEL_POOL_W
    if _PEEL_POOL is None:
        w = max(1, min(6, max(1, (os.cpu_count() or 4) - 2)))
        _PEEL_POOL_W = w
        if w > 1:
            _PEEL_POOL = ThreadPoolExecutor(max_workers=w)
    return _PEEL_POOL


def compute_peeled_residual_chunk(
    zca: np.ndarray,
    s: int,
    e: int,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    d_templates: np.ndarray | None = None,
    d_norm2: np.ndarray | None = None,
    spike_states: np.ndarray | None = None,
    *,
    raw_f16: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact peeled residual on [s:e] via red-black parallel GIL-free Numba subtraction + dh/dt peeling
    (supports both static 3D templates and drift-indexed 4D T_bank!)."""
    L = int(e - s)
    hw = (templates.shape[2] if templates.ndim == 4 else templates.shape[1]) // 2
    pool = _get_peel_pool()
    from .buffers import CompactF16Array

    is_f16_c = isinstance(zca, CompactF16Array)
    is_raw_nd = isinstance(zca, np.ndarray) and (not isinstance(zca, np.memmap)) and zca.dtype == np.float32
    if is_f16_c:
        raw_sl = zca._data[s:e] if raw_f16 is None else raw_f16
        if pool is not None and L >= 16384:
            res = np.empty((L, zca.shape[1]), dtype=np.float32)
            c_edges = np.linspace(0, L, _PEEL_POOL_W + 1, dtype=np.int64)

            def _conv_slab(ab: tuple[int, int]) -> None:
                a_, b_ = ab
                res[a_:b_] = raw_sl[a_:b_]

            list(pool.map(_conv_slab, [(int(c_edges[i]), int(c_edges[i + 1])) for i in range(_PEEL_POOL_W)]))
        else:
            res = raw_sl.astype(np.float32, copy=True)
    elif pool is not None and is_raw_nd and L >= 16384:
        res = np.empty((L, zca.shape[1]), dtype=np.float32)
        c_edges = np.linspace(0, L, _PEEL_POOL_W + 1, dtype=np.int64)

        def _copy_slab(ab: tuple[int, int]) -> None:
            a_, b_ = ab
            res[a_:b_] = zca[s + a_ : s + b_]

        list(pool.map(_copy_slab, [(int(c_edges[i]), int(c_edges[i + 1])) for i in range(_PEEL_POOL_W)]))
    else:
        res = np.array(zca[s:e], dtype=np.float32, copy=True)

    lo = int(np.searchsorted(times, s - hw, side="left"))
    hi = int(np.searchsorted(times, e + hw, side="right"))
    if hi > lo:
        if d_templates is None or d_norm2 is None:
            d_templates, d_norm2 = prepare_deriv_templates(templates)
        use_bank = bool(templates.ndim == 4 and spike_states is not None)
        if not use_bank:
            t3 = templates[0] if templates.ndim == 4 else templates
            d3 = d_templates[0] if d_templates.ndim == 4 else d_templates
            n3 = d_norm2[0] if d_norm2.ndim == 2 else d_norm2

        # Red-black disjoint time-slab parallel subtraction is 100% commutative (bit-exact) ONLY when
        # dh/dt derivative peeling is disabled (d_norm2==0, e.g. Stage 6e); when dh/dt is active,
        # keep exact temporal-order serial Numba subtraction so odd->even slab boundaries never reorder
        # overlapping dh/dt projections (parallel f16->f32 copy above remains 100% bit-exact!).
        has_dhdt = bool(np.any(d_norm2 > 1e-4))
        n_slabs = (
            min(12, 2 * _PEEL_POOL_W)
            if ((not has_dhdt) and pool is not None and L >= 16384 and (hi - lo) >= 512)
            else 1
        )
        if n_slabs >= 4 and (L // n_slabs) >= max(256, 8 * hw):
            t_cuts = np.linspace(s, e, n_slabs + 1, dtype=np.int64)
            idx_cuts = np.empty(n_slabs + 1, dtype=np.int64)
            idx_cuts[0] = lo
            idx_cuts[n_slabs] = hi
            for p_i in range(1, n_slabs):
                idx_cuts[p_i] = int(np.searchsorted(times, int(t_cuts[p_i]), side="left"))

            def _run_slab(lh: tuple[int, int]) -> None:
                l_, h_ = lh
                if h_ <= l_:
                    return
                if use_bank:
                    _subtract_spikes_bank_numba(
                        res, s, times, units, amps, spike_states, templates, d_templates, d_norm2, tmpl_chs, l_, h_
                    )
                else:
                    _subtract_spikes_numba(res, s, times, units, amps, t3, d3, n3, tmpl_chs, l_, h_)

            even_jobs = [
                (int(idx_cuts[p_i]), int(idx_cuts[p_i + 1]))
                for p_i in range(0, n_slabs, 2)
                if idx_cuts[p_i + 1] > idx_cuts[p_i]
            ]
            odd_jobs = [
                (int(idx_cuts[p_i]), int(idx_cuts[p_i + 1]))
                for p_i in range(1, n_slabs, 2)
                if idx_cuts[p_i + 1] > idx_cuts[p_i]
            ]
            if even_jobs:
                # Run first slab inline if needed to ensure Numba JIT warm; remaining run in parallel
                _run_slab(even_jobs[0])
                if len(even_jobs) > 1:
                    list(pool.map(_run_slab, even_jobs[1:]))
            if odd_jobs:
                list(pool.map(_run_slab, odd_jobs))
        elif use_bank:
            _subtract_spikes_bank_numba(
                res, s, times, units, amps, spike_states, templates, d_templates, d_norm2, tmpl_chs, lo, hi
            )
        else:
            _subtract_spikes_numba(res, s, times, units, amps, t3, d3, n3, tmpl_chs, lo, hi)
    return res
