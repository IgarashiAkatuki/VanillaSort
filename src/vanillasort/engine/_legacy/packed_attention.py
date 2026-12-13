"""Prepare the fixed 64-feature cosine-attention heads for the SM120 FlashAttention kernel."""

from functools import lru_cache, partial
from weakref import proxy

import torch

from .flash_local import attend

_SOURCE = r"""
__device__ float norm64(float even, float odd) {
    float a = __fmul_rn(even, even), b = __fmul_rn(odd, odd);
    // PyTorch reduces contiguous 64-feature FP32 heads at distances
    // 32, 16, 8, 4, 2, 1. Each lane owns an adjacent even/odd pair.
    for (int step = 16; step > 0; step >>= 1) {
        a = __fadd_rn(a, __shfl_down_sync(0xffffffff, a, step));
        b = __fadd_rn(b, __shfl_down_sync(0xffffffff, b, step));
    }
    return __fsqrt_rn(__shfl_sync(0xffffffff, __fadd_rn(a, b), 0));
}
__device__ unsigned short half_bits(float v) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(out) : "f"(v));
    return out;
}
__device__ void rotate_normalize(const float* x, unsigned short* out, float c, float s, float scale) {
    float a = x[0], b = x[1];
    float even = __fsub_rn(__fmul_rn(a,c), __fmul_rn(b,s));
    float odd  = __fadd_rn(__fmul_rn(a,s), __fmul_rn(b,c));
    float n = norm64(even, odd);
    float denom = n < 1e-6f ? 1e-6f : n;
    out[0] = half_bits(__fmul_rn(__fdiv_rn(even, denom), scale));
    out[1] = half_bits(__fmul_rn(__fdiv_rn(odd, denom), scale));
}
extern "C" __global__ void prepare(const float* qkv, const float* cosine, const float* sine,
    const float* scale, unsigned short* packed, int rows, int length, int heads) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int row = i / 32, pair = i % 32;
    if (row >= rows) return;
    int token = row / heads, head = row % heads;
    int pos = (token % length) * 32 + pair;
    int d = heads * 64, span = rows * 64;
    const float* src = qkv + token * 3 * d + head * 64 + pair * 2;
    unsigned short* dst = packed + row * 64 + pair * 2;
    rotate_normalize(src, dst, cosine[pos], sine[pos], *scale);
    rotate_normalize(src + d, dst + span, cosine[pos], sine[pos], *scale);
    dst[2*span] = half_bits(src[2*d]);
    dst[2*span+1] = half_bits(src[2*d+1]);
}
"""


@lru_cache(maxsize=4)
def _kernel(device):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(
            _SOURCE, "prepare", nvcc_options=["--fmad=false"]
        )


def _pack(qkv, attn, kernel):
    batch, length, _ = qkv.shape
    heads = attn.nhead
    rows = batch * length * heads
    packed = torch.empty(
        (3, batch, length, heads, 64), device=qkv.device, dtype=torch.float16
    )
    kernel(
        grid=((rows * 32 + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[
            qkv,
            attn.rope_cos,
            attn.rope_sin,
            attn.qk_cosine_scale,
            packed,
            rows,
            length,
            heads,
        ],
        stream=torch.cuda.current_stream(qkv.device),
    )
    return packed.transpose(2, 3).unbind(0)


def _supported(attn):
    return (
        attn.head_dim == 64
        and attn.qk_normalization == "l2"
        and type(attn.qkv) is torch.nn.Linear
        and attn.rope_cos.ndim == 2
        and attn.rope_cos.shape[1] == 32
        and attn.rope_sin.shape == attn.rope_cos.shape
        and attn.qk_cosine_scale.numel() == 1
        and all(
            a.is_cuda
            and a.device == attn.qkv.weight.device
            and a.dtype == torch.float32
            and a.is_contiguous()
            for a in (
                attn.qkv.weight,
                attn.rope_cos,
                attn.rope_sin,
                attn.qk_cosine_scale,
            )
        )
    )


@torch.inference_mode()
def check_layers(layers, chunk):
    from vanillasort.models.detector import apply_rotary_embedding

    if not layers or any(
        not _supported(m.self_attn) or m.self_attn.rope_cos.shape[0] < chunk
        for m in layers
    ):
        raise ValueError(
            "Packed FlashAttention requires a 64-feature FP32 cosine/RoPE encoder"
        )
    attn = layers[0].self_attn
    device = attn.qkv.weight.device
    kernel = _kernel(device)
    gen = torch.Generator(device=device).manual_seed(606)
    raw = torch.randn(
        (1, chunk, 3 * attn.d_model), generator=gen, device=device, dtype=torch.float32
    )
    raw[:, 0] = 0
    raw[:, 1] *= 1e-9
    q, k, v = raw.reshape(1, chunk, 3, attn.nhead, 64).permute(2, 0, 3, 1, 4).unbind()
    cs, sn = attn.rope_cos[:chunk][None, None], attn.rope_sin[:chunk][None, None]
    q, k = attn.normalize_query_key(
        apply_rotary_embedding(q, cs, sn), apply_rotary_embedding(k, cs, sn)
    )
    if any(
        not torch.equal(p, x.half())
        for p, x in zip(_pack(raw, attn, kernel), (q, k, v))
    ):
        raise RuntimeError(
            "Packed Q/K/V disagrees with this PyTorch reduction or checkpoint"
        )
    return kernel


def _forward(
    attn,
    original,
    chunk,
    kernel,
    report,
    x,
    disallowed_mask=None,
    key_padding_mask=None,
    local_window=None,
    causal=False,
):
    if (
        attn.training
        or torch.is_grad_enabled()
        or x.dtype != torch.float32
        or not x.is_cuda
        or x.shape[1] != chunk
        or disallowed_mask is not None
        or key_padding_mask is not None
        or local_window is None
        or x.numel() * 3 >= 2**31
    ):
        return original(x, disallowed_mask, key_padding_mask, local_window, causal)
    qkv = attn.qkv(x)
    if qkv.dtype != torch.float32 or not qkv.is_contiguous():
        return original(x, disallowed_mask, key_padding_mask, local_window, causal)
    q, k, v = _pack(qkv, attn, kernel)
    result = attend(q, k, v, local_window, causal).transpose(1, 2).reshape_as(x)
    if report is not None:
        report["packed_attention_calls"] = report.get("packed_attention_calls", 0) + 1
    return attn.out_proj(result.float())


def bind(attn, original, chunk, kernel, report):
    return partial(_forward, proxy(attn), original, chunk, kernel, report)
