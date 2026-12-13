"""Use a contiguous FP32 GEMM right operand for the frozen detector's full CUDA batches."""

from functools import partial
from weakref import proxy
import torch
import torch.nn.functional as F


def _projection(linear, rhs, shape, x):
    if (
        linear.training
        or torch.is_grad_enabled()
        or x.shape != shape
        or x.device != rhs.device
        or x.dtype != rhs.dtype
        or torch.is_autocast_enabled("cuda")
        or not x.is_contiguous()
    ):
        return F.linear(x, linear.weight, linear.bias)
    return torch.addmm(linear.bias, x.view(-1, shape[-1]), rhs).view(
        *shape[:-1], linear.out_features
    )


@torch.inference_mode()
def install_rhs(model, length, stats):
    if model.training or torch.backends.cuda.matmul.allow_tf32:
        return
    layers = getattr(getattr(model, "transformer_encoder", None), "layers", ())
    if not layers:
        return
    device = next(model.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        return
    gen = torch.Generator(device=device).manual_seed(4103)
    probes = {}
    installed = 0
    for layer in layers:
        for linear in (
            layer.linear1,
            layer.linear2,
            layer.self_attn.qkv,
            layer.self_attn.out_proj,
        ):
            if (
                type(linear) is not torch.nn.Linear
                or getattr(linear.forward, "__func__", None)
                is not torch.nn.Linear.forward
                or linear.weight.dtype != torch.float32
                or linear.bias is None
            ):
                continue
            shape = (8, length, linear.in_features)
            if shape not in probes:
                probes[shape] = torch.randn(
                    shape, device=device, dtype=torch.float32, generator=gen
                )
            x = probes[shape]
            rhs = linear.weight.detach().T.contiguous()
            candidate = partial(_projection, proxy(linear), rhs, shape)
            if not torch.equal(candidate(x), F.linear(x, linear.weight, linear.bias)):
                continue
            linear.forward = candidate
            installed += 1
            stats["packed_fp32_linears"] = installed
    stats["packed_fp32_linears"] = installed


def detector_setup(
    old, stats, model, length, *, rotary_device=None, report=None, attention="reference"
):
    kwargs = dict(rotary_device=rotary_device, report=report, attention=attention)
    if (
        attention != "flash2"
        or rotary_device is None
        or torch.device(rotary_device).type != "cuda"
        or torch.cuda.get_device_capability(rotary_device) != (12, 0)
        or next(model.parameters()).dtype != torch.float32
    ):
        return old(model, length, **kwargs)
    try:
        count = old(model, length, **{**kwargs, "attention": "flash2-packed"})
    except (ImportError, RuntimeError, ValueError, AttributeError, OSError) as exc:
        stats["packed_attention_fallback"] = type(exc).__name__
        count = old(model, length, **kwargs)
    else:
        stats["packed_attention_layers"] = count
    try:
        install_rhs(model, length, stats)
    except torch.cuda.OutOfMemoryError:
        stats["layout_memory_fallback"] = True
    if report is not None:
        report["fp32_detector_layout"] = stats.get("packed_fp32_linears", 0)
    return count
