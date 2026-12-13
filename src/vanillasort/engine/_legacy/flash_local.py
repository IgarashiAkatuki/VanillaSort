"""Optional SM120 fixed-head FlashAttention 2 detector inference on Windows."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
import sys

import torch


class _Inputs(C.Structure):
    _fields_ = (
        [(name, C.c_void_p) for name in ("q", "k", "v", "out", "lse")]
        + [
            ("stride", C.c_longlong * 9),
        ]
        + [(name, C.c_int) for name in ("batch", "heads", "length", "left", "right")]
    )


def _check(code):
    if code:
        raise RuntimeError(f"CUDA driver error {code} in local FlashAttention 2")


@lru_cache(maxsize=8)
def _kernel(device):
    if sys.platform != "win32" or torch.cuda.get_device_capability(device) != (12, 0):
        raise ValueError(
            "This local FlashAttention 2 build requires a Windows SM120 GPU"
        )
    path = Path(__file__).with_name("local_flash_sm120.cubin")
    if not path.is_file():
        raise FileNotFoundError(path)
    dll = C.WinDLL("nvcuda.dll")
    ptr = C.c_void_p
    pointer = C.POINTER(ptr)
    dll.cuModuleLoad.argtypes = [pointer, C.c_char_p]
    dll.cuModuleGetFunction.argtypes = [pointer, ptr, C.c_char_p]
    dll.cuFuncSetAttribute.argtypes = [ptr, C.c_int, C.c_int]
    dll.cuLaunchKernel.argtypes = [ptr, *([C.c_uint] * 7), ptr, pointer, pointer]
    module = ptr()
    functions = {}
    with torch.cuda.device(device):
        torch.cuda.current_stream(device)
        _check(dll.cuModuleLoad(C.byref(module), bytes(path)))
        for dtype, name in (
            (torch.float16, b"flash_fp16"),
            (torch.bfloat16, b"flash_bf16"),
        ):
            fn = ptr()
            _check(dll.cuModuleGetFunction(C.byref(fn), module, name))
            _check(dll.cuFuncSetAttribute(fn, 8, 49152))
            functions[dtype] = fn
    return dll, module, functions


@torch.inference_mode()
def check_support(context, precision):
    """Verify the detector and execute the installed binary before cache lookup or graph capture."""
    from vanillasort.models import detector

    if context.device.type != "cuda" or precision not in ("fp32", "bf16-edges32"):
        raise ValueError("Local FlashAttention requires a CUDA fp32 or bf16-edges32 detector")
    model = context.detector.fn
    layers = getattr(getattr(model, "transformer_encoder", None), "layers", ())
    window = getattr(model, "local_window", -1)
    if (
        not layers
        or getattr(model, "positional_encoding_type", None) != "rotary"
        or window < 0
        or context.config["chunk_len"] <= 2 * window + 256
        or any(
            getattr(layer.self_attn.forward, "__func__", None)
            is not detector.RotarySelfAttention.forward
            or layer.self_attn.head_dim != 64
            for layer in layers
        )
    ):
        raise ValueError("The detector does not use supported 64-dimensional local rotary attention")
    device = context.device
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    _kernel(device)
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    q = torch.zeros((1, 1, 128, 64), device=device, dtype=dtype)
    v = torch.ones_like(q)
    if not torch.equal(attend(q, q, v, window, model.causal), v):
        raise RuntimeError("The local FlashAttention kernel failed its output check")


def attend(q, k, v, window, causal):
    # The FP32 detector uses FP16 only within this attention operation.
    if (
        q.ndim != 4
        or not q.is_cuda
        or q.shape[-1] != 64
        or window < 0
        or q.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or any(
            x.shape != q.shape or x.device != q.device or x.dtype != q.dtype
            for x in (k, v)
        )
    ):
        raise ValueError(
            "Local FlashAttention requires matching CUDA Q/K/V with head dimension 64"
        )
    result_dtype = q.dtype
    dtype = torch.float16 if result_dtype == torch.float32 else result_dtype
    tensors = [x.to(dtype) for x in (q, k, v)]
    q, k, v = [
        x
        if x.stride(-1) == 1
        and x.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in x.stride()[:-1])
        else x.clone(memory_format=torch.contiguous_format)
        for x in tensors
    ]
    batch, heads, length, dim = q.shape
    with torch.cuda.device(q.device):
        dll, _, kernels = _kernel(q.device)
        out = torch.empty((batch, length, heads, dim), dtype=dtype, device=q.device)
        lse = torch.empty((batch, heads, length), dtype=torch.float32, device=q.device)
        strides = (C.c_longlong * 9)(*q.stride()[:3], *k.stride()[:3], *v.stride()[:3])
        args = _Inputs(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            lse.data_ptr(),
            strides,
            batch,
            heads,
            length,
            window,
            0 if causal else window,
        )
        arguments = (C.c_void_p * 1)(C.addressof(args))
        _check(
            dll.cuLaunchKernel(
                kernels[dtype],
                (length + 127) // 128,
                batch,
                heads,
                128,
                1,
                1,
                49152,
                torch.cuda.current_stream(q.device).cuda_stream,
                arguments,
                None,
            )
        )
    return out.transpose(1, 2).to(result_dtype)
