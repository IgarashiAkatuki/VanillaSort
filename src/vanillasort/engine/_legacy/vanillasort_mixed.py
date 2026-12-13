"""VanillaSort with fixed density gates and selectable detector inference precision.

python vanillasort_mixed.py RECORDING_FOLDER NEW_OUTPUT --precision bf16-edges32
"""

import argparse
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import vanillasort_density as density

fx = density.fixed_settings
release = fx.voltage.release
fast = release.preset.fast
MODES = ("fp32", "bf16", "bf16-head32", "bf16-edges32", "bf16-ffn")


class BFloatLinear(torch.nn.Module):
    """Run this feed-forward projection with BF16 autocast on FP32 checkpoint weights."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, features):
        with torch.autocast(
            features.device.type, dtype=torch.bfloat16, cache_enabled=False
        ):
            return self.layer(features)


def check_device(precision, device):
    if precision not in MODES:
        raise ValueError(f"Unknown detector precision {precision}")
    if precision != "fp32":
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise ValueError(
                "Mixed detector inference requires a CUDA device with native BF16."
            )
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("This CUDA device does not support native BF16.")


def configure_model(model, precision):
    """Configure a new detector instance before its first graph capture."""
    if precision in ("bf16-head32", "bf16-edges32"):
        model.head = fast.FloatPredictionHead(model.head).eval()
    if precision == "bf16-edges32":
        if model.frontend_type != "standard":
            raise ValueError(
                "The FP32 frontend mode is validated for the standard convolutional frontend."
            )
        model.frontend = fast.FloatPredictionHead(model.frontend).eval()
    if precision == "bf16-ffn":
        for layer in model.transformer_encoder.layers:
            layer.linear1 = BFloatLinear(layer.linear1).eval()
            layer.linear2 = BFloatLinear(layer.linear2).eval()
    return "exact" if precision in ("fp32", "bf16-ffn") else "bf16"


def observe_model(model, observation):
    def hook(name):
        def record(module, inputs, out):
            observation.setdefault(name, str(out.dtype))

        return record

    first = model.transformer_encoder.layers[0]
    return [
        module.register_forward_hook(hook(name))
        for name, module in (
            ("frontend", model.frontend),
            ("attention_qkv", first.self_attn.qkv),
            ("feedforward", first.linear1),
            ("first_block_output", first),
            ("logits", model.head),
        )
    ]


def _gate_runner(precision, observation, capture):
    def configure_upstream(upstream):
        private = upstream.__globals__["fast"]
        if private is fast:
            raise RuntimeError(
                "The precision policy requires an isolated detector backend."
            )
        original = private._probabilities
        prepared = None
        forward_mode = None

        def probabilities(ctx, signal, coords, outer_mode):
            nonlocal prepared, forward_mode
            if outer_mode != "exact":
                raise RuntimeError("Unexpected outer detector precision.")
            handles = []
            if prepared is not ctx:
                if ctx.detector.graph is not None:
                    raise RuntimeError(
                        "Detector precision must be set before graph capture."
                    )
                prepared = ctx
                model = ctx.detector.fn
                forward_mode = configure_model(model, precision)
                observation["checkpoint_dtypes"] = sorted(
                    {str(p.dtype) for p in model.parameters()}
                )
                handles = observe_model(model, observation)
            try:
                for block in original(ctx, signal, coords, forward_mode):
                    if handles:
                        observation["host_probability"] = str(block.dtype)
                        for handle in handles:
                            handle.remove()
                        handles.clear()
                    yield block
            finally:
                for handle in handles:
                    handle.remove()

        private._probabilities = probabilities
        if capture is not None:
            summarize = private._summarize

            def capture_summary(cache, samples, scores, labels, locations, workers):
                capture.update(
                    samples=samples.copy(),
                    patches=(labels // 10).astype("int32"),
                    scores=scores.copy(),
                )
                return summarize(cache, samples, scores, labels, locations, workers)

            private._summarize = capture_summary

        def report(*args, **kwargs):
            if len(args) == 3 and args[0] == "DETECTOR":
                args = (args[0], args[1], precision + " cover")
            getattr(private, "print", print)(*args, **kwargs)

        return release.preset.clone(upstream, {**upstream.__globals__, "print": report})

    # The pinned density release constructs its gate in a private backend. Install
    # the model policy in that same instance, leaving concurrent callers isolated.
    original = fx.prior.sort_with_gate
    source = inspect.getsource(original)
    target = "private=release.sorting_backend(fraction)"
    if source.count(target) != 1:
        raise RuntimeError("The installed gate adapter changed.")
    source = source.replace(
        target, "private=configure_upstream(release.sorting_backend(fraction))"
    )
    namespace = {**original.__globals__, "configure_upstream": configure_upstream}
    exec(compile(source, "<density gate with detector precision>", "exec"), namespace)
    return namespace[original.__name__]


def sort_recording(
    recording, work_folder, *, precision="fp32", device="cuda", passes=3, capture=None
):
    """Run the density-sorter entry point. Capture optionally receives pre-clustering detector events."""
    check_device(precision, device)
    observation = {}
    settings = SimpleNamespace(**vars(fx))
    settings.prior = SimpleNamespace(
        sort_with_gate=_gate_runner(precision, observation, capture)
    )
    entry = release.preset.clone(
        density.sort_recording, {**vars(density), "fixed_settings": settings}
    )
    result, audit, decisions, ledger, additions = entry(
        recording, work_folder, device=device, passes=passes
    )
    audit["outside_detector_fp32_policy"] = audit.pop("fp32_policy")
    audit["detector_precision"] = {"mode": precision, "observed": observation}
    result.annotate(detector_precision=precision, strict_fp32=(precision == "fp32"))
    return result, audit, decisions, ledger, additions


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, add_help=False, allow_abbrev=False
    )
    parser.add_argument("--precision", choices=MODES, default="fp32")
    args, rest = parser.parse_known_args(argv)
    if "--help" in rest or "-h" in rest:
        print("Detector --precision choices: " + ", ".join(MODES) + " (default fp32)")
    cli = fx.voltage.run_recording_cli

    def run(recording, work_folder, **kwargs):
        return sort_recording(
            recording, work_folder, precision=args.precision, **kwargs
        )

    return release.preset.clone(cli, {**cli.__globals__, "sort_recording": run})(rest)


if __name__ == "__main__":
    main(sys.argv[1:])
