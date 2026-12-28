"""VanillaSort `refactor` (v3, `v16` Blueprint): Clean, Linear, Non-Redundant 4-Stage Architecture.

Built strictly on `v16` so every recall-critical & drift-critical step is preserved 100%, while
removing every genuine redundancy & systems bottleneck:

  Stage 1 (`frontend.py`):
      * Pipelined 1-Reader + N-Thread GIL-Free Numba Motion Estimation (`fast_localize_pipelined`:
        bit-exact `0.0` error vs SciPy, eliminates HDD seek thrashing & Python GIL).
      * Neural Detector (`fp32_ref` + `flash2-packed`) + Physical SNR Gate + Duration-Invariant
        `huidu_mode="auto"` (`HybridHuidu32` on normal/600s; `FastHuidu32Fused` only on ultra-dense OOD).
      * Zero-IPC ThreadPool Local GMM (`gmm_fit_cap=16000`: exact for N <= 16k, strided-fit+exact-predict
        for ultra-dense OOD) + Fragment-Aware Merge + FULL `v16` Drift Tracking (including `discover`
        & `improve_seeds`) + FULL Curation + Smart Delayed `prefetch` + Single-Pass GPU Whitening.
  Stage 2 (`voltage_engine.py`):
      * Exact `v16` 2-Pass Drift-Aware Bump-Bracketing Whitened Voltage Matching.
  Stage 3 (`topology.py`):
      * Single-Profile-Build Structural Cleanup fusing `v16` Stage 6 + NoisePrune + Stage 7a Split/Join
        in 100% identical causal order with ONE profile build instead of TWO (and zero dead Stage 6
        `evidence`/`spike_screen` paths):
        Grid Split -> Coincidences -> Link Pass A (`noise_open`) -> Noise Prune
        -> Refractory/Spatial Split -> Link Pass B (`adaptive`, reusing cached profiles).
  Stage 4 (`scoring.py` + `residual_discover.py`):
      * 4a (`cal1`): Fast Exact GPU Event Scoring (`O(N)` single-pass bucketing + GPU exact Gram
        `eigh` + Pinned H2D + `kthvalue` MAD + caches `cal1_grid_cache` & `pass1_trimmed_frac`).
      * 4b (`residual_discover`): Exact `v16` Residual Weak-Unit Discovery; when new units are added,
        runs `v16`'s exact post-residual `refractory_split + fast_fragments_refine` (skipped 0.0s
        when `added_res == 0`).
      * 4c (`cal2`): Fast Exact GPU Final Event Scoring reusing `cal1_grid_cache` incrementally for
        unchanged units + clean-unit burst-safe trim conservation (`f1 + f2 <= trim_cap`).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch

_HERE = Path(__file__).resolve().parent

from .adapter import select_engine
from vanillasort.engine._legacy import raw_fast
from vanillasort.engine._legacy import refractory_split
from vanillasort.engine._legacy import macro_precision_sort as released
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine.residual_discover import discover_residual_units
from vanillasort.engine.unified_post import fast_fragments_refine, fast_refractory_find
from vanillasort.engine.verbose_logger import VerboseProgress, verbose_session

from vanillasort.engine.frontend import DEFAULT_GMM_FIT_CAP, run_frontend_and_whiten
from vanillasort.engine.scoring import run_joint_event_scoring, select_dirty_pass2_units
from vanillasort.engine.topology import run_unified_topology
from vanillasort.engine.voltage_engine import early_noise_gate, fast_grid_session, run_voltage_matching, whitened_pre_curation

_CPU_COUNT = os.cpu_count() or 4
DEFAULT_CPU_THREADS = min(16, _CPU_COUNT)
DEFAULT_GMM_WORKERS = min(8, max(4, _CPU_COUNT // 2))
DEFAULT_POST_WORKERS = min(16, _CPU_COUNT)


@core.previous._accept_stage_workers
def sort_recording(
    recording,
    work_folder,
    *,
    cpu_threads=DEFAULT_CPU_THREADS,
    gmm_workers=DEFAULT_GMM_WORKERS,
    gmm_seed=core.DEFAULT_GMM_SEED,
    gmm_retry_every=core.DEFAULT_GMM_RETRY_EVERY,
    gmm_n_init=None,
    gmm_fit_cap=DEFAULT_GMM_FIT_CAP,
    precision="fp32",
    detector_attention=core.DEFAULT_DETECTOR_ATTENTION,
    detector_encoder_fp16=False,
    detector_mode="fp32_ref",
    detector_tf32=False,
    detector_batch=4,
    huidu_mode="auto",
    huidu_sdpa16=False,
    device=core.DEFAULT_DEVICE,
    model="default",
    model_path=None,
    passes=2,
    template_recall_z=core.DEFAULT_TEMPLATE_RECALL_Z,
    capture=None,
    schedule=core.DEFAULT_SCHEDULE,
    observe=None,
    reuse_voltage=core.DEFAULT_REUSE_VOLTAGE,
    post_workers=DEFAULT_POST_WORKERS,
    detector_base=None,
    detector_direct=None,
    scorer="small",
    event_policy=None,
    pre_event_policy=None,
    bayes_caps=None,
    conserve_trim_budget=True,
    skip_converged_pass2=True,
    selective_pass2=False,
    scoring_passes=2,
    additional_spikes=True,
    residual_discover=True,
    residual_kwargs=None,
    fragment_aware_merge=True,
    skip_recovery=False,
    tracking_mode="full",
    curation_mode="whitened",
    whiten_before_tracking=False,
    early_prune_noise=False,
    prune_noise=True,
    allow_crowded_polish=True,
    progress=None,
    verbose=False,
    exact_kernels=core.DEFAULT_EXACT_KERNELS,
    overlap_voltage=core.DEFAULT_OVERLAP_VOLTAGE,
    fast_cpu_post=True,
    gpu_post=True,
    **native_options,
):
    """Run the full sorter. Explicit classic options keep the original engine."""
    if scorer not in (None, "trees", "small"):
        raise ValueError("scorer must be None, 'trees', or 'small'")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = core.parallel._worker_count(cpu_threads if post_workers is None else post_workers)
    _auto_work = TemporaryDirectory(prefix="vanillasort_") if work_folder is None else None
    folder = Path(_auto_work.name) if _auto_work is not None else Path(work_folder)
    folder.mkdir(exist_ok=True, parents=True)

    start = perf_counter()
    use_verbose = bool(verbose) or progress == "verbose"
    _eff_progress = False if (progress is None and not use_verbose) else progress
    prog_ctx = (
        verbose_session(score=scorer is not None, dense=False, skip_s6_ev=True)
        if use_verbose
        else core.sort_progress.session(_eff_progress, score=scorer is not None, dense=False)
    )

    from vanillasort.engine._legacy.multichannel_optimizations_20261204 import model_context

    from contextlib import nullcontext as _null_ctx

    with (
        _auto_work if _auto_work is not None else _null_ctx(),
        model_context(model=model, model_path=model_path),
        prog_ctx as display,
        TemporaryDirectory(dir=folder, prefix="refactor_") as tmp,
        threadpool_limits(1),
        fast_grid_session(fast_cpu_post) as template_session,
    ):
        vrep = display if isinstance(display, VerboseProgress) else None
        if vrep is not None:
            tags = (
                f"arch=refactor_v3_v16bp, det={detector_mode}, huidu={huidu_mode}, "
                f"cur={curation_mode}, gmm_cap={gmm_fit_cap}, passes={passes}, "
                f"scorer={scorer}x{scoring_passes}, res={residual_discover}"
            )
            vrep.print_header(
                recording, device=str(device), workers=workers, gmm_workers=gmm_workers, config_tags=tags
            )

        scratch = Path(tmp)
        shared_white = SimpleNamespace(array=None, path=None, meta=None, seconds=0.0)
        split_report = [] if fast_cpu_post else None

        # ------------------------------------------------------------------
        # Stage 1: Motion + Neural Detector/Gate/HuiduRep + Fast Local GMM
        #          + Stage 3 Local Merge + Stage 4 Tracking/Curation + Whiten
        # ------------------------------------------------------------------
        seed, audit, decisions, ledger, added = run_frontend_and_whiten(
            recording,
            folder,
            shared_white=shared_white,
            shared_scratch=scratch,
            stage_workers=core.previous._thread_count(cpu_threads),
            gmm_workers=gmm_workers,
            gmm_seed=gmm_seed,
            gmm_retry_every=gmm_retry_every,
            gmm_n_init=gmm_n_init,
            gmm_fit_cap=gmm_fit_cap,
            precision=precision,
            detector_attention=detector_attention,
            detector_encoder_fp16=detector_encoder_fp16,
            detector_mode=detector_mode,
            detector_tf32=detector_tf32,
            detector_batch=detector_batch,
            detector_base=detector_base,
            detector_direct=detector_direct,
            huidu_mode=huidu_mode,
            huidu_sdpa16=huidu_sdpa16,
            exact_kernels=exact_kernels,
            overlap_voltage=overlap_voltage,
            device=device,
            capture=capture,
            schedule=schedule,
            observe=observe,
            reuse_voltage=reuse_voltage,
            gpu_post=gpu_post,
            fragment_aware_merge=fragment_aware_merge,
            skip_recovery=skip_recovery,
            tracking_mode=tracking_mode,
            curation_mode=curation_mode,
            whiten_before_tracking=whiten_before_tracking,
            defer_stage5=True,
            **native_options,
        )

        white = shared_white.array
        white_ar1 = float((shared_white.meta or {}).get("ar1", 0.0))
        motion_estimates = audit.get("motion")
        prune_z = 2.65 if white_ar1 == 0.0 else 2.25

        try:
            current = seed
            surviving_unfit_ids = None

            # ------------------------------------------------------------------
            # Stage 2a: Tier-1 Whitened Pre-Curation (when `curation_mode == "whitened"`)
            #   Replaces legacy un-whitened Stage-1 curation (0 extra raw HDD reads,
            #   0 RAM copies, <0.5s): drops ONLY unambiguous wingless pure-noise
            #   `fit_fraction == 0` drift seeds BEFORE Stage 2 while preserving 100%
            #   of winged real weak/overlapped neurons.
            # ------------------------------------------------------------------
            if curation_mode == "whitened" and white is not None and len(current.unit_ids):
                current, wcur_audit, surviving_unfit_ids = whitened_pre_curation(
                    white, recording, current,
                    workers=workers, motion_estimates=motion_estimates,
                    prune_z=prune_z,
                )
                audit["whitened_pre_curation"] = wcur_audit
            elif early_prune_noise and white is not None and len(current.unit_ids):
                current, early_prune_audit = early_noise_gate(
                    white, recording, current,
                    workers=workers, motion_estimates=motion_estimates,
                    prune_z=prune_z,
                )
                audit["early_noise_prune"] = early_prune_audit

            # ------------------------------------------------------------------
            # Stage 2b: Unified Drift-Aware Whitened Voltage Matching
            # ------------------------------------------------------------------
            if white is not None and len(current.unit_ids):
                current, s2_audit = run_voltage_matching(
                    white, recording, current,
                    passes=passes, template_recall_z=template_recall_z,
                    additional_spikes=additional_spikes,
                    workers=workers, device=device, gpu_post=gpu_post,
                    motion_estimates=motion_estimates,
                    on_stage=core.sort_progress.stage,
                )
                audit["voltage_refinement"] = dict(
                    seconds=float(shared_white.seconds) + float(s2_audit["seconds"]),
                    matching_seconds=float(s2_audit["seconds"]),
                    passes=s2_audit["passes"],
                    pass_history=s2_audit["pass_history"],
                )

            # ------------------------------------------------------------------
            # Stage 3: Single-Pass Unified Topological Cleanup (ONCE!)
            #   Grid Split -> Coincidences -> Single-Profile Pass A (noise_open)
            #   -> Noise Gate (+ unfitted wingless sweep) -> Refractory/Spatial Split
            #   -> Pass B (adaptive, reusing cached profiles)
            # ------------------------------------------------------------------
            if white is not None and len(current.unit_ids):
                current, topo_audit = run_unified_topology(
                    white, recording, current, scratch,
                    workers=workers, device=device, gpu_post=gpu_post,
                    prune_noise=prune_noise, prune_z=prune_z,
                    unfitted_drift_ids=surviving_unfit_ids,
                    allow_crowded_polish=allow_crowded_polish,
                    motion_estimates=motion_estimates,
                    split_report=split_report,
                    on_stage=core.sort_progress.stage,
                )
                audit["unified_topology"] = topo_audit
                audit["noise_unit_prune"] = topo_audit.get("prune", {})

            # ------------------------------------------------------------------
            # Stage 4a: Pre-Residual Event Calibration (screen_only, ZERO splits/joins)
            #   Scrubs FP spikes & restores missed spikes of known units so residual
            #   peeling in Stage 4b is razor-sharp. Returns per-unit trimmed/delta
            #   fractions and `cal1_grid_cache` for incremental selective Pass 2.
            # ------------------------------------------------------------------
            cal1_audit = None
            pass1_trimmed_frac = None
            pass1_delta_frac = {}
            cal1_grid_cache = None
            cal1_change_frac = 1.0
            if scorer is not None and int(scoring_passes) >= 2 and white is not None and len(current.unit_ids):
                n_sp_before = max(1, len(current.to_spike_vector()))
                current, cal1_audit, cal1_grid_cache = run_joint_event_scoring(
                    recording, current, white,
                    workers=workers, architecture=scorer,
                    device=device, gpu_post=gpu_post,
                    event_policy=pre_event_policy if pre_event_policy is not None else event_policy,
                    bayes_caps=bayes_caps if pre_event_policy is None else None,
                    motion_estimates=motion_estimates,
                    return_grid_cache=True,
                    on_stage=core.sort_progress.stage,
                )
                pass1_trimmed_frac = cal1_audit.pop("unit_trimmed_frac", {})
                pass1_delta_frac = cal1_audit.pop("unit_delta_frac", {})
                cal1_change_frac = (cal1_audit.get("added", 0) + cal1_audit.get("removed", 0)) / n_sp_before

            # ------------------------------------------------------------------
            # Stage 4b: Residual Weak-Unit Discovery
            #   32ch skirt + dh/dt peeling + decoy FDR + motion-warped C2 scan
            # ------------------------------------------------------------------
            added_res = 0
            new_res_ids = []
            stage4b_touched_ids = set()
            combined_delta_frac = dict(pass1_delta_frac)
            if residual_discover and white is not None and len(current.unit_ids):
                core.sort_progress.stage("Residual discovery", "peeling & weak-unit discovery")
                pre_res_counts = {u: len(current.get_unit_spike_train(u)) for u in current.unit_ids}
                prev_unit_ids = set(pre_res_counts)
                res_ar_mult = 0.80 if white_ar1 == 0.0 else 0.0
                current, res_audit = discover_residual_units(
                    white, recording, current,
                    workers=workers, device=device, ar_rho_mult=res_ar_mult,
                    motion_estimates=motion_estimates,
                    **(residual_kwargs or {}),
                )
                audit["residual_discover"] = res_audit
                added_res = int(res_audit.get("added_units", 0))
                if added_res > 0:
                    # Exact v16 Stage 7b post-residual structural cleanup (skipped 0.0s if added_res == 0)
                    t_post_res = perf_counter()
                    offers_r, win_r = fast_refractory_find(
                        white, recording, current, workers=workers, spatial=True
                    )
                    current, r_splits = refractory_split.apply(current, offers_r, "balanced")
                    t_r_sp = perf_counter() - t_post_res
                    t_r_j0 = perf_counter()
                    current, r_edges, r_counts = fast_fragments_refine(
                        white, recording, current, workers=workers
                    )
                    t_r_jn = perf_counter() - t_r_j0
                    audit["residual_discover"]["post_topology"] = dict(
                        splits=len(r_splits),
                        joins=len(r_edges),
                        split_seconds=t_r_sp,
                        join_seconds=t_r_jn,
                        seconds=t_r_sp + t_r_jn,
                    )
                    cur_id_set = set(current.unit_ids)
                    new_res_ids = [u for u in current.unit_ids if u not in prev_unit_ids]
                    for u in current.unit_ids:
                        if u in prev_unit_ids:
                            old_n = pre_res_counts[u]
                            new_n = len(current.get_unit_spike_train(u))
                            if new_n != old_n:
                                diff_n = abs(new_n - old_n)
                                combined_delta_frac[u] = (
                                    combined_delta_frac.get(u, 0.0)
                                    + diff_n / max(1, old_n)
                                )
                                if diff_n >= max(5, int(0.01 * old_n)):
                                    stage4b_touched_ids.add(u)
                        else:
                            combined_delta_frac[u] = 1.0

            # ------------------------------------------------------------------
            # Stage 5: Final Selective Joint Calibrated Event Scoring (screen_only)
            #   Reuses `cal1_grid_cache` for unchanged units and runs GPU projection
            #   + `_find_voltage` + `_describe` + `small_scorer` ONLY on dirty units
            #   (newly discovered residual units, their spatial neighbors, Stage 4b
            #   touched units, and units whose Pass-1 train changed >= 2.5%), while
            #   subtracting ALL known units for an exact residual!
            # ------------------------------------------------------------------
            need_pass2 = (
                scorer is not None
                and int(scoring_passes) >= 1
                and white is not None
                and len(current.unit_ids) > 0
                and not (
                    skip_converged_pass2
                    and cal1_audit is not None
                    and added_res == 0
                    and cal1_change_frac < 0.015
                )
            )
            try:
                if need_pass2:
                    dirty_ids = None
                    if selective_pass2 and cal1_audit is not None and cal1_grid_cache is not None:
                        dirty_ids = select_dirty_pass2_units(
                            white, recording, current, cal1_grid_cache,
                            new_res_ids, combined_delta_frac,
                            extra_dirty_ids=stage4b_touched_ids,
                        )
                    if dirty_ids is None or len(dirty_ids) > 0:
                        current, cal2_audit = run_joint_event_scoring(
                            recording, current, white,
                            workers=workers, architecture=scorer,
                            device=device, gpu_post=gpu_post,
                            event_policy=event_policy,
                            bayes_caps=bayes_caps,
                            prior_trimmed_frac=pass1_trimmed_frac if conserve_trim_budget else None,
                            motion_estimates=motion_estimates,
                            prev_grid_cache=cal1_grid_cache,
                            unit_delta_frac=combined_delta_frac,
                            active_unit_ids=dirty_ids,
                            on_stage=core.sort_progress.stage,
                        )
                        cal2_audit.pop("unit_trimmed_frac", None)
                        cal2_audit.pop("unit_delta_frac", None)
                    else:
                        cal2_audit = dict(
                            architecture=scorer, post_workers=workers, screen_only=True,
                            splits=[], joins=[], added=0, removed=0,
                            active_units=0, total_units=len(current.unit_ids),
                            grid_rebuilt_units=0, grid_seconds=0.0, block_seconds=0.0,
                            context_seconds=0.0, screen_seconds=0.0, wall_seconds=0.0,
                            skipped_all_clean=True,
                        )
                    if cal1_audit is not None:
                        audit["calibrated_post"] = {
                            **cal1_audit,
                            "wall_seconds": float(cal1_audit["wall_seconds"]) + float(cal2_audit["wall_seconds"]),
                            "pass1_wall_seconds": float(cal1_audit["wall_seconds"]),
                            "pass2_wall_seconds": float(cal2_audit["wall_seconds"]),
                            "pass2_active_units": int(cal2_audit.get("active_units", len(current.unit_ids))),
                            "pass2_total_units": int(cal2_audit.get("total_units", len(current.unit_ids))),
                            "pass2_grid_rebuilt_units": int(cal2_audit.get("grid_rebuilt_units", 0)),
                        }
                        audit["calibrated_post_extra"] = [cal2_audit]
                    else:
                        audit["calibrated_post"] = cal2_audit
                        audit["calibrated_post_extra"] = []
                elif cal1_audit is not None:
                    audit["calibrated_post"] = cal1_audit
                    audit["calibrated_post_extra"] = []
            finally:
                cal1_grid_cache = None

            result = current
        finally:
            if isinstance(white, np.memmap):
                white._mmap.close()
            shared_white.array = None

        if vrep is not None:
            audit["end_to_end_seconds"] = perf_counter() - start
            vrep.log_final_summary(
                audit, result, recording.get_num_samples() / float(recording.get_sampling_frequency())
            )

    if template_session is not None:
        audit["cpu_waveform_post"] = dict(**template_session.stats, split_residuals=split_report)
    audit["end_to_end_seconds"] = perf_counter() - start
    return result, audit, decisions, ledger, added


# Keep the original argument list (including stage_workers) on the public
# function, and a direct, non-dispatching entry for classic-only controls.
_sort_classic = sort_recording
sort_recording = select_engine(_sort_classic)


def main(argv=None):
    import spikeinterface as si

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=DEFAULT_CPU_THREADS)
    parser.add_argument("--gmm-workers", type=int, default=DEFAULT_GMM_WORKERS)
    parser.add_argument("--post-workers", type=int, default=DEFAULT_POST_WORKERS)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--scoring-passes", type=int, default=2)
    parser.add_argument("--gmm-fit-cap", type=int, default=DEFAULT_GMM_FIT_CAP)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scorer", choices=("small", "trees", "none"), default="small")
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as scratch:
        out, audit, *_ = sort_recording(
            si.load(args.recording),
            scratch,
            cpu_threads=args.cpu_threads,
            gmm_workers=args.gmm_workers,
            post_workers=args.post_workers,
            passes=args.passes,
            scoring_passes=args.scoring_passes,
            gmm_fit_cap=args.gmm_fit_cap,
            device=args.device,
            scorer=None if args.scorer == "none" else args.scorer,
            verbose=args.verbose,
        )
        out.save(folder=args.output / "sorting", format="numpy_folder")


if __name__ == "__main__":
    main()
