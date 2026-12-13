"""Clean, low-spam, metric-rich verbose progress logger with live tqdm bar for VanillaSort v13.

Subclasses `sort_progress.SortingProgress` so upstream `native_message(...)`
calls (`DETECTOR i/N`, `GMM j/M`, `START_BLIND_MOTION`, `START_DRIFT_TRACKING`,
etc.) are intercepted automatically with ZERO upstream file modifications.

- In an interactive console (`isatty()`): displays a live, 1-second-heartbeat
  `tqdm` visual progress bar at the bottom while printing permanent stage
  summaries cleanly above it via `tqdm.write(...)`.
- In redirected / non-TTY log files: prints compact newline-delimited milestone
  lines with an inline ASCII bar (`[████████░░░░░░░░░░░░]`) every 10% or 15s.
"""
from __future__ import annotations

from contextlib import contextmanager
from math import ceil
from shutil import get_terminal_size
import sys
from threading import Event, RLock, Thread
from time import monotonic

import numpy as np
import psutil
import torch
from tqdm import tqdm

from vanillasort.engine._legacy import sort_progress


def _fmt_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def _ascii_bar(pct: float, width: int = 20) -> str:
    filled = int(round(width * max(0.0, min(100.0, pct)) / 100.0))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _ram_vram_tag() -> str:
    avail_gb = psutil.virtual_memory().available / 1e9
    if torch.cuda.is_available():
        try:
            free_b, tot_b = torch.cuda.mem_get_info()
            used_gb = (tot_b - free_b) / 1e9
            return f"RAM {avail_gb:.1f}G | VRAM {used_gb:.1f}/{tot_b/1e9:.1f}G"
        except Exception:
            pass
    return f"RAM {avail_gb:.1f}G"


class VerboseProgress(sort_progress.SortingProgress):
    """Structured logger with live tqdm visual progress bar in interactive consoles."""

    def __init__(
        self,
        *,
        score: bool = True,
        dense: bool = False,
        skip_s6_ev: bool = True,
        stream=None,
        milestone_interval_s: float = 15.0,
        force_bar: bool | None = None,
    ):
        self.weights = {
            "Prepare": 6,
            "Detector + GMM": 64,
            "Merge / drift": 15,
            "Template correction": 6,
            "Cluster postprocessing": 3,
        }
        if dense:
            self.weights["Dense recovery (if eligible)"] = 35
        if score:
            self.weights["Event scoring"] = 6
        self.names = list(self.weights)
        self.index = 0
        self.percent = 0.0
        self.detail = ""
        self.counts = {}
        self.stream = stream or sys.stdout
        self.terminal = bool(force_bar) if force_bar is not None else bool(getattr(self.stream, "isatty", lambda: False)())
        self.started = self.stage_started = self.last_draw = monotonic()
        self.estimated_total = None
        self.estimate_percent = 0.0
        self.lock = RLock()
        self.stop = Event()
        self.heartbeat = None
        self.bar = None
        self._milestone_interval_s = float(milestone_interval_s)
        self._last_det_bucket = -1
        self._last_subdetail = ""
        self._motion_active = None
        self._skip_s6_ev = bool(skip_s6_ev)
        self._cached_vram = ""

    def _emit(self, line: str):
        if self.bar is not None:
            self.bar.write(line, file=self.stream)
        else:
            print(line, file=self.stream, flush=True)

    def _ts(self) -> str:
        return f"[{_fmt_time(monotonic() - self.started)}]"

    def _start_bar_if_tty(self):
        if self.terminal and self.bar is None:
            self.bar = tqdm(
                total=100.0,
                file=self.stream,
                ascii=False,
                leave=True,
                dynamic_ncols=True,
                bar_format="{percentage:5.1f}%|{bar:24}| {desc}",
            )
            self.heartbeat = Thread(target=self._tick, name="VanillaSort-progress", daemon=True)
            self.heartbeat.start()

    def _update_vram_cache(self):
        if torch.cuda.is_available():
            try:
                free_b, tot_b = torch.cuda.mem_get_info()
                used_gb = (tot_b - free_b) / 1e9
                self._cached_vram = f" | VRAM {used_gb:.1f}/{tot_b/1e9:.1f}G"
            except Exception:
                pass

    def _mem_tag(self, *, query_cuda: bool = False) -> str:
        avail_gb = psutil.virtual_memory().available / 1e9
        if query_cuda:
            self._update_vram_cache()
        return f"RAM {avail_gb:.1f}G{self._cached_vram}"

    def _tick(self):
        while not self.stop.wait(1.0):
            with self.lock:
                if self.bar is not None:
                    self._refresh_bar(query_cuda=False)

    def _refresh_bar(self, *, query_cuda: bool = False):
        now = monotonic()
        elapsed = now - self.started
        stage_t = now - self.stage_started
        total = elapsed if self.percent >= 100.0 else self.estimated_total
        known = total is not None and total >= elapsed
        eta = _fmt_time(ceil(total - elapsed)) if known else "--:--"
        detail = f" ({self.detail})" if self.detail else ""
        step = f"[{self.index+1}/{len(self.names)}] {self.names[self.index]}{detail}"
        desc = f"{step} | elap {_fmt_time(elapsed)} | stg {_fmt_time(stage_t)} | ETA {eta} | {self._mem_tag(query_cuda=query_cuda)}"
        width = get_terminal_size((120, 24)).columns
        max_desc = max(30, width - 35)
        if len(desc) > max_desc:
            desc = desc[: max_desc - 1] + "~"
        self.bar.n = round(self.percent, 1)
        self.bar.set_description_str(desc, refresh=True)
        self.last_draw = now

    def print_header(self, recording, *, device: str, workers: int, gmm_workers: int, config_tags: str):
        n_ch = recording.get_num_channels()
        n_s = recording.get_num_samples()
        fs = float(recording.get_sampling_frequency())
        dur = n_s / fs
        coords = recording.get_channel_locations()
        if len(coords) > 1:
            from scipy.spatial.distance import cdist
            d = cdist(coords, coords)
            np.fill_diagonal(d, np.inf)
            pitch = float(np.median(d.min(axis=1)))
        else:
            pitch = 0.0
        gpu_name = torch.cuda.get_device_name(0) if (device != "cpu" and torch.cuda.is_available()) else "CPU"
        vm = psutil.virtual_memory()
        self._label = "VanillaSort refactor" if "refactor" in config_tags else "VanillaSort v16"
        self._emit("=" * 92)
        self._emit(
            f"[{self._label}] Recording: {n_ch} ch x {dur:.1f}s @ {fs/1000:.1f} kHz "
            f"(pitch={pitch:.1f} um, raw_f32={n_s*n_ch*4/1e9:.2f} GB)"
        )
        self._emit(
            f"[{self._label}] Hardware : {gpu_name} | CPU threads={workers}, GMM workers={gmm_workers} | "
            f"RAM {vm.available/1e9:.1f}/{vm.total/1e9:.1f} GB avail"
        )
        self._emit(f"[{self._label}] Config   : {config_tags}")
        self._emit("=" * 92)
        self._start_bar_if_tty()

    def start(self):
        self._start_bar_if_tty()

    def draw(self, outcome=None):
        self.last_draw = monotonic()
        elapsed = self.last_draw - self.started
        stage_t = self.last_draw - self.stage_started
        total = elapsed if self.percent >= 100.0 else self.estimated_total
        known = total is not None and total >= elapsed and (outcome is None or self.percent >= 100.0)
        eta = _fmt_time(ceil(total - elapsed)) if known else "--:--"
        detail = f" | {self.detail}" if self.detail else ""
        if outcome:
            self._emit(f"{self._ts()} {outcome} (elapsed {_fmt_time(elapsed)})")
            return
        if self.bar is not None:
            self._refresh_bar(query_cuda=True)
        else:
            self._emit(
                f"{self._ts()} {_ascii_bar(self.percent)} {self.percent:5.1f}% | "
                f"[{self.index+1}/{len(self.names)}] {self.names[self.index]}{detail} | "
                f"stg {_fmt_time(stage_t)} | ETA {eta} | {self._mem_tag(query_cuda=True)}"
            )

    def stage(self, name, detail="", fraction=0, *, counted=False, last=False):
        if name not in self.weights:
            return
        index = self.names.index(name)
        with self.lock:
            if index < self.index:
                return
            changed = index != self.index
            now = monotonic()
            if name == "Merge / drift":
                fraction = max(fraction, sort_progress._MERGE_FRACTIONS.get(detail, 0.0))
            if changed:
                prior = self.names[self.index]
                dur = now - self.stage_started
                self._emit(
                    f"{self._ts()} [Done {self.index+1}/{len(self.names)}] {prior} ({dur:.1f}s) "
                    f"--> Step {index+1}/{len(self.names)}: {name}"
                )
                self.stage_started = now
                self._last_subdetail = ""
            self.index, self.detail = index, detail
            completed = sum(self.weights[n] for n in self.names[:index])
            completed += self.weights[name] * min(1.0, max(0.0, float(fraction)))
            self.percent = max(self.percent, min(99.9, 100.0 * completed / sum(self.weights.values())))
            if self.percent >= 4.0 and self.percent - self.estimate_percent >= 0.5:
                self.estimated_total = (now - self.started) * 100.0 / self.percent
                self.estimate_percent = self.percent

            if self.bar is not None:
                if changed or last or (now - self.last_draw >= 0.25):
                    self._refresh_bar(query_cuda=True)
                if not counted and not changed and detail and detail != self._last_subdetail:
                    if not (
                        detail.startswith("DETECTOR")
                        or (name == "Cluster postprocessing" and self._skip_s6_ev and detail in ("evidence", "spike_screen"))
                    ):
                        self._last_subdetail = detail
                        self._emit(f"{self._ts()}   -> {name}: {detail}")
                return

            if counted:
                det = self.counts.get("DETECTOR")
                bucket = int(10 * det[0] // max(1, det[1])) if det else -1
                should_emit = (
                    changed
                    or last
                    or (bucket > self._last_det_bucket)
                    or (now - self.last_draw >= self._milestone_interval_s)
                )
                if should_emit:
                    self._last_det_bucket = max(self._last_det_bucket, bucket)
                    self.draw()
            else:
                if changed or (
                    detail
                    and detail != self._last_subdetail
                    and not detail.startswith("DETECTOR")
                    and not (name == "Cluster postprocessing" and self._skip_s6_ev and detail in ("evidence", "spike_screen"))
                ):
                    self._last_subdetail = detail
                    if not changed:
                        self._emit(f"{self._ts()}   -> {name}: {detail}")

    def message(self, kind, value):
        if kind == "BLIND_MOTION_ACTIVE":
            val = value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value
            self._motion_active = val
            self._emit(f"{self._ts()}   -> Blind motion check: active={val}")
            self.stage("Prepare", "building filtered cache", 0.5)
            return
        if kind == "START_BLIND_MOTION":
            self.stage("Prepare", "blind motion estimation", 0.05)
            return
        super().message(kind, value)

    def log_note(self, msg: str):
        with self.lock:
            self._emit(f"{self._ts()}   {msg}")

    def log_core_summary(self, audit: dict, seed, *, whiten_s: float | None = None):
        sp = audit.get("speed", {})
        par = audit.get("stage_parallelism", {})
        vr = audit.get("voltage_refinement", {})
        vr_hist = vr.get("history", [])
        rec_info = vr_hist[-1].get("recall_postprocessing", {}) if vr_hist else {}
        wh_meta = vr.get("whitening", {})
        w_sec = float(whiten_s) if whiten_s is not None else float(wh_meta.get("seconds", rec_info.get("whiten_seconds", 0.0)))
        n_u = len(seed.unit_ids)
        n_sp = len(seed.to_spike_vector())
        cb = sp.get("cache_build_seconds")
        cb_s = float(sum(cb)) if isinstance(cb, (list, tuple)) else float(cb or 0.0)
        self.log_note(
            f"[Stages 0-4] est={audit.get('estimate_seconds', 0):.1f}s | cache={cb_s:.1f}s "
            f"(ram={sp.get('cache_in_ram')}) | det={sp.get('detection_seconds', 0):.1f}s | "
            f"embed={sp.get('embedding_and_submit_seconds', 0):.1f}s | "
            f"merge+rec={sp.get('template_summary_seconds', 0)+sp.get('verified_merge_seconds', 0)+sp.get('recovery_seconds', 0):.1f}s | "
            f"track={audit.get('tracking_seconds', 0):.1f}s (fit={par.get('fit_continuous_seconds', 0):.1f}s)"
        )
        self.log_note(
            f"[Stage 5]    voltage_refine={vr.get('seconds', 0):.2f}s "
            f"(whiten={w_sec:.2f}s, "
            f"inplace={wh_meta.get('inplace')}, backing={audit.get('voltage_reuse', {}).get('backing')}) "
            f"| seed_units={n_u}, spikes={n_sp:,}"
        )

    def log_stage6_summary(self, details: dict, result, *, skip_ev: bool):
        sec = details.get("seconds", {})
        n_splits = len(details.get("split", {}).get("initial_splits", [])) if isinstance(details.get("split"), dict) else 0
        n_joins = len(details.get("fragment_joins", [])) if isinstance(details.get("fragment_joins"), list) else 0
        ev_str = "skipped" if skip_ev else f"{sec.get('evidence', 0):.2f}s"
        self.log_note(
            f"[Stage 6]    macro_post={sum(sec.values()):.2f}s "
            f"(split={sec.get('split', 0):.2f}s [{n_splits}], coinc={sec.get('coincidences', 0):.2f}s, "
            f"joins={sec.get('joins', 0):.2f}s [{n_joins}], ev={ev_str}) "
            f"| units={len(result.unit_ids)}, spikes={len(result.to_spike_vector()):,}"
        )

    def log_cal_summary(self, label: str, cal_audit: dict, result):
        mode = "light/screen_only" if cal_audit.get("screen_only") else "full"
        self.log_note(
            f"[{label:10s}] wall={cal_audit.get('wall_seconds', 0):.2f}s ({mode}: "
            f"split={cal_audit.get('split_seconds', 0):.2f}s, join={cal_audit.get('join_seconds', 0):.2f}s, "
            f"grid={cal_audit.get('grid_seconds', 0):.2f}s, blk={cal_audit.get('block_seconds', 0):.2f}s, "
            f"scr={cal_audit.get('screen_seconds', 0):.2f}s) | "
            f"+{cal_audit.get('added', 0):,} / -{cal_audit.get('removed', 0):,} spikes | "
            f"units={len(result.unit_ids)}, spikes={len(result.to_spike_vector()):,}"
        )

    def log_residual_summary(self, rd_audit: dict, result):
        self.log_note(
            f"[Stage 7.25] residual_discover={rd_audit.get('seconds', 0):.2f}s "
            f"(A={rd_audit.get('phase_a_s', 0):.2f}s, B={rd_audit.get('phase_b_s', 0):.2f}s, "
            f"C1={rd_audit.get('phase_c1_s', 0):.2f}s, C2={rd_audit.get('phase_c2_s', 0):.2f}s) | "
            f"validated={rd_audit.get('validated', 0)}, added_units={rd_audit.get('added_units', 0)} "
            f"(+{rd_audit.get('added_spikes', 0):,} spikes) | units={len(result.unit_ids)}"
        )

    def log_final_summary(self, audit: dict, result, rec_dur_s: float):
        tot = float(audit.get("end_to_end_seconds", monotonic() - self.started))
        sp = audit.get("speed", {})
        is_ref = "unified_topology" in audit or bool((audit.get("pipeline_speed") or {}).get("refactor_20261212"))
        label = getattr(self, "_label", "VanillaSort refactor" if is_ref else "VanillaSort v16")
        vr_s = float((audit.get("voltage_refinement") or {}).get("seconds") or 0.0)
        ep_s = float((audit.get("early_noise_prune") or {}).get("seconds") or 0.0)
        topo_s = float((audit.get("unified_topology") or {}).get("wall_seconds") or 0.0)
        s6_s = float(sum((audit.get("macro_precision") or {}).get("seconds", {}).values()))
        s7_s = float((audit.get("calibrated_post") or {}).get("wall_seconds") or 0.0)
        rd_s = float((audit.get("residual_discover") or {}).get("seconds") or 0.0)
        post_tot = ep_s + vr_s + s6_s + topo_s + s7_s + rd_s
        det_gmm = float(sp.get("neighborhood_wall_seconds", 0.0))
        track = float(audit.get("tracking_seconds", 0.0))
        rt_factor = rec_dur_s / max(tot, 1e-6)
        n_u = len(result.unit_ids)
        n_sp = len(result.to_spike_vector())
        with self.lock:
            self.percent = 100.0
            if self.bar is not None:
                self._refresh_bar()
        self._emit("-" * 92)
        self._emit(
            f"[{label} DONE] Wall={tot:.2f}s ({_fmt_time(tot)}, {rt_factor:.2f}x realtime for {rec_dur_s:.0f}s) "
            f"| Final: {n_u} units, {n_sp:,} spikes"
        )
        if is_ref:
            self._emit(
                f"  Breakdown: Det+GMM={det_gmm:.1f}s ({100*det_gmm/max(tot,1e-6):.1f}%) | "
                f"Track={track:.1f}s ({100*track/max(tot,1e-6):.1f}%) | "
                f"Post(S2-5)={post_tot:.1f}s ({100*post_tot/max(tot,1e-6):.1f}%: "
                f"S2={vr_s:.1f}s, Topo={topo_s:.1f}s, Score={s7_s:.1f}s, Res={rd_s:.1f}s)"
            )
        else:
            self._emit(
                f"  Breakdown: Det+GMM={det_gmm:.1f}s ({100*det_gmm/max(tot,1e-6):.1f}%) | "
                f"Track={track:.1f}s ({100*track/max(tot,1e-6):.1f}%) | "
                f"Post(S5-7.5)={post_tot:.1f}s ({100*post_tot/max(tot,1e-6):.1f}%: "
                f"S5={vr_s:.1f}s, S6={s6_s:.1f}s, S7={s7_s:.1f}s, Res={rd_s:.1f}s)"
            )
        self._emit("=" * 92)

    def close(self, success):
        self.stop.set()
        if self.heartbeat is not None:
            self.heartbeat.join(timeout=2.0)
            self.heartbeat = None
        if self.bar is not None:
            if success:
                self.percent = 100.0
                self._refresh_bar()
            self.bar.close()
            self.bar = None
        if not success:
            self._emit(f"{self._ts()} [ABORTED] Stopped during {self.names[self.index]}")


@contextmanager
def verbose_session(
    *,
    score: bool = True,
    dense: bool = False,
    skip_s6_ev: bool = True,
    stream=None,
    milestone_interval_s: float = 15.0,
    force_bar: bool | None = None,
):
    """Bind a VerboseProgress instance directly to upstream `sort_progress._current`."""
    reporter = VerboseProgress(
        score=score,
        dense=dense,
        skip_s6_ev=skip_s6_ev,
        stream=stream,
        milestone_interval_s=milestone_interval_s,
        force_bar=force_bar,
    )
    token = sort_progress._current.set(reporter)
    try:
        yield reporter
    except BaseException:
        reporter.close(False)
        raise
    else:
        reporter.close(True)
    finally:
        sort_progress._current.reset(token)
