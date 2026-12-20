from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from statistics import fmean
from threading import Lock
from typing import Literal

from jetpytools import CustomValueError
from vsmasktools import MaskLike
from vstools import VSObject, get_prop, vs

from .descale import (
    BorderCrop,
    MetricMode,
    _build_scoring_pipeline,
    _build_scxvid_proxy,
    _extract_frame_scores,
    _gather_scene_scores,
    _get_scene_boundaries,
    _normalize_scoring_options,
    _pick_winner,
    _ScoringPipeline,
    _validate_nonneg_float,
)
from .targets import RescaleTarget, _validate_targets

__all__ = ["test_descale_error"]

type SceneStatsMode = bool | Literal["local", "full", "off"]

_SCENE_CACHE_SIZE = 64


@contextmanager
def _iter_frames(clip: vs.VideoNode, prefetch: int) -> Generator[Iterator[vs.VideoFrame]]:
    frames = clip.frames(prefetch=prefetch, backlog=prefetch * 2, close=True)
    try:
        yield frames
    finally:
        if isinstance(frames, Generator):
            frames.close()


def _slice_indices(clip: vs.VideoNode, indices: Sequence[int]) -> vs.VideoNode:
    """Build a C-only subclip from sorted frame `indices` by splicing contiguous runs."""
    runs: list[vs.VideoNode] = []
    run_start = prev = indices[0]
    for idx in indices[1:]:
        if idx != prev + 1:
            runs.append(clip[run_start : prev + 1])
            run_start = idx
        prev = idx
    runs.append(clip[run_start : prev + 1])
    return runs[0] if len(runs) == 1 else vs.core.std.Splice(runs)


@dataclass(frozen=True, slots=True)
class _SceneStats:
    start: int
    stop: int
    clamped: bool
    means: tuple[float, ...]
    peaks: tuple[float, ...]


class _FullSceneLookup:
    def __init__(self, scenes: Sequence[tuple[int, int]], scene_scores: Sequence[Sequence[tuple[float, float]]]) -> None:
        self._starts = [start for start, _ in scenes]
        self._stats = [
            _SceneStats(
                start=start,
                stop=stop,
                clamped=False,
                means=tuple(mean for mean, _ in scores),
                peaks=tuple(peak for _, peak in scores),
            )
            for (start, stop), scores in zip(scenes, scene_scores, strict=True)
        ]

    def get_scene(self, n: int) -> _SceneStats:
        return self._stats[bisect_right(self._starts, n) - 1]


class _LocalSceneTracker(VSObject):
    def __init__(
        self,
        pipeline: _ScoringPipeline,
        proxy_base: vs.VideoNode | None,
        max_scene_window: int,
        fixed_boundaries: list[int] | None,
    ) -> None:
        self._carrier = pipeline.carrier
        self._proxy_base = proxy_base
        self._score_props = pipeline.score_props
        self._sobel_props = pipeline.sobel_props
        self._num_frames = pipeline.source.num_frames
        self._max_scene_window = max_scene_window
        self._fixed_boundaries = fixed_boundaries
        self._lock = Lock()
        self._active_scans = 0

        self._cut_flags: dict[int, bool] = {}
        self._frame_scores: dict[int, tuple[float, ...]] = {}
        self._scenes: deque[_SceneStats] = deque(maxlen=_SCENE_CACHE_SIZE)

    def get_scene(self, n: int, frame_scores: tuple[float, ...]) -> tuple[_SceneStats | None, str | None]:
        with self._lock:
            self._frame_scores.setdefault(n, frame_scores)
            if (cached := self._lookup_cached_locked(n)) is not None:
                return cached, None
            max_scans = max(0, vs.core.num_threads - 1)
            if self._active_scans >= max_scans:
                if vs.core.num_threads <= 1:
                    return None, "Scene stats disabled (core.num_threads <= 1; use scene_stats='full')"
                return None, "Scene stats skipped (worker pool busy)"
            self._active_scans += 1
            active_scans = self._active_scans

        try:
            if self._fixed_boundaries is not None:
                start, stop, clamped = self._resolve_fixed_bounds(n)
            else:
                start, stop, clamped = self._resolve_scxvid_bounds(n, active_scans)

            return self._score_scene(start, stop, clamped, active_scans), None
        finally:
            with self._lock:
                self._active_scans -= 1

    def _lookup_cached_locked(self, n: int) -> _SceneStats | None:
        for scene in reversed(self._scenes):
            if scene.start <= n < scene.stop:
                return scene
        return None

    def _resolve_fixed_bounds(self, n: int) -> tuple[int, int, bool]:
        assert self._fixed_boundaries is not None
        idx = bisect_right(self._fixed_boundaries, n)
        fixed_start = self._fixed_boundaries[idx - 1]
        fixed_stop = self._fixed_boundaries[idx]
        if fixed_stop - fixed_start > self._max_scene_window + 1:
            clamped_stop = min(fixed_stop, n + self._max_scene_window + 1)
            clamped = (n > fixed_start) or (clamped_stop < fixed_stop)
            return n, clamped_stop, clamped
        return fixed_start, fixed_stop, False

    def _resolve_scxvid_bounds(self, n: int, active_scans: int) -> tuple[int, int, bool]:
        assert self._proxy_base is not None
        limit = min(self._num_frames, n + self._max_scene_window + 1)
        prefetch = max(1, min(4, vs.core.num_threads - active_scans))
        k = n + 1

        while k < limit:
            with self._lock:
                known = self._cut_flags.get(k)
                if known is True:
                    return n, k, False
                if known is False:
                    k += 1
                    continue
                gap_end = k + 1
                while gap_end < limit and gap_end not in self._cut_flags:
                    gap_end += 1

            # Prime Scxvid with k - 1 at offset 0 (always flagged I-frame), then read flags for [k, gap_end).
            sc_clip = self._proxy_base[k - 1 : gap_end].scxvid.Scxvid()
            with _iter_frames(sc_clip, prefetch) as frames:
                next(frames, None)
                for offset, frame in enumerate(frames, start=1):
                    frame_idx = k - 1 + offset
                    is_cut = get_prop(frame, "_SceneChangePrev", int) == 1
                    with self._lock:
                        self._cut_flags[frame_idx] = is_cut
                        if is_cut:
                            self._scenes = deque((sc for sc in self._scenes if not (sc.start < frame_idx < sc.stop)), maxlen=_SCENE_CACHE_SIZE)
                    if is_cut:
                        return n, frame_idx, False

            k = gap_end

        return n, limit, limit < self._num_frames

    def _score_scene(self, start: int, stop: int, clamped: bool, active_scans: int) -> _SceneStats:
        with self._lock:
            missing = [k for k in range(start, stop) if k not in self._frame_scores]

        fetched: dict[int, tuple[float, ...]] = {}
        if missing:
            prefetch = max(1, min(8, vs.core.num_threads - active_scans))
            subclip = _slice_indices(self._carrier, missing)
            with _iter_frames(subclip, prefetch) as frames:
                for k, frame in zip(missing, frames, strict=True):
                    fetched[k] = _extract_frame_scores(frame, self._score_props, self._sobel_props)

        with self._lock:
            self._frame_scores.update(fetched)
            num_candidates = len(self._score_props)
            means = tuple(fmean(self._frame_scores[k][i] for k in range(start, stop)) for i in range(num_candidates))
            peaks = tuple(max(self._frame_scores[k][i] for k in range(start, stop)) for i in range(num_candidates))
            stats = _SceneStats(start, stop, clamped, means, peaks)
            if not clamped:
                self._scenes = deque(
                    (sc for sc in self._scenes if not (not sc.clamped and sc.stop == stop and start <= sc.start < stop)),
                    maxlen=_SCENE_CACHE_SIZE,
                )
            self._scenes.append(stats)
            return stats


def _normalize_scene_stats_mode(scene_stats: SceneStatsMode) -> Literal["off", "local", "full"]:
    if isinstance(scene_stats, bool):
        return "local" if scene_stats else "off"
    if isinstance(scene_stats, str):
        normalized = scene_stats.strip().lower()
        if normalized in ("off", "local", "full"):
            return normalized
    raise CustomValueError("scene_stats must be a bool, 'local', 'full', or 'off'.", test_descale_error)


def _build_display_clip(diff: vs.VideoNode, crops: tuple[int, int, int, int], gain: float) -> vs.VideoNode:
    expr = f"x {gain} * 0 max 1 min" if gain != 1.0 else "x 0 max 1 min"
    vis = vs.core.std.Expr(diff, expr)
    if any(crops):
        vis = vis.std.CropRel(*crops).std.AddBorders(*crops, color=0.0)
    return vis


def _format_scene_header(scene: _SceneStats) -> str:
    suffix = ", clamped" if scene.clamped else ""
    return f"Scene [{scene.start}..{scene.stop - 1}] ({scene.stop - scene.start}f{suffix})"


def _format_overlay(
    n: int,
    metric_mode: MetricMode,
    num_candidates: int,
    frame_scores: tuple[float, ...],
    scene: _SceneStats | None,
    winner: int | None,
    avg_error_thr: float | None,
    ind_error_thr: float | None,
    note: str | None = None,
) -> str:
    has_thr = avg_error_thr is not None or ind_error_thr is not None
    if num_candidates == 1:
        lines = [
            f"Metric: {metric_mode.value}",
            f"Frame {n}: {frame_scores[0]:.6f}",
        ]
        if scene is not None:
            status = ""
            if has_thr:
                status = "  [PASS]" if winner == 0 else "  [FAIL]"
            lines.append(f"{_format_scene_header(scene)}: avg={scene.means[0]:.6f}  max={scene.peaks[0]:.6f}{status}")
        elif ind_error_thr is not None:
            lines[-1] += "  [PASS]" if frame_scores[0] <= ind_error_thr else "  [FAIL]"
        if note:
            lines.append(note)
        return "\n".join(lines)

    header = f"Metric: {metric_mode.value} | Frame {n}"
    if scene is not None:
        header += f" | {_format_scene_header(scene)}"
    lines = [header]

    for idx in range(num_candidates):
        marker = "*" if idx == winner else " "
        if scene is not None:
            lines.append(f"{marker} Descale {idx + 1}: frame={frame_scores[idx]:.6f}  avg={scene.means[idx]:.6f}  max={scene.peaks[idx]:.6f}")
        else:
            lines.append(f"{marker} Descale {idx + 1}: frame={frame_scores[idx]:.6f}")

    if note:
        lines.append(note)
    return "\n".join(lines)


def test_descale_error(
    targets: RescaleTarget | Sequence[RescaleTarget],
    *,
    metric_mode: MetricMode | str = MetricMode.SOBEL_NORMALIZED,
    mask: MaskLike | None = None,
    borders_aware: BorderCrop | None = None,
    pixel_error_thr: float = 0.01,
    scene_starts: Iterable[int] | None = None,
    scene_stats: SceneStatsMode = True,
    max_scene_window: int = 300,
    avg_error_thr: float | None = None,
    ind_error_thr: float | None = None,
    show_diff: bool = True,
    gain: float = 1.0,
    alignment: int = 7,
    text_scale: int = 1,
    progress: bool = True,
) -> vs.VideoNode:
    """
    Visualize descale error and render per-frame and per-scene statistics on the preview clip.

    Uses the exact same scoring pipeline as [`get_descale_ranges`][vodesfunc.analysis.descale.get_descale_ranges] to help tune
    `avg_error_thr`, `ind_error_thr`, `pixel_error_thr`, and candidate kernels interactively.

    Example usage:
    ```py
        target = RescaleBuilder(src).descale(Bicubic(0, 1), 960, 540)
        out(test_descale_error(target), "error")

        # Compare multiple candidates with live threshold evaluation:
        out(test_descale_error(targets, avg_error_thr=0.04, ind_error_thr=0.06), "error_all")
    ```

    :param targets:           Single [`RescaleBuilder`][vodesfunc.rescale.RescaleBuilder] / [`vsscale.Rescale`][vsscale.rescale.Rescale]
                              target or a sequence of candidates built from the same source clip.
    :param metric_mode:       Error metric used to compare the source and reconstructed luma.
                              Defaults to MetricMode.SOBEL_NORMALIZED.
    :param mask:              Optional per-pixel scoring mask applied to the selected metric.
    :param borders_aware:     Border crop used for scoring, or True to use each kernel's radius.
                              Defaults to 10 pixels for SOBEL_NORMALIZED and 8 for other metrics.
                              Excluded borders are shown in black when `show_diff=True` to preserve source resolution.
    :param pixel_error_thr:   Pixel differences at or below this value are ignored for SOBEL_NORMALIZED.
    :param scene_starts:      Optional zero-based scene starts. None detects cuts with SCXvid and an empty iterable uses one scene.
    :param scene_stats:       Per-scene stats mode: `True` or `"local"` scans forward from the viewed frame to the next scene cut;
                              `"full"` runs a full-clip upfront pass; `False` or `"off"` shows per-frame error only.
    :param max_scene_window:  Maximum frames to scan forward from the current frame in `"local"` mode.
    :param avg_error_thr:     Optional scene average threshold for live PASS/FAIL and winner marking.
    :param ind_error_thr:     Optional individual/peak frame threshold for live PASS/FAIL and winner marking.
    :param show_diff:         When True, display the error map; when False, overlay the stats onto the source clip.
    :param gain:              Visual-only amplification multiplier for `show_diff=True`. Does not affect numeric scores.
                              Defaults to 1.0 (no extra scaling beyond the metric's diff clip).
    :param alignment:         Numpad alignment (1-9) passed to `text.Text`. Defaults to 7 (top-left).
    :param text_scale:        Integer scale passed to `text.Text`. Defaults to 1.
    :param progress:          Display a progress bar when `scene_stats="full"`.

    :return: Preview clip with rendered statistics and attached `Descale*` frame properties.
    """
    candidates = list(targets) if isinstance(targets, Sequence) else [targets]
    _validate_targets(candidates, test_descale_error)

    mode = _normalize_scene_stats_mode(scene_stats)
    if isinstance(max_scene_window, bool) or not isinstance(max_scene_window, int) or max_scene_window < 1:
        raise CustomValueError("max_scene_window must be a positive integer.", test_descale_error)
    if avg_error_thr is not None:
        _validate_nonneg_float(avg_error_thr, "avg_error_thr", test_descale_error)
    if ind_error_thr is not None:
        _validate_nonneg_float(ind_error_thr, "ind_error_thr", test_descale_error)
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or gain <= 0 or not isfinite(gain):
        raise CustomValueError("gain must be finite and positive.", test_descale_error)
    if isinstance(alignment, bool) or not isinstance(alignment, int) or not 1 <= alignment <= 9:
        raise CustomValueError("alignment must be an integer between 1 and 9.", test_descale_error)
    if isinstance(text_scale, bool) or not isinstance(text_scale, int) or text_scale < 1:
        raise CustomValueError("text_scale must be a positive integer.", test_descale_error)

    resolved_mode, resolved_borders, _ = _normalize_scoring_options(metric_mode, borders_aware, pixel_error_thr, test_descale_error)
    pipeline = _build_scoring_pipeline(candidates, resolved_mode, mask, resolved_borders, pixel_error_thr, test_descale_error)

    fixed_boundaries = _get_scene_boundaries(pipeline.source, scene_starts, test_descale_error) if scene_starts is not None else None
    full_lookup: _FullSceneLookup | None = None
    local_tracker: _LocalSceneTracker | None = None

    if mode == "full":
        scenes_param = list(pairwise(fixed_boundaries)) if fixed_boundaries is not None else None
        scenes, scene_scores = _gather_scene_scores(pipeline, scenes_param, progress, test_descale_error)
        full_lookup = _FullSceneLookup(scenes, scene_scores)
    elif mode == "local":
        proxy_base = _build_scxvid_proxy(pipeline.source) if fixed_boundaries is None else None
        local_tracker = _LocalSceneTracker(
            pipeline=pipeline,
            proxy_base=proxy_base,
            max_scene_window=max_scene_window,
            fixed_boundaries=fixed_boundaries,
        )

    display_clips = [_build_display_clip(diff, crops, gain) for diff, crops in pipeline.diffs] if show_diff else [pipeline.source]
    base_clip = display_clips[0]
    score_props = pipeline.score_props
    sobel_props = pipeline.sobel_props
    num_candidates = len(candidates)
    single = num_candidates == 1

    def _eval_frame(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        frame_scores = _extract_frame_scores(f, score_props, sobel_props)
        scene: _SceneStats | None = None
        note: str | None = None

        if full_lookup is not None:
            scene = full_lookup.get_scene(n)
        elif local_tracker is not None:
            scene, note = local_tracker.get_scene(n, frame_scores)

        if scene is not None:
            scene_pairs = list(zip(scene.means, scene.peaks, strict=True))
            winner = _pick_winner(scene_pairs, avg_error_thr, ind_error_thr)
            shown_index = winner if winner is not None else min(range(num_candidates), key=lambda i: scene.means[i])
        else:
            frame_pairs = [(s, s) for s in frame_scores]
            winner = _pick_winner(frame_pairs, None, ind_error_thr)
            shown_index = winner if winner is not None else min(range(num_candidates), key=lambda i: frame_scores[i])

        out_clip = display_clips[shown_index] if show_diff else base_clip

        props: dict[str, int | float] = {}
        if single:
            props["DescaleError"] = frame_scores[0]
            if scene is not None:
                props["DescaleSceneAvg"] = scene.means[0]
                props["DescaleSceneMax"] = scene.peaks[0]
        else:
            for idx, score in enumerate(frame_scores, start=1):
                props[f"Descale{idx}Error"] = score
                if scene is not None:
                    props[f"Descale{idx}SceneAvg"] = scene.means[idx - 1]
                    props[f"Descale{idx}SceneMax"] = scene.peaks[idx - 1]

        if scene is not None:
            props["DescaleSceneStart"] = scene.start
            props["DescaleSceneEnd"] = scene.stop - 1
        props["DescaleWinner"] = 0 if winner is None else winner + 1

        out_clip = out_clip.std.SetFrameProps(**props)
        overlay = _format_overlay(
            n=n,
            metric_mode=resolved_mode,
            num_candidates=num_candidates,
            frame_scores=frame_scores,
            scene=scene,
            winner=winner,
            avg_error_thr=avg_error_thr,
            ind_error_thr=ind_error_thr,
            note=note,
        )
        return out_clip.text.Text(overlay, alignment=alignment, scale=text_scale)

    return vs.core.std.FrameEval(base_clip, _eval_frame, prop_src=pipeline.carrier, clip_src=display_clips)
