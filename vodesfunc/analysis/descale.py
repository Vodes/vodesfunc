from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from os import PathLike
from pathlib import Path
from statistics import fmean

from jetpytools import CustomStrEnum, CustomValueError, FuncExcept
from vsexprtools import ExprOp, norm_expr
from vsmasktools import MaskLike, Sobel, normalize_mask
from vstools import clip_data_gather, get_prop, get_y, normalize_ranges, vs

from .ranges import _load_ranges, _write_ranges
from .targets import (
    RescaleTarget,
    _get_kernel_radius,
    _get_luma,
    _get_rescaled,
    _get_source,
    _get_target_crop,
    _validate_targets,
)

__all__ = ["MetricMode", "get_descale_ranges"]

type BorderCrop = bool | int | tuple[int, int, int, int]


class MetricMode(CustomStrEnum):
    """Error metric for comparing source and reconstructed luma."""

    MAE = "MAE"
    MSE = "MSE"
    RMSE = "RMSE"
    SOBEL_NORMALIZED = "SOBEL_NORMALIZED"


def _extract_frame_scores(
    frame: vs.VideoFrame,
    score_props: Sequence[str],
    sobel_props: Sequence[str | None],
) -> tuple[float, ...]:
    scores: list[float] = []
    for prop, sobel_prop in zip(score_props, sobel_props, strict=True):
        score = get_prop(frame, prop, float)
        if sobel_prop is not None:
            edge_strength = get_prop(frame, sobel_prop, float)
            score = score / edge_strength if edge_strength else 0.0
        scores.append(score)
    return tuple(scores)


@dataclass(frozen=True, slots=True)
class _ScoringPipeline:
    source: vs.VideoNode
    metric_mode: MetricMode
    carrier: vs.VideoNode
    score_props: tuple[str, ...]
    sobel_props: tuple[str | None, ...]
    diffs: tuple[tuple[vs.VideoNode, tuple[int, int, int, int]], ...]

    def extract_scores(self, frame: vs.VideoFrame) -> tuple[float, ...]:
        return _extract_frame_scores(frame, self.score_props, self.sobel_props)


def get_descale_ranges(
    candidates: Sequence[RescaleTarget],
    *,
    avg_error_thr: float,
    ind_error_thr: float,
    scene_starts: Iterable[int] | None = None,
    metric_mode: MetricMode | str = MetricMode.SOBEL_NORMALIZED,
    mask: MaskLike | None = None,
    borders_aware: BorderCrop | None = None,
    pixel_error_thr: float = 0.01,
    filename: str | PathLike[str] | None = None,
    progress: bool = True,
) -> list[list[tuple[int, int]]]:
    """
    Find the scenes that best match each descale candidate.

    Build all candidates from the same clip using [`RescaleBuilder`][vodesfunc.rescale.RescaleBuilder] (with [`descale()`][vodesfunc.rescale.RescaleBuilder.descale] / [`descale_raw()`][vodesfunc.rescale.RescaleBuilder.descale_raw]) or [`vsscale.Rescale`][vsscale.rescale.Rescale].<br>
    The unique candidate with the lowest mean error wins if both its mean and peak frame error meet their limits.

    Example usage:
    ```py
        targets = [
            RescaleBuilder(src).descale_raw(Bicubic(0, 1), 960, 540, src_width=960, src_left=-0.0625, src_top=-0.0625, src_height=540),
            RescaleBuilder(src).descale(Lanczos(3), 960, 540),
        ]

        results = get_descale_ranges(targets, avg_error_thr=0.04, ind_error_thr=0.06)
    ```

    To get the final output from a list of targets, see [`vodesfunc.apply_ranges`][vodesfunc.rescale_ext.scenes.apply_ranges].

    :param candidates:      Configured [`RescaleBuilder`][vodesfunc.rescale.RescaleBuilder] or [`vsscale.Rescale`][vsscale.rescale.Rescale] targets, in the order that ranges should be returned.
    :param avg_error_thr:   Maximum mean scene error in the selected metric's units.
    :param ind_error_thr:   Maximum individual frame error in the selected metric's units.
    :param scene_starts:    Zero-based scene starts. None detects cuts with SCXvid and an empty iterable uses one scene.
    :param metric_mode:     Error metric used to compare the source and reconstructed luma.
                            Defaults to MetricMode.SOBEL_NORMALIZED, the original descale_analysis score.
    :param mask:            Optional per-pixel scoring mask applied to the selected metric.
                            Pass vsmasktools.Sobel to weight edges.
    :param borders_aware:   Border crop used for scoring, or True to use each kernel's radius.
                            Defaults to 10 pixels for SOBEL_NORMALIZED and 8 for other metrics.
    :param pixel_error_thr: Pixel differences at or below this value are ignored for SOBEL_NORMALIZED.
    :param filename:        Save or reuse a TOML file of ranges. Relative names use the working directory.
                            Delete the file to rerun analysis after changing the source, targets, or settings.
    :param progress:        Display a progress bar during analysis.

    :return: One list of frame ranges per candidate for [`vstools.replace_ranges()`][vstools.functions.ranges.replace_ranges] or similar.
    """
    _validate_nonneg_float(avg_error_thr, "avg_error_thr", get_descale_ranges)
    _validate_nonneg_float(ind_error_thr, "ind_error_thr", get_descale_ranges)
    _validate_targets(candidates, get_descale_ranges)

    source = _get_source(candidates[0])
    resolved_mode, resolved_borders, _ = _normalize_scoring_options(metric_mode, borders_aware, pixel_error_thr, get_descale_ranges)

    cache = Path(filename) if filename else None
    if cache is not None and cache.exists():
        if cache.is_dir():
            raise CustomValueError(f"Range path '{cache}' is a directory.", get_descale_ranges)
        return _load_ranges(cache, source, len(candidates), get_descale_ranges)

    scenes = list(pairwise(_get_scene_boundaries(source, scene_starts, get_descale_ranges))) if scene_starts is not None else None
    pipeline = _build_scoring_pipeline(candidates, resolved_mode, mask, resolved_borders, pixel_error_thr, get_descale_ranges)
    scenes, scene_scores = _gather_scene_scores(pipeline, scenes, progress, get_descale_ranges)

    ranges: list[list[tuple[int, int]]] = [[] for _ in candidates]
    for (start, stop), scores in zip(scenes, scene_scores, strict=True):
        winner = _pick_winner(scores, avg_error_thr, ind_error_thr)
        if winner is not None:
            ranges[winner].append((start, stop - 1))

    ranges = [normalize_ranges(source, candidate_ranges, exclusive=False) for candidate_ranges in ranges]
    if cache is not None:
        _write_ranges(cache, candidates, ranges)
    return ranges


def _validate_nonneg_float(value: float, name: str, func: FuncExcept) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or not isfinite(value):
        raise CustomValueError(f"{name} must be finite and nonnegative.", func)


def _validate_borders_aware(borders_aware: BorderCrop, func: FuncExcept) -> None:
    if isinstance(borders_aware, bool):
        return
    if isinstance(borders_aware, int):
        if borders_aware < 0:
            raise CustomValueError("borders_aware must be nonnegative.", func)
        return
    if (
        isinstance(borders_aware, tuple)
        and len(borders_aware) == 4
        and all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in borders_aware)
    ):
        return
    raise CustomValueError("borders_aware must be a bool, nonnegative int, or 4-tuple of nonnegative ints.", func)


def _normalize_scoring_options(
    metric_mode: MetricMode | str,
    borders_aware: BorderCrop | None,
    pixel_error_thr: float,
    func: FuncExcept,
) -> tuple[MetricMode, BorderCrop, bool]:
    mode_arg: MetricMode | str = metric_mode.strip().upper() if isinstance(metric_mode, str) else metric_mode
    resolved_mode = MetricMode.from_param(mode_arg, func)
    use_sobel_score = resolved_mode is MetricMode.SOBEL_NORMALIZED
    if use_sobel_score:
        _validate_nonneg_float(pixel_error_thr, "pixel_error_thr", func)
    resolved_borders = (10 if use_sobel_score else 8) if borders_aware is None else borders_aware
    _validate_borders_aware(resolved_borders, func)
    return resolved_mode, resolved_borders, use_sobel_score


def _normalize_scoring_mask(mask: MaskLike | None, luma: vs.VideoNode, func: FuncExcept) -> vs.VideoNode | None:
    if mask is None:
        return None
    if isinstance(mask, vs.VideoNode) and mask.format.color_family == vs.YUV:
        mask = get_y(mask)
    mask_args: dict[str, bool] = {}
    is_sobel_mask = mask is Sobel or type(mask) is Sobel or (isinstance(mask, str) and mask.strip().lower() == "sobel")
    if is_sobel_mask and not hasattr(vs.core, "edgemasks"):
        mask_args["use_expr"] = True
    return normalize_mask(mask, luma, luma, func=func, **mask_args)


def _build_scxvid_proxy(source: vs.VideoNode) -> vs.VideoNode:
    return source.resize.Bilinear(640, 360, format=vs.YUV420P8)


def _get_scene_boundaries(clip: vs.VideoNode, scene_starts: Iterable[int], func: FuncExcept = get_descale_ranges) -> list[int]:
    starts = set(scene_starts)
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 or n >= clip.num_frames for n in starts):
        raise CustomValueError("Scene starts must be valid integer frame indices in the clip.", func)

    return sorted(starts | {0, clip.num_frames})


def _pick_winner(
    scores: Sequence[tuple[float, float]],
    avg_error_thr: float | None,
    ind_error_thr: float | None,
) -> int | None:
    index, (mean, peak) = min(enumerate(scores), key=lambda item: item[1][0])
    if sum(avg == mean for avg, _ in scores) != 1:
        return None
    if avg_error_thr is not None and mean > avg_error_thr:
        return None
    if ind_error_thr is not None and peak > ind_error_thr:
        return None
    return index


def _resolve_candidate_crops(
    candidate: RescaleTarget,
    borders_aware: BorderCrop,
    clip: vs.VideoNode,
    func: FuncExcept,
) -> tuple[int, int, int, int]:
    if isinstance(borders_aware, bool):
        pad = _get_kernel_radius(candidate) if borders_aware else 0
        border_crops = (pad, pad, pad, pad)
    elif isinstance(borders_aware, int):
        border_crops = (borders_aware, borders_aware, borders_aware, borders_aware)
    else:
        border_crops = borders_aware

    t_left, t_right, t_top, t_bottom = _get_target_crop(candidate)
    crops = (
        border_crops[0] + t_left,
        border_crops[1] + t_right,
        border_crops[2] + t_top,
        border_crops[3] + t_bottom,
    )
    if crops[0] + crops[1] >= clip.width or crops[2] + crops[3] >= clip.height:
        raise CustomValueError(f"Border crop {crops} exceeds clip dimensions {clip.width}x{clip.height}.", func)
    return crops


def _build_candidate_diff(
    candidate: RescaleTarget,
    metric_mode: MetricMode,
    mask: vs.VideoNode | None,
    borders_aware: BorderCrop,
    pixel_error_thr: float,
    func: FuncExcept,
) -> tuple[vs.VideoNode, tuple[int, int, int, int]]:
    clip = _get_luma(candidate)
    rescaled = _get_rescaled(candidate)
    rescaled = clip.std.MaskedMerge(rescaled, mask) if mask is not None else rescaled
    crops = _resolve_candidate_crops(candidate, borders_aware, clip, func)

    if metric_mode is MetricMode.SOBEL_NORMALIZED:
        expr = f"x 0 max 1 min y 0 max 1 min - abs dup {pixel_error_thr} > swap 0 ? 32 *"
        difference = vs.core.std.Expr([clip, rescaled], expr)
    else:
        difference = norm_expr([rescaled, clip], getattr(ExprOp, metric_mode.value.lower())(clip), func=func)

    return difference, crops


def _build_scoring_pipeline(
    candidates: Sequence[RescaleTarget],
    metric_mode: MetricMode,
    mask: MaskLike | None,
    borders_aware: BorderCrop,
    pixel_error_thr: float,
    func: FuncExcept,
) -> _ScoringPipeline:
    source = _get_source(candidates[0])
    luma = _get_luma(candidates[0])
    norm_mask = _normalize_scoring_mask(mask, luma, func)
    use_sobel_score = metric_mode is MetricMode.SOBEL_NORMALIZED

    carrier = vs.core.std.BlankClip(width=1, height=1, format=vs.GRAY8, length=source.num_frames, keep=True)
    score_props: list[str] = []
    sobel_props: list[str | None] = []
    diffs: list[tuple[vs.VideoNode, tuple[int, int, int, int]]] = []

    sobel_clip = luma.std.Sobel() if use_sobel_score else None
    sobel_prop_by_crop: dict[tuple[int, int, int, int], str] = {}

    for index, candidate in enumerate(candidates):
        prefix = f"Descale{index}"
        prop = f"{prefix}Average"
        diff, crops = _build_candidate_diff(candidate, metric_mode, norm_mask, borders_aware, pixel_error_thr, func)
        stats = diff.std.CropRel(*crops).std.PlaneStats(prop=prefix) if any(crops) else diff.std.PlaneStats(prop=prefix)
        carrier = carrier.std.CopyFrameProps(stats, props=[prop])
        score_props.append(prop)
        diffs.append((diff, crops))

        if sobel_clip is not None:
            target_crop = _get_target_crop(candidate)
            if (sobel_prop := sobel_prop_by_crop.get(target_crop)) is None:
                sobel_prefix = "Sobel" if not sobel_prop_by_crop else f"Sobel{len(sobel_prop_by_crop)}"
                sobel_prop = f"{sobel_prefix}Average"
                cropped_sobel = sobel_clip.std.CropRel(*target_crop) if any(target_crop) else sobel_clip
                carrier = carrier.std.CopyFrameProps(cropped_sobel.std.PlaneStats(prop=sobel_prefix), props=[sobel_prop])
                sobel_prop_by_crop[target_crop] = sobel_prop
            sobel_props.append(sobel_prop)
        else:
            sobel_props.append(None)

    return _ScoringPipeline(
        source=source,
        metric_mode=metric_mode,
        carrier=carrier,
        score_props=tuple(score_props),
        sobel_props=tuple(sobel_props),
        diffs=tuple(diffs),
    )


def _gather_scene_scores(
    pipeline: _ScoringPipeline,
    scenes: Sequence[tuple[int, int]] | None,
    progress: bool = True,
    func: FuncExcept = get_descale_ranges,
) -> tuple[list[tuple[int, int]], list[tuple[tuple[float, float], ...]]]:
    detect_scenes = scenes is None
    if detect_scenes:
        proxy = _build_scxvid_proxy(pipeline.source).scxvid.Scxvid()
        gather_clip = pipeline.carrier.std.CopyFrameProps(proxy, props=["_SceneChangePrev"])
    else:
        gather_clip = pipeline.carrier

    def read_frame(_: int, frame: vs.VideoFrame) -> tuple[bool, tuple[float, ...]]:
        scores = pipeline.extract_scores(frame)
        is_cut = get_prop(frame, "_SceneChangePrev", int) == 1 if detect_scenes else False
        return is_cut, scores

    gathered = clip_data_gather(gather_clip, "Analyzing descale candidates..." if progress else None, read_frame)
    resolved_scenes = (
        list(pairwise(_get_scene_boundaries(pipeline.source, (n for n, (is_cut, _) in enumerate(gathered) if is_cut), func)))
        if scenes is None
        else list(scenes)
    )

    frame_scores = [scores for _, scores in gathered]
    num_candidates = len(pipeline.score_props)
    scene_scores = [
        tuple(
            (fmean(frame_scores[k][i] for k in range(start, stop)), max(frame_scores[k][i] for k in range(start, stop)))
            for i in range(num_candidates)
        )
        for start, stop in resolved_scenes
    ]

    return resolved_scenes, scene_scores
