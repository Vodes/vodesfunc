from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import pairwise
from math import isfinite
from os import PathLike
from pathlib import Path
from statistics import fmean

from jetpytools import CustomStrEnum, CustomValueError
from vsexprtools import ExprOp, norm_expr
from vsmasktools import MaskLike, Sobel, normalize_mask
from vstools import clip_data_gather, get_prop, merge_clip_props, normalize_ranges, vs

from .ranges import _load_ranges, _write_ranges
from .targets import RescaleTarget, _get_kernel_radius, _get_luma, _get_rescaled, _get_source, _validate_targets

__all__ = ["MetricMode", "get_descale_ranges"]

type BorderCrop = bool | int | tuple[int, int, int, int]


class MetricMode(CustomStrEnum):
    """Error metric for comparing source and reconstructed luma."""

    MAE = "MAE"
    MSE = "MSE"
    RMSE = "RMSE"
    SOBEL_NORMALIZED = "SOBEL_NORMALIZED"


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
    source = _get_source(candidates[0])
    if not (avg_error_thr >= 0 and ind_error_thr >= 0):
        raise CustomValueError("Error thresholds must be nonnegative.", get_descale_ranges)

    metric_mode = MetricMode.from_param(metric_mode.upper(), (get_descale_ranges, "metric_mode"))
    use_sobel_score = metric_mode is MetricMode.SOBEL_NORMALIZED
    if use_sobel_score and (pixel_error_thr < 0 or not isfinite(pixel_error_thr)):
        raise CustomValueError("The pixel error threshold must be finite and nonnegative.", get_descale_ranges)
    if borders_aware is None:
        borders_aware = 10 if use_sobel_score else 8

    _validate_targets(candidates, get_descale_ranges)

    cache = Path(filename) if filename else None
    if cache is not None and cache.exists():
        return _load_ranges(cache, source, len(candidates), get_descale_ranges)

    luma = _get_luma(candidates[0])
    scenes: Sequence[tuple[int, int]] | None = list(pairwise(_get_scene_boundaries(source, scene_starts))) if scene_starts is not None else None
    mask_args = {}
    is_sobel_mask = mask is Sobel or type(mask) is Sobel or (isinstance(mask, str) and mask.strip().lower() == "sobel")
    if is_sobel_mask and not hasattr(vs.core, "edgemasks"):
        mask_args["use_expr"] = True
    norm_mask = normalize_mask(mask, luma, luma, func=get_descale_ranges, **mask_args) if mask is not None else None
    sobel_stats = luma.std.Sobel().std.PlaneStats(prop="Sobel") if use_sobel_score else None
    scenes, candidate_scores = _get_scene_scores(
        source, candidates, scenes, metric_mode, norm_mask, borders_aware, sobel_stats, pixel_error_thr, progress
    )

    ranges: list[list[tuple[int, int]]] = [[] for _ in candidates]
    for (start, stop), scores in zip(scenes, zip(*candidate_scores, strict=True), strict=True):
        index, (mean, peak) = min(enumerate(scores), key=lambda item: item[1][0])
        if mean <= avg_error_thr and peak <= ind_error_thr and sum(avg == mean for avg, _ in scores) == 1:
            ranges[index].append((start, stop - 1))

    ranges = [normalize_ranges(source, candidate_ranges, exclusive=False) for candidate_ranges in ranges]
    if cache is not None:
        _write_ranges(cache, candidates, ranges)
    return ranges


def _get_scene_boundaries(clip: vs.VideoNode, scene_starts: Iterable[int]) -> list[int]:
    starts = set(scene_starts)
    if any(n < 0 or n >= clip.num_frames for n in starts):
        raise CustomValueError("Scene starts must be valid frame indices in the clip.", get_descale_ranges)

    return sorted(starts | {0, clip.num_frames})


def _get_scene_scores(
    source: vs.VideoNode,
    candidates: Sequence[RescaleTarget],
    scenes: Sequence[tuple[int, int]] | None,
    metric_mode: MetricMode,
    mask: vs.VideoNode | None,
    borders_aware: BorderCrop,
    sobel_stats: vs.VideoNode | None,
    pixel_error_thr: float,
    progress: bool = True,
) -> tuple[Sequence[tuple[int, int]], list[list[tuple[float, float]]]]:
    blank = vs.core.std.BlankClip(width=1, height=1, format=vs.GRAY8, length=source.num_frames, keep=True)
    prefixes = [f"Descale{index}" for index in range(len(candidates))]
    score_props = [f"{prefix}Average" for prefix in prefixes]
    carriers = [
        blank.std.CopyFrameProps(
            _get_candidate_stats(candidate, metric_mode, mask, borders_aware, pixel_error_thr, prefix),
            props=[prop],
        )
        for candidate, prefix, prop in zip(candidates, prefixes, score_props, strict=True)
    ]
    if sobel_stats is not None:
        carriers.append(blank.std.CopyFrameProps(sobel_stats, props=["SobelAverage"]))
    detect_scenes = scenes is None
    if detect_scenes:
        proxy = source.resize.Bilinear(640, 360, format=vs.YUV420P8).scxvid.Scxvid()
        carriers.append(blank.std.CopyFrameProps(proxy, props=["_SceneChangePrev"]))

    def read_frame(_: int, frame: vs.VideoFrame) -> tuple[bool, tuple[float, ...]]:
        scores = tuple(get_prop(frame, prop, float) for prop in score_props)
        if sobel_stats is not None:
            edge_strength = get_prop(frame, "SobelAverage", float)
            scores = tuple(score / edge_strength if edge_strength else 0.0 for score in scores)
        is_cut = get_prop(frame, "_SceneChangePrev", int) == 1 if detect_scenes else False
        return is_cut, scores

    gathered = clip_data_gather(merge_clip_props(*carriers), "Analyzing descale candidates..." if progress else None, read_frame)
    if scenes is None:
        detected_starts = (n for n, (is_cut, _) in enumerate(gathered) if is_cut)
        scenes = list(pairwise(_get_scene_boundaries(source, detected_starts)))

    frame_scores = (scores for _, scores in gathered)
    candidate_scores = [
        [(fmean(errors[start:stop]), max(errors[start:stop])) for start, stop in scenes] for errors in zip(*frame_scores, strict=True)
    ]

    return scenes, candidate_scores


def _get_candidate_stats(
    candidate: RescaleTarget,
    metric_mode: MetricMode,
    mask: vs.VideoNode | None,
    borders_aware: BorderCrop,
    pixel_error_thr: float,
    prop: str,
) -> vs.VideoNode:
    clip = _get_luma(candidate)
    rescaled = _get_rescaled(candidate)
    rescaled = clip.std.MaskedMerge(rescaled, mask) if mask is not None else rescaled
    if isinstance(borders_aware, bool):
        borders_aware = _get_kernel_radius(candidate) if borders_aware else 0
    crops = (borders_aware,) * 4 if isinstance(borders_aware, int) else borders_aware

    if metric_mode is MetricMode.SOBEL_NORMALIZED:
        expr = f"x 0 max 1 min y 0 max 1 min - abs dup {pixel_error_thr} > swap 0 ? 32 *"
        difference = vs.core.std.Expr([clip, rescaled], expr)
    else:
        difference = norm_expr([rescaled, clip], getattr(ExprOp, metric_mode.value.lower())(clip), func=get_descale_ranges)

    return difference.std.CropRel(*crops).std.PlaneStats(prop=prop)
