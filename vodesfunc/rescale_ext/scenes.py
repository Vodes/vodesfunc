from __future__ import annotations

from collections.abc import Sequence

from jetpytools import CustomValueError, SPath, SPathLike
from vstools import FormatsMismatchError, LengthMismatchError, ResolutionsMismatchError, check_variable, core, vs

from ..analysis.ranges import _load_ranges
from ..analysis.targets import RescaleTarget, _get_final, _get_source
from .multi_rescale import _flatten_ranges

__all__ = ["apply_ranges"]


def apply_ranges(
    targets: Sequence[RescaleTarget],
    filename: SPathLike,
) -> vs.VideoNode:
    """Apply saved descale ranges to prepared targets in candidate order.

    Generate the range file with [`get_descale_ranges`][vodesfunc.analysis.descale.get_descale_ranges] and prepare each selected [`RescaleBuilder`][vodesfunc.rescale.RescaleBuilder] (for [`final()`][vodesfunc.rescale.RescaleBuilder.final]) or [`vsscale.Rescale`][vsscale.rescale.Rescale] target.

    For [`RescaleBuilder`][vodesfunc.rescale.RescaleBuilder] targets, prefer [`MultiRescaleBuilder`][vodesfunc.rescale_ext.multi_rescale.MultiRescaleBuilder]`(targets, filename)` to share a single upscaler instance across all targets.

    Unassigned frames (not included in any of the ranges) return the original input, with the `RB_Target` prop set to `0` and `RB_TargetDesc` set to `"Unscaled"`.<br>
    Others are indexed starting from `1` with `RB_TargetDesc` describing the chosen target.

    Example usage:
    ```py
        targets = [
            RescaleBuilder(src).descale_raw(Bicubic(0, 1), 960, 540, src_width=960, src_left=-0.0625, src_top=-0.0625, src_height=540),
            RescaleBuilder(src).descale(Lanczos(3), 960, 540),
        ]
        get_descale_ranges(targets, avg_error_thr=0.04, ind_error_thr=0.06, filename="example.toml")

        # Single upscaler instance (recommended for RescaleBuilder):
        _, clip = MultiRescaleBuilder(targets, "example.toml").double().linemask().errormask().downscale().final()

        # Or with already-prepared targets / vsscale.Rescale:
        clip = apply_ranges(targets, filename="example.toml")
    ```

    :param targets:     List of [`RescaleBuilder`][vodesfunc.rescale.RescaleBuilder] or [`vsscale.Rescale`][vsscale.rescale.Rescale] targets to be used and picked from.
    :param filename:    TOML file containing the results of a previous [`get_descale_ranges`][vodesfunc.analysis.descale.get_descale_ranges] run.

    :return:            Final output of the picked target or the unfiltered input clip when none matched.
    """
    if not targets:
        raise CustomValueError("At least one target is required.", apply_ranges)
    sources = [_get_source(target) for target in targets]
    for s in sources:
        check_variable(s, apply_ranges)
    FormatsMismatchError.check(apply_ranges, *sources)
    ResolutionsMismatchError.check(apply_ranges, *sources)
    LengthMismatchError.check(apply_ranges, *sources)

    source = sources[0]
    scene_ranges = _load_ranges(SPath(filename), source, len(targets), apply_ranges)
    flat_ranges = _flatten_ranges(scene_ranges, func=apply_ranges)
    unscaled = source.std.SetFrameProp("RB_TargetDesc", data="Unscaled")
    if not flat_ranges:
        return unscaled.std.SetFrameProp("RB_Target", intval=0)

    clips = [_get_final(target, source) if ranges else unscaled for target, ranges in zip(targets, scene_ranges, strict=True)]
    return core.paddedcell.Select(clips, default=unscaled, ranges=flat_ranges, prop="RB_Target", set_prop=True)
