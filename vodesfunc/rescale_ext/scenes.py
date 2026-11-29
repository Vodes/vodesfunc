from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from vstools import replace_ranges, vs

from ..analysis import _load_ranges

if TYPE_CHECKING:
    from ..rescale import RescaleBuilder

__all__ = ["apply_ranges"]


def apply_ranges(
    targets: Sequence[RescaleBuilder],
    filename: str | PathLike[str],
) -> vs.VideoNode:
    """Apply saved descale ranges to prepared builders in candidate order.

    Generate the range file with `get_descale_ranges` and prepare each selected builder for `final()`.
    The `RB_Target` frame prop is the 1-based target index, or 0 for unassigned source frames.

    Example usage:
    ```py
        targets = [
            RescaleBuilder(src).descale_raw(Bicubic(0, 1), 960, 540, src_width=960, src_left=-0.0625, src_top=-0.0625, src_height=540),
            RescaleBuilder(src).descale(Lanczos(3), 960, 540),
        ]
        targets = [t.double().linemask().errormask().downscale() for t in targets]

        get_descale_ranges(targets, avg_error_thr=0.04, ind_error_thr=0.06, filename="example.toml")
        clip = apply_ranges(targets, filename="example.toml")
    ```

    :param targets:     List of RescaleBuilders to be used and picked from.
    :param filename:    TOML file containing the results of a previous `get_descale_ranges` run.

    :return:            Final output of the picked RescaleBuilder or the unfiltered input clip when none matched.
    """
    source = targets[0].funcutil.clip
    result = source.std.SetFrameProps(RB_Target=0)
    scene_ranges = _load_ranges(Path(filename), source, len(targets), apply_ranges)
    for index, (target, ranges) in enumerate(zip(targets, scene_ranges, strict=True), start=1):
        if ranges:
            clip = target.final()[1].std.SetFrameProps(RB_Target=index)
            result = replace_ranges(result, clip, ranges, exclusive=False)
    return result
