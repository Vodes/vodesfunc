from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from typing import Any, Never, Self

from jetpytools import (
    CustomIntEnum,
    CustomNotImplementedError,
    CustomValueError,
    FuncExcept,
    KwargsNotNone,
    SPath,
    SPathLike,
    fallback,
    normalize_seq,
)
from vskernels import Scaler, ScalerLike
from vsscale import ArtCNN
from vstools import (
    ClipLengthError,
    FormatsMismatchError,
    FrameRangeN,
    FrameRangesN,
    LengthMismatchError,
    ResolutionsMismatchError,
    VSFunctionNoArgs,
    check_variable,
    core,
    get_video_format,
    normalize_ranges,
    replace_ranges,
    vs,
)

from ..analysis.ranges import _load_ranges
from ..analysis.targets import _describe_target
from ..rescale import RescaleBuilder
from .base import DiffMode

__all__ = ["MultiRescaleBuilder", "PadMode"]

_COLOR_PROPS = ("_Matrix", "_Transfer", "_Primaries", "_Range", "_ColorRange")


class PadMode(CustomIntEnum):
    """Padding fill mode used when muxing differently-sized descaled clips."""

    CONSTANT = 0
    MIRROR = 1
    REPEAT = 2


def _flatten_ranges(
    range_groups: Sequence[Sequence[tuple[int, int]]],
    func: FuncExcept = "MultiRescaleBuilder",
) -> list[int]:
    intervals = sorted((start, stop, target_id) for target_id, ranges in enumerate(range_groups, start=1) for start, stop in ranges)
    for prev, curr in zip(intervals, intervals[1:]):
        if curr[0] <= prev[1]:
            raise CustomValueError(f"Overlapping ranges between targets {prev[2]} and {curr[2]} at frame {curr[0]}.", func)
    return [v for start, stop, target_id in intervals for v in (target_id, start, stop)]


def _validate_targets(targets: Sequence[RescaleBuilder], func: FuncExcept) -> vs.VideoNode:
    if not targets:
        raise CustomValueError("At least one RescaleBuilder target is required.", func)
    for t in targets:
        if (
            not isinstance(t, RescaleBuilder)
            or isinstance(t, MultiRescaleBuilder)
            or getattr(t, "descaled", None) is None
            or getattr(t, "rescaled", None) is None
        ):
            raise CustomValueError("Every target must be an already-descaled RescaleBuilder.", func)
    sources = [t.funcutil.clip for t in targets]
    for s in sources:
        check_variable(s, func)
    FormatsMismatchError.check(func, *sources)
    ResolutionsMismatchError.check(func, *sources)
    LengthMismatchError.check(func, *sources)
    return sources[0]


class MultiRescaleBuilder(RescaleBuilder):
    """
    Combines multiple already-descaled [`RescaleBuilder`][RescaleBuilder] targets into a single padded canvas so only
    one upscaler instance is created, while reusing `RescaleBuilder`'s masking, `post_double`,
    downscaling, and finalization pipeline.

    Unassigned frames (not included in any of the ranges, or `0` from `prop_src` / [`from_diff`][.from_diff])<br>
    return the original input, with the `RB_Target` prop (or custom `prop`) set to `0` and `RB_TargetDesc` set to `"Unscaled"`.<br>
    Others are indexed starting from `1` with `RB_TargetDesc` describing the chosen target.

    Example usage:
    ```py
    targets = [
        RescaleBuilder(clip).descale(Bilinear, 1280, 720),
        RescaleBuilder(clip).descale(Bicubic, 1500, 843.75, base_height=846),
    ]

    # Explicit ranges or a TOML file from `get_descale_ranges`:
    builder, rescaled = (
        MultiRescaleBuilder(targets, [[(0, 1000)], [(1001, 2000)]])  # or "ranges.toml"
        .double()
        .errormask(0.0975)
        .linemask()
        .downscale(Hermite(linear=True))
        .final()
    )

    # Dynamic per-frame selection by lowest descale error (this matches the old `MixedRB` class):
    builder, rescaled = (
        MultiRescaleBuilder.from_diff(targets, thr=0.05)
        .double()
        .linemask()
        .downscale(Hermite(linear=True))
        .final()
    )
    ```
    """

    def __init__(
        self,
        targets: Sequence[RescaleBuilder],
        ranges: Sequence[FrameRangeN | FrameRangesN] | SPathLike | None = None,
        *,
        exclusive: bool | None = None,
        prop_src: vs.VideoNode | None = None,
        prop: str = "RB_Target",
    ) -> None:
        """Initialize with descaled targets routed by either `ranges` (list or TOML path) or a `prop_src` clip."""
        source = _validate_targets(targets, self.__class__)
        if (ranges is None) == (prop_src is None):
            raise CustomValueError("Pass exactly one of `ranges` or `prop_src`.", self.__class__)

        super().__init__(source)
        self.targets = list(targets)
        self._prop_src = prop_src
        self._prop_name = prop
        self._active_ranges: list[int] | None = None
        self._orig_ranges: list[int] | None = None

        if prop_src is not None:
            if prop_src.num_frames < source.num_frames:
                raise ClipLengthError("prop_src must have at least as many frames as the source clip.", self.__class__)
            self._active = list(range(len(self.targets)))
        else:
            assert ranges is not None
            if isinstance(ranges, (str, PathLike)):
                norm = _load_ranges(SPath(ranges), source, len(self.targets), self.__class__)
            else:
                if len(ranges) != len(self.targets):
                    raise CustomValueError(f"Expected {len(self.targets)} range lists to match targets, got {len(ranges)}.", self.__class__)
                is_excl = fallback(exclusive, replace_ranges.exclusive, False)
                norm = [
                    [] if r is None else [(s, e - 1) for s, e in normalize_ranges(source, r, True)] if is_excl else normalize_ranges(source, r, False)
                    for r in ranges
                ]
            self._active = [i for i, r in enumerate(norm) if r]
            self._orig_ranges = _flatten_ranges(norm, func=self.__class__)
            self._active_ranges = _flatten_ranges([norm[i] for i in self._active], func=self.__class__)

        wclip = self.funcutil.work_clip
        self.rescaled = self._select([self.targets[i].rescaled for i in self._active], wclip) if self._active else wclip

    @classmethod
    def from_diff(
        cls,
        targets: Sequence[RescaleBuilder],
        diffmode: DiffMode = DiffMode.GET_NATIVE,
        crop_diff: bool = True,
        thr: float | None = None,
        strict_tie: bool = False,
    ) -> Self:
        """Build a `MultiRescaleBuilder` that picks the lowest-error target per frame via `paddedcell.ArgMin`."""
        _validate_targets(targets, cls.from_diff)
        diffs = [t.get_diff(diffmode=diffmode, crop_diff=crop_diff) for t in targets]
        return cls(
            targets,
            prop_src=core.paddedcell.ArgMin(diffs, **KwargsNotNone(prop="PlaneStatsAverage", out_prop="RB_Target", strict_tie=strict_tie, thr=thr)),
        )

    def _select(
        self,
        clips: Sequence[vs.VideoNode],
        default: vs.VideoNode,
        *,
        orig_ids: bool = False,
        set_prop: bool = False,
    ) -> vs.VideoNode:
        """Route frames across `clips` (or `default` for target 0) using the active range or prop schedule."""
        if self._prop_src is not None:
            return core.paddedcell.Select(list(clips), default=default, prop_src=self._prop_src, prop=self._prop_name, set_prop=set_prop)
        ranges = self._orig_ranges if orig_ids else self._active_ranges
        return core.paddedcell.Select(list(clips), default=default, ranges=ranges, prop=self._prop_name, set_prop=set_prop)

    def _restore_doubled_props(self) -> None:
        """Restore `RB_*` metadata from `descaled` and color props from `work_clip` onto `doubled`."""
        assert self.doubled is not None
        self.doubled = self.doubled.std.CopyFrameProps(self.descaled).std.CopyFrameProps(self.funcutil.work_clip, props=list(_COLOR_PROPS))

    def descale(self, *args: Any, **kwargs: Any) -> Never:
        """Not supported on `MultiRescaleBuilder`; call `descale()` on individual target `RescaleBuilder`s first."""
        raise CustomNotImplementedError("Call descale() on individual RescaleBuilder targets before constructing MultiRescaleBuilder.", self.descale)

    def descale_raw(self, *args: Any, **kwargs: Any) -> Never:
        """Not supported on `MultiRescaleBuilder`; call `descale_raw()` on individual target `RescaleBuilder`s first."""
        raise CustomNotImplementedError(
            "Call descale_raw() on individual RescaleBuilder targets before constructing MultiRescaleBuilder.", self.descale_raw
        )

    def post_descale(self, *args: Any, **kwargs: Any) -> Never:
        """Not supported on `MultiRescaleBuilder`; call `post_descale()` on individual target `RescaleBuilder`s first."""
        raise CustomNotImplementedError(
            "Call post_descale() on individual RescaleBuilder targets before constructing MultiRescaleBuilder.", self.post_descale
        )

    def double(
        self,
        upscaler: ScalerLike = ArtCNN.R8F64,
        *,
        pad_mode: PadMode | int = PadMode.MIRROR,
        mod: int | tuple[int, int] = 1,
    ) -> Self:
        """Pad and mux all active descaled clips into one canvas, then upscale 2x with a single upscaler instance."""
        if not self._active:
            return self
        active_targets = [self.targets[i] for i in self._active]
        mod_w, mod_h = normalize_seq(mod, 2)
        mux_kwargs: dict[str, Any] = dict(
            mod_w=mod_w,
            mod_h=mod_h,
            mode=PadMode.from_param(pad_mode, self.double).value,
            align=0,
            src_left=[float(t.rescale_args.get("src_left", 0.0)) for t in active_targets],
            src_top=[float(t.rescale_args.get("src_top", 0.0)) for t in active_targets],
            src_width=[float(t.rescale_args.get("src_width", t.descaled.width)) for t in active_targets],
            src_height=[float(t.rescale_args.get("src_height", t.descaled.height)) for t in active_targets],
        )
        if self._prop_src is not None:
            mux_kwargs.update(prop_src=self._prop_src, prop=self._prop_name)
        else:
            mux_kwargs["ranges"] = self._active_ranges
        muxed = core.paddedcell.MuxPad([t.descaled for t in active_targets], **mux_kwargs)
        if self._prop_src is None and (self._active != list(range(len(self.targets))) or self._prop_name != "RB_Target"):
            muxed = core.paddedcell.Select([muxed] * len(self.targets), default=muxed, ranges=self._orig_ranges, prop=self._prop_name, set_prop=True)
        self.descaled = muxed
        super().double(upscaler)
        self._restore_doubled_props()
        return self

    def post_double(self, func: VSFunctionNoArgs | list[VSFunctionNoArgs]) -> Self:
        """Apply function(s) once on the single doubled clip while preserving frame properties."""
        if not self._active:
            return self
        super().post_double(func)
        self._restore_doubled_props()
        return self

    def _scale_doubled(self, clip: vs.VideoNode, scaler: Scaler) -> vs.VideoNode:
        """Crop each target's 2x padding, downscale unique branches with per-target `post_crop`, and select per frame."""
        wclip = self.funcutil.work_clip
        cache: dict[tuple[int, int, tuple[tuple[str, Any], ...]], vs.VideoNode] = {}
        branches: list[vs.VideoNode] = []
        for i in self._active:
            target = self.targets[i]
            crop_r = (self.descaled.width - target.descaled.width) * 2
            crop_b = (self.descaled.height - target.descaled.height) * 2
            key = (crop_r, crop_b, tuple(sorted(target.post_crop.items())))
            if (branch := cache.get(key)) is None:
                cropped = clip.std.Crop(right=crop_r, bottom=crop_b) if (crop_r or crop_b) else clip
                branch = cache[key] = scaler.scale(cropped, wclip.width, wclip.height, **target.post_crop)
            branches.append(branch)
        blank = wclip.std.BlankClip(format=get_video_format(branches[0]), keep=True)
        return self._select(branches, blank)

    def _apply_linemask_borders(self, mask: vs.VideoNode, kernel_window: int | None) -> vs.VideoNode:
        """Apply per-target `border_handling` border masking to the linemask when any active target uses it."""
        if not any(self.targets[i].border_handling for i in self._active):
            return mask
        from ..misc import get_border_crop

        src_y = self.funcutil.work_clip
        cache: dict[tuple[int, int, int, int] | None, vs.VideoNode] = {}
        branches: list[vs.VideoNode] = []
        for i in self._active:
            t = self.targets[i]
            borders = get_border_crop(src_y, t, kernel_window) if t.border_handling else None
            if borders and not any(borders):
                borders = None
            if (b_clip := cache.get(borders)) is None:
                b_clip = cache[borders] = mask.std.Crop(*borders).std.AddBorders(*borders, 1) if borders else mask
            branches.append(b_clip)
        blank = src_y.std.BlankClip(format=get_video_format(mask), keep=True)
        return self._select(branches, blank)

    def downscale(self, downscaler: ScalerLike | None = None) -> Self:
        """Downscale active targets back to source resolution, apply masks, and bypass unassigned frames."""
        wclip = self.funcutil.work_clip
        if not self._active:
            self.upscaled = wclip
            return self
        super().downscale(downscaler)
        assert self.upscaled is not None
        # Gate unassigned frames AFTER masking so target 0 never pulls from upscaler or masks.
        self.upscaled = self._select([self.upscaled] * len(self._active), wclip)
        return self

    def final(self) -> tuple[Self, vs.VideoNode]:
        """Merge downscaled luma with source chroma, restore unassigned frames verbatim, and stamp target frame props."""
        source = self.funcutil.clip.std.SetFrameProp("RB_TargetDesc", data="Unscaled")
        if not self._active:
            self.upscaled = self.funcutil.work_clip
            return (self, source.std.SetFrameProp(self._prop_name, intval=0))
        rescaled_full = self._final_clip()
        out = self._select(
            [rescaled_full.std.SetFrameProp("RB_TargetDesc", data=_describe_target(t)) for t in self.targets],
            source,
            orig_ids=True,
            set_prop=True,
        )
        return (self, out)
