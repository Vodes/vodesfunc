from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from jetpytools import CustomValueError, FuncExcept
from vsscale import Rescale
from vstools import LengthMismatchError, ResolutionsMismatchError, check_variable, depth, get_y, vs

if TYPE_CHECKING:
    from ..rescale import RescaleBuilder

__all__ = ["RescaleTarget"]

type RescaleTarget = RescaleBuilder | Rescale


def _validate_targets(targets: Sequence[RescaleTarget], func: FuncExcept) -> None:
    from ..rescale_ext.multi_rescale import MultiRescaleBuilder

    if not targets:
        raise CustomValueError("At least one candidate is required.", func)
    if any(isinstance(target, MultiRescaleBuilder) for target in targets):
        raise CustomValueError("MultiRescaleBuilder instances cannot be used as analysis candidates.", func)
    if any(not isinstance(target, Rescale) and getattr(target, "rescaled", None) is None for target in targets):
        raise CustomValueError("Call descale() or descale_raw() on every RescaleBuilder candidate before analysis.", func)
    sources = [_get_source(target) for target in targets]
    for source in sources:
        check_variable(source, func)
    if len(sources) > 1:
        ResolutionsMismatchError.check(func, *sources)
        LengthMismatchError.check(func, *sources)


def _get_source(target: RescaleTarget) -> vs.VideoNode:
    return target._pre if isinstance(target, Rescale) else target.funcutil.clip


def _get_luma(target: RescaleTarget) -> vs.VideoNode:
    if isinstance(target, Rescale):
        return get_y(depth(target._pre, 32)) if any(target._crop) else target._clipy
    return target.funcutil.work_clip


def _get_rescaled(target: RescaleTarget) -> vs.VideoNode:
    return target.rescale if isinstance(target, Rescale) else target.rescaled


def _get_kernel_radius(target: RescaleTarget) -> int:
    return target._kernel.kernel_radius if isinstance(target, Rescale) else target.kernel.kernel_radius


def _get_target_crop(target: RescaleTarget) -> tuple[int, int, int, int]:
    if isinstance(target, Rescale):
        left, right, top, bottom = target._crop
        return (left, right, top, bottom)
    return (0, 0, 0, 0)


def _get_final(target: RescaleTarget, source: vs.VideoNode) -> vs.VideoNode:
    if isinstance(target, Rescale):
        return depth(target.upscale, source).std.SetFrameProp("RB_TargetDesc", data=_describe_target(target))
    return target.final()[1]


def _describe_target(target: RescaleTarget) -> str:
    if isinstance(target, Rescale):
        args = target.descale_args
        kernel = target._kernel.pretty_string
        w, h = args.src_width, args.src_height
        dw, dh = args.width, args.height
        src_left, src_top = args.src_left, args.src_top
        field_based = target._field_based
        extras = [
            *((f"border_handling={target._border_handling.name}",) if target._border_handling else ()),
            *((f"crop={tuple(target._crop)}",) if any(target._crop) else ()),
        ]
    else:
        args = target.descale_func_args
        shift_top, shift_left = args.get("shift", (0, 0))
        kernel = target.kernel.pretty_string
        w, h = target.width, target.height
        dw, dh = target.descaled.width, target.descaled.height
        src_left = args.get("src_left", shift_left)
        src_top = args.get("src_top", shift_top)
        field_based = target.field_based
        extras = []

    details = [
        *((f"descaled={dw}x{dh}",) if (dw, dh) != (w, h) else ()),
        *((f"src_left={src_left:.10g}",) if src_left else ()),
        *((f"src_top={src_top:.10g}",) if src_top else ()),
        *extras,
        *((field_based.name,) if field_based and field_based.is_inter else ()),
    ]
    return f"{kernel} | {w:.10g}x{h:.10g}" + (f" ({', '.join(details)})" if details else "")
