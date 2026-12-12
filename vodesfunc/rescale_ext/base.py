from enum import IntEnum
from jetpytools import KwargsT
from vstools import FunctionUtil, vs, FieldBased, VSObject
from vskernels import Kernel, BorderHandling, SampleGridModel
from vsscale import ScalingArgs
from typing import Self, Callable
from abc import abstractmethod

__all__ = ["DiffMode", "RescaleBase", "RescaleNumbers", "Ignore_Mask_Func"]


class DiffMode(IntEnum):
    """Mode used to calculate the difference between rescale and input clip."""

    MAE = 1
    """Mean Absolute Error"""

    MSE = 2
    """Mean Squared Error"""

    GET_NATIVE = 3
    """Weird headcraft from getnative"""


Ignore_Mask_Func = Callable[[vs.VideoNode, ScalingArgs, Kernel, BorderHandling], vs.VideoNode]


class RescaleNumbers:
    height: float | int
    width: float | int
    base_height: int | None
    base_width: int | None
    border_handling: int = 0


class RescaleBase(RescaleNumbers, VSObject):
    funcutil: FunctionUtil
    kernel: Kernel
    post_crop: KwargsT
    rescale_args: KwargsT
    descale_func_args: KwargsT
    field_based: FieldBased = FieldBased.PROGRESSIVE
    sample_grid_model: SampleGridModel = SampleGridModel.MATCH_EDGES
    ignore_mask: bool | vs.VideoNode | Ignore_Mask_Func

    descaled: vs.VideoNode
    rescaled: vs.VideoNode
    upscaled: vs.VideoNode | None = None
    doubled: vs.VideoNode | None = None
    linemask_clip: vs.VideoNode | None = None
    errormask_clip: vs.VideoNode | None = None
    final_mask: vs.VideoNode | None = None

    @abstractmethod
    def final(self) -> tuple[Self, vs.VideoNode]: ...

    def __vs_del__(self, core_id: int) -> None:
        self.ignore_mask = False
        super().__vs_del__(core_id)
