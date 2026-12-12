from vstools import vs
from vsexprtools import norm_expr

from .base import DiffMode, RescaleBase

__all__ = ["DiffMode"]


class RescBuildMixed(RescaleBase):
    diffmode: DiffMode = DiffMode.GET_NATIVE
    crop_diff: bool = True

    def get_diff(self, diffmode: DiffMode | None = None, crop_diff: bool | None = None) -> vs.VideoNode:
        clip = self.funcutil.work_clip
        mode = self.diffmode if diffmode is None else diffmode
        crop = self.crop_diff if crop_diff is None else crop_diff
        match mode:
            case DiffMode.MAE:
                metric = "- abs"
            case DiffMode.MSE:
                metric = "- 2 pow"
            case _:
                metric = "- abs dup 0.015 > swap 0 ?"

        diff = norm_expr([self.rescaled, clip], "x 0 1 clip y 0 1 clip {metric}", metric=metric)
        if crop:
            diff = diff.std.Crop(5, 5, 5, 5)
        return diff.std.PlaneStats()
