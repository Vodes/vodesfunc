from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
import tomllib

from jetpytools import CustomValueError, FuncExcept
from pydantic import StrictInt, TypeAdapter, ValidationError
import tomlkit
from vstools import normalize_ranges, vs

from .targets import RescaleTarget, _describe_target

__all__: list[str] = []

_RangeFileAdapter = TypeAdapter(dict[str, list[StrictInt | tuple[StrictInt, StrictInt]]])


def _dump_ranges(candidates: Sequence[RescaleTarget], ranges: Sequence[Sequence[tuple[int, int]]]) -> str:
    doc = tomlkit.document()
    doc.add(tomlkit.comment("Inclusive frame ranges for vodesfunc.apply_ranges (1-based RB_Target order)."))
    for index, (candidate, candidate_ranges) in enumerate(zip(candidates, ranges, strict=True), start=1):
        doc.add(tomlkit.nl())
        doc.add(tomlkit.comment(f"Target {index}: {_describe_target(candidate)}"))
        arr = tomlkit.array().multiline(True)
        arr.extend([list(r) for r in candidate_ranges])
        doc[f"target_{index}"] = arr
    return tomlkit.dumps(doc)


def _write_ranges(path: Path, candidates: Sequence[RescaleTarget], ranges: Sequence[Sequence[tuple[int, int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as handle:
        handle.write(_dump_ranges(candidates, ranges))
        handle.close()
        Path(handle.name).replace(path)


def _load_ranges(
    path: Path,
    clip: vs.VideoNode,
    expected_targets: int,
    func: FuncExcept,
) -> list[list[tuple[int, int]]]:
    try:
        data = _RangeFileAdapter.validate_python(tomllib.loads(path.read_text(encoding="utf-8")))
    except (tomllib.TOMLDecodeError, ValidationError) as err:
        raise CustomValueError(f"Invalid TOML range file '{path}': {err}", func) from err

    expected_keys = [f"target_{index}" for index in range(1, expected_targets + 1)]
    if set(data) != set(expected_keys):
        raise CustomValueError(
            f"Expected keys {', '.join(expected_keys)} in '{path}', got {', '.join(sorted(data)) or 'none'}.",
            func,
        )

    return [normalize_ranges(clip, data[key], exclusive=False) for key in expected_keys]
