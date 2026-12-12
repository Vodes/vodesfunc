from jetpytools import SoftRange, normalize_ranges_to_list, normalize_list_to_ranges
from vstools import (
    finalize_clip,
    Keyframes,
    get_depth,
    vs,
    FrameRangesN,
    FrameRangeN,
)
from muxtools import get_executable, PathLike, VideoFile, warn, make_output, ensure_path_exists, info, debug
from muxtools.utils.dataclass import allow_extra, dataclass as pydantic_dataclass
from vsmuxtools.video.encoders import FFMpegEncoder
from wakepy import keep
from dataclasses import dataclass
import shlex
import subprocess
import json
from fractions import Fraction
from pathlib import Path

__all__ = ["find_spikes"]


@pydantic_dataclass(config=allow_extra)
class NVENC_H265(FFMpegEncoder):
    """
    Uses ffmpeg to encode clip to a h265 stream via nvenc.

    :param settings:        Encoder settings passed to ffmpeg as a CLI string.
    :param hdr10:           Preserve available static HDR10 metadata, supply explicit HDR10Metadata, or disable with False.
    """

    settings: str = ""

    def _pixfmt_for_clip(self, clip: vs.VideoNode) -> str:
        pix_fmt = super()._pixfmt_for_clip(clip)
        if pix_fmt == "yuv420p10le":
            return "p010le"
        return pix_fmt

    @keep.running
    def encode(self, clip: vs.VideoNode, outfile: PathLike | None = None) -> VideoFile:
        if get_depth(clip) > 10:
            warn("This encoder does not support a bit depth over 10.\nClip will be dithered to 10 bit.", self)
            clip = finalize_clip(clip, 10)

        out = make_output("encoded_nvenc", "mkv", user_passed=outfile)

        input_args, prop_args = self.input_args(clip)
        settings_args = shlex.split(self.settings) if self.settings else []
        custom_args = self.get_custom_args()
        args = self._default_args() + input_args + ["-c:v", "hevc_nvenc"] + prop_args + settings_args + custom_args
        args.append(str(out))

        process = subprocess.Popen(args, stdin=subprocess.PIPE)
        self.update_process_affinity(process.pid)
        assert process.stdin
        clip.output(process.stdin, y4m=True)
        process.communicate()

        enc_settings = self.get_mediainfo_settings(settings_args + custom_args, False)
        return VideoFile(out, tags=dict(ENCODER="ffmpeg hevc_nvenc", ENCODER_SETTINGS=enc_settings))


@dataclass
class Framedata:
    frame: int
    frame_time: float
    frame_size: float


def fetch_frames_with_sizes(fileIn: Path, fps: Fraction) -> list[Framedata]:
    """
    Extracts frame info with ffprobe
    """
    bitrate_data = list[Framedata]()
    current_frame = 0
    command = [
        get_executable("ffprobe"),
        "-show_entries",
        "packet=size,duration_time,pts_time",
        "-select_streams",
        "v",
        "-print_format",
        "json=compact=1",
        str(fileIn),
    ]
    out = subprocess.run(command, capture_output=True, text=True, universal_newlines=True)
    output = out.stdout + out.stderr
    for line in output.splitlines():
        if len(line) == 0:
            break
        if len(line) > 0 and line[-1] == ",":
            line = line[:-1]

        if "pts_time" in line:
            try:
                decoded = json.loads(line)
            except:
                print(line)
                raise Exception

            frame_bitrate = (float(decoded.get("size")) * 8 / 1000) * fps
            frame_time = float(decoded.get("pts_time"))
            bitrate_data.append(Framedata(current_frame, frame_time, frame_bitrate))
            current_frame += 1

    return bitrate_data


def split_by_keyframes(data: list[Framedata], clip: vs.VideoNode) -> list[list[Framedata]]:
    """
    Search for scene changes and divide framedata into chunks that start with one.
    """
    keyframes = Keyframes.from_clip(clip)
    chunks = []
    current_chunk = []

    for item in data:
        if item.frame in keyframes:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = [item]
        else:
            current_chunk.append(item)

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def read_ranges_bookmarks(fileIn: Path) -> FrameRangesN:
    ranges = list[FrameRangeN]()
    with open(fileIn, "r", encoding="utf-8") as reader:
        line = reader.readline()
        ints = [int(it.strip()) for it in line.split(",")]
        for range_start in ints[0::2]:
            ranges.append((range_start, ints[ints.index(range_start) + 1]))

    return ranges


def find_spikes(
    clip: vs.VideoNode,
    threshold: int = 11500,
    nvenc_settings: str = "-preset p3 -rc vbr -multipass qres -b:v 6M -maxrate:v 22M",
    print_ranges: bool = False,
    export_file: None | PathLike = None,
    ignore_existing: bool = False,
) -> FrameRangesN:
    """
    Encodes a clip with nvenc hevc and analyzes the bitrate averages between scene changes to find spikes.

    :param clip:            Clip to encode
    :param threshold:       Bitrate threshold to add to ranges (in kbps, I think)
    :param nvenc_settings:  Settings to use for the encoder
    :param print_ranges:    If you want to print the ranges with corresponding bitrates
    :param export_file:     Export the ranges to a bookmarks file with the given name. None to disable.
    :param ignore_existing: Run again and overwrite the exported file if it exists. By default it won't run again.
    """
    out_file: Path | None = None
    if export_file:
        out_file = make_output(export_file, "bookmarks", user_passed=export_file)
        if out_file.exists():
            if ignore_existing:
                out_file.unlink(True)
            else:
                return read_ranges_bookmarks(out_file)

    ranges: list[SoftRange] = []
    info("Encoding clip using nvenc...", find_spikes)
    temp_encode = NVENC_H265(nvenc_settings).encode(clip, "temp_nvenc")
    encoded_file = ensure_path_exists(temp_encode.file, find_spikes)
    info("Extracting frame data...", find_spikes)
    framedata = fetch_frames_with_sizes(encoded_file, Fraction(clip.fps_num, clip.fps_den))
    info("Finding scene changes...")
    chunks = split_by_keyframes(framedata, clip)
    encoded_file.unlink(True)

    for chunk in chunks:
        size_all: float = 0.0
        for data in chunk:
            size_all += data.frame_size
        avg = size_all / len(chunk)
        if avg > threshold:
            ranges.append((chunk[0].frame, chunk[-1].frame))
            if print_ranges:
                debug(f"Frames {chunk[0].frame} - {chunk[-1].frame}: {round(avg, 2)} kbps", find_spikes)

    # To make the ranges not have single frame outliers
    ranges_int = normalize_ranges_to_list(ranges)
    final_ranges = normalize_list_to_ranges(ranges_int)

    if out_file is not None:
        out_file.parent.mkdir(exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as writer:
            all_nums = list[int]()
            for start, end in final_ranges:
                all_nums.extend([start, end])
            writer.write(", ".join([str(it) for it in all_nums]))

    return final_ranges
