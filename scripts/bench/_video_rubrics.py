"""The ffmpeg-side checks and the vision rubrics of the video evaluation kit (``library_eval_video.py``).

Python opens no picture and decodes no frame: a frame, a similarity or a loudness comes from the ffmpeg CLI
of the product (jellyfin-ffmpeg; the kit's ``--ffmpeg``) through its own filters, read from a file the
filter writes (https://ffmpeg.org/ffmpeg-filters.html):

* ``ssim`` with ``stats_file`` (one ``n:<frame> Y:.. U:.. V:.. All:<mean> (<db>)`` line per frame pair);
* ``signalstats`` then ``metadata=mode=print:key=lavfi.signalstats.YAVG:file=`` (mean luma, 0 to 255);
* ``ebur128=metadata=1`` then ``ametadata=mode=print:file=`` (``lavfi.r128.M`` momentary loudness per
  ``pts_time``), never ffmpeg's stderr: the product's runner keeps only a 64 KiB stderr tail.

This module builds the argument lists and parses those files. The one place that runs a child program is
``run_ffmpeg`` (fixed argument list, no shell, bounded by a timeout).
"""

from __future__ import annotations

import json
import re
import subprocess  # nosec B404  fixed argument lists, no shell
from pathlib import Path


POSTER_WIDTH_PX = 360  # "the poster's 360 px rendition"
FFMPEG_TIMEOUT_S = 300.0
_BASE = ('-hide_banner', '-loglevel', 'error', '-y', '-nostdin')
_SSIM_ALL = re.compile(r'\bAll:(?P<all>-?\d+(?:\.\d+)?)')
_YAVG = re.compile(r'lavfi\.signalstats\.YAVG=(?P<v>-?\d+(?:\.\d+)?)')
_R128_M = re.compile(r'lavfi\.r128\.M=(?P<v>-?\d+(?:\.\d+)?|-?inf)')
_PTS_TIME = re.compile(r'pts_time:(?P<t>\d+(?:\.\d+)?)')


class FfmpegError(RuntimeError):
    """ffmpeg exited non-zero, timed out or could not start; the message carries its last stderr line."""


def run_ffmpeg(ffmpeg: str, argv: list[str], timeout_s: float = FFMPEG_TIMEOUT_S) -> None:
    """Run ``ffmpeg <base flags> <argv>`` and wait at most ``timeout_s``; a failure raises ``FfmpegError``."""
    try:
        done = subprocess.run(  # nosec B603  fixed argument list, no shell, paths made by the kit
            [ffmpeg, *_BASE, *argv], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FfmpegError(f'ffmpeg could not finish: {type(exc).__name__}') from exc
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ['no message'])[-1]
        raise FfmpegError(f'ffmpeg exited {done.returncode}: {last}')


# --- poster ---------------------------------------------------------------------------------------


def reference_frame_argv(src: Path, t_s: float, out: Path) -> list[str]:
    """One frame of the original at ``t_s``, scaled to ``POSTER_WIDTH_PX`` wide (the poster's source frame)."""
    return [
        '-ss', f'{t_s:.3f}', '-i', str(src), '-frames:v', '1',
        '-vf', f'scale={POSTER_WIDTH_PX}:-2', str(out),
    ]  # fmt: skip


def ssim_argv(a: Path, b: Path, stats_file: Path) -> list[str]:
    """SSIM of two pictures, both scaled to the poster width first so the sizes agree."""
    graph = (
        f'[0:v]scale={POSTER_WIDTH_PX}:-2[a];[1:v]scale={POSTER_WIDTH_PX}:-2[b];'
        f'[a][b]ssim=stats_file={stats_file}'
    )
    return ['-i', str(a), '-i', str(b), '-lavfi', graph, '-f', 'null', '-']


def luma_argv(picture: Path, out_file: Path) -> list[str]:
    """Mean luma (``YAVG``) of a picture, written to ``out_file`` by ``metadata=mode=print``."""
    graph = f'signalstats,metadata=mode=print:key=lavfi.signalstats.YAVG:file={out_file}'
    return ['-i', str(picture), '-vf', graph, '-f', 'null', '-']


def parse_ssim_all(stats_text: str) -> float | None:
    """The mean of the ``All:`` values of an ssim stats file; ``None`` when it holds no frame."""
    values = [float(m.group('all')) for m in _SSIM_ALL.finditer(stats_text)]
    return sum(values) / len(values) if values else None


def parse_luma(metadata_text: str) -> float | None:
    """The mean of the ``YAVG`` values of a ``metadata=mode=print`` file; ``None`` when it holds none."""
    values = [float(m.group('v')) for m in _YAVG.finditer(metadata_text)]
    return sum(values) / len(values) if values else None


# --- ffprobe: colour tags and media facts of a file the kit fetched --------------------------------------


def ffprobe_of(ffmpeg: str) -> str:
    """The ffprobe that sits beside the product's ffmpeg (jellyfin-ffmpeg ships both); ``ffprobe`` on a bare name."""
    path = Path(ffmpeg)
    return str(path.with_name('ffprobe')) if path.parent != Path() else 'ffprobe'


def run_ffprobe(ffprobe: str, argv: list[str], timeout_s: float = FFMPEG_TIMEOUT_S) -> str:
    """Run ffprobe with ``argv`` and return its stdout (JSON); a failure raises ``FfmpegError``."""
    try:
        done = subprocess.run(  # nosec B603  fixed argument list, no shell, paths made by the kit
            [ffprobe, *argv], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FfmpegError(f'ffprobe could not finish: {type(exc).__name__}') from exc
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ['no message'])[-1]
        raise FfmpegError(f'ffprobe exited {done.returncode}: {last}')
    return done.stdout


def colour_argv(path: Path) -> list[str]:
    """The colour tags of the first video stream."""
    entries = 'stream=color_space,color_transfer,color_primaries'
    return [
        '-v',
        'error',
        '-select_streams',
        'v:0',
        '-show_entries',
        entries,
        '-of',
        'json',
        str(path),
    ]


def parse_colour(json_text: str) -> tuple[str | None, str | None, str | None]:
    """(space, transfer, primaries) of ffprobe's first stream; ``None`` for a tag the stream does not carry."""
    streams = json.loads(json_text).get('streams') or [{}]
    return (
        streams[0].get('color_space'),
        streams[0].get('color_transfer'),
        streams[0].get('color_primaries'),
    )


def is_bt709(colour: tuple[str | None, str | None, str | None]) -> bool:
    """SDR output of a transcode: all three tags say BT.709 (Rec. 709)."""
    return all(tag == 'bt709' for tag in colour)


def media_argv(path: Path) -> list[str]:
    """Duration, and the type and width of each stream."""
    return [
        '-v', 'error', '-show_entries', 'format=duration:stream=codec_type,width,r_frame_rate',
        '-of', 'json', str(path),
    ]  # fmt: skip


def parse_media(json_text: str) -> dict[str, float | int | None]:
    """``duration_s``, widest video ``width_px`` and ``audio_streams`` from ffprobe's JSON."""
    data = json.loads(json_text)
    streams = data.get('streams', [])
    duration = data.get('format', {}).get('duration')
    widths = [s['width'] for s in streams if s.get('codec_type') == 'video' and s.get('width')]
    return {
        'duration_s': float(duration) if duration is not None else None,
        'width_px': max(widths) if widths else None,
        'audio_streams': sum(1 for s in streams if s.get('codec_type') == 'audio'),
    }
