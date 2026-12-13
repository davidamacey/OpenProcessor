"""Video set V: ffmpeg argument lists and the runner (pure builders; the product's ffmpeg).

Every builder ends with `NO_SOURCE_EXTRAS` (`-map_chapters -1 -dn`) after its last input: a derived clip carries no
chapter track of its source film, which made `qtdemux` drop the video as a preview.
"""

from __future__ import annotations

import re
from typing import Final

from scripts.datasets._common import FetchError
from scripts.datasets._video_set_v_core import MOTION_CLIP_S
from scripts.lib.ffmpeg_run import run_tool


DERIVE_TIMEOUT_S: Final = 3600


DEFAULT_FONT: Final = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


AV1_ENCODERS: Final = {
    'libsvtav1': ['-c:v', 'libsvtav1', '-crf', '35', '-preset', '8'],
    'libaom-av1': [
        '-c:v',
        'libaom-av1',
        '-crf',
        '35',
        '-b:v',
        '0',
        '-cpu-used',
        '6',
        '-row-mt',
        '1',
    ],
    'librav1e': ['-c:v', 'librav1e', '-qp', '100', '-speed', '8'],
}


H264 = ['-c:v', 'libx264', '-preset', 'medium', '-crf', '23', '-pix_fmt', 'yuv420p']


AAC = ['-c:a', 'aac', '-b:a', '128k', '-ac', '2']


HDR10_X265 = (
    'hdr10=1:hdr10-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:'
    'master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):'
    'max-cll=1000,400:log-level=error'
)


PLANTED_STRINGS: Final = (
    'MAIN STREET', 'EXIT 14', 'WELCOME TO BRIGHTON BEACH', 'HAPPY BIRTHDAY EMMA', 'CAFE LUNA', 'PARKING LEVEL 3',
    'GOAL 2 0', 'ROYAL BLUE HOTEL', 'NO ENTRY', 'BUS STATION', 'FRESH BREAD', 'SUMMER SALE 40 PERCENT',
    'PLATFORM 9', 'OPEN DAILY 9 TO 5', 'KIDS ZONE', 'HARBOUR VIEW', 'BOOK FAIR 2026', 'CHRISTMAS MARKET',
    'LAKESIDE TRAIL', 'MUSEUM OF SCIENCE', 'SPEED LIMIT 30', 'GRAND OPENING', 'FERRY TO ISLAND',
    'WINTER FESTIVAL', 'PIZZA AND PASTA', 'SKI RENTAL', 'CONCERT HALL B', 'DOG PARK', 'TOWN SQUARE',
    'LOST AND FOUND',
)  # fmt: skip


BASE: Final = ['-hide_banner', '-nostdin', '-y', '-loglevel', 'error']


# Output options, so they sit after the last ``-i`` of every builder: a derived clip must not inherit the source film's
# chapter track (``qtdemux`` then drops the video as a "preview") or its data streams.
NO_SOURCE_EXTRAS: Final = ['-map_chapters', '-1', '-dn']


def phone_h264(src: str, out: str, threads: int) -> list[str]:
    scale = 'scale=w=1920:h=1080:force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30'
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', scale, *H264, *AAC,
            '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def phone_hevc(src: str, out: str, threads: int) -> list[str]:
    scale = 'scale=w=1920:h=1080:force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30'
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', scale, '-c:v', 'libx265', '-preset', 'fast',
            '-crf', '26', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1', '-x265-params', 'log-level=error', *AAC,
            '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def pick_av1_encoder(encoder_listing: str) -> str:
    """The first AV1 encoder of the build, in the order SVT-AV1, libaom, rav1e (read from ``ffmpeg -encoders``)."""
    for name in AV1_ENCODERS:
        if re.search(rf'^\s*V\S*\s+{re.escape(name)}\b', encoder_listing, re.MULTILINE):
            return name
    raise FetchError('this ffmpeg build has no AV1 encoder (libsvtav1, libaom-av1, librav1e)')


def av1_1080p(
    src: str, start_s: float, length_s: float, out: str, encoder: str, threads: int
) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1920:1080:flags=lanczos', *AV1_ENCODERS[encoder], '-pix_fmt', 'yuv420p', *AAC,
            '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def rot90(src: str, out: str) -> list[str]:
    """``-display_rotation`` is an input option: it sets the display matrix, the pictures are copied as they are."""
    return [*BASE, '-display_rotation', '90', '-i', src, '-c', 'copy', *NO_SOURCE_EXTRAS, out]


def fps60(src: str, out: str, threads: int) -> list[str]:
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', 'fps=60', *H264, '-c:a', 'copy',
            '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


DASHCAM_VF: Final = (
    'scale=1920:1080:force_original_aspect_ratio=decrease:force_divisible_by=2,'
    'pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30'
)
#: Closed 2 s GOPs at 30 fps: an IDR every 60 frames and no scene-cut keyframe between them (x264 ``keyint``,
#: ``min-keyint``, ``scenecut``; ffmpeg-codecs, "libx264").
CLOSED_GOPS: Final = [
    '-g',
    '60',
    '-keyint_min',
    '60',
    '-sc_threshold',
    '0',
    '-x264-params',
    'open-gop=0',
]


def dashcam_h264(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    """A dash-camera-like file for the video burn-in (plan 15 section 4.11): 1920x1080 at 30 fps, Main profile, no
    B-frames, closed 2 s GOPs, AAC; 60 s for ``dashcam_h264``, 600 s for ``dashcam_h264_long``."""
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', DASHCAM_VF, '-c:v', 'libx264', '-preset', 'medium', '-crf', '23', '-pix_fmt', 'yuv420p',
            '-profile:v', 'main', '-bf', '0', *CLOSED_GOPS, *AAC, '-movflags', '+faststart',
            '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def open_gop_h264(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    """x264 with ``open-gop=1`` and B-frames: its later keyframes are not IDRs and pictures after them refer back
    across them, so the burn-in must take the full path (``open_gop``)."""
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1280:-2,fps=30', *H264, '-bf', '3', '-g', '60', '-x264-params', 'open-gop=1', *AAC,
            '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


#: Every seventh frame of a 30 fps stream dropped and the rest kept at their times: most frames 1/30 s apart, some
#: 2/30 s (ffmpeg-filters, "select"; ``-fps_mode passthrough`` keeps the gaps instead of filling them).
VFR_SELECT: Final = "select='not(eq(mod(n,7),3))'"


def vfr_h264(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    """Irregular frame times kept as they are (``-fps_mode passthrough``), so the burn-in must take the full path
    (``variable_frame_rate``)."""
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-map', '0:v:0', '-an',
            '-vf', f'scale=1280:-2,fps=30,{VFR_SELECT}', *H264, '-fps_mode', 'passthrough',
            '-movflags', '+faststart', '-threads', str(threads),
            *NO_SOURCE_EXTRAS, out]  # fmt: skip


def uhd4k(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-an', '-vf', 'scale=3840:2160:flags=lanczos',
            '-c:v', 'libx265', '-preset', 'fast', '-crf', '28', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1',
            '-x265-params', 'log-level=error', '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def hdr10_excerpt(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-an', '-vf', 'scale=1920:-2:flags=lanczos',
            '-c:v', 'libx265', '-preset', 'medium', '-crf', '22', '-pix_fmt', 'yuv420p10le',
            '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv',
            '-tag:v', 'hvc1', '-x265-params', HDR10_X265, '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def drawtext_filter(textfile: str, font: str, start_s: float, end_s: float) -> str:
    """``textfile`` keeps the string out of the filtergraph escaping; ``expansion=none`` prints ``%`` as it is."""
    return (
        f'drawtext=fontfile={font}:textfile={textfile}:expansion=none:fontsize=h/12:fontcolor=white:box=1:'
        f"boxcolor=black@0.6:boxborderw=12:x=(w-text_w)/2:y=h-2*th:enable='between(t,{start_s:g},{end_s:g})'"
    )


def burned_text(
    src: str, textfile: str, font: str, span: tuple[float, float], out: str, threads: int
) -> list[str]:
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', drawtext_filter(textfile, font, *span), *H264,
            '-c:a', 'copy', '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def mov_text(
    src: str, start_s: float, length_s: float, srt: str, out: str, threads: int
) -> list[str]:
    """Video from ``src``; the cues are an SRT already shifted to the window, so no subtitle seek is relied on."""
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-i', srt, '-map', '0:v:0', '-map', '0:a:0?',
            '-map', '1:0', '-vf', 'scale=1280:-2', *H264, *AAC, '-c:s', 'mov_text', '-metadata:s:s:0', 'language=eng',
            '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def sidecar_video(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1280:-2', *H264, *AAC, '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def speech(clip: str, flac: str, out: str, threads: int) -> list[str]:
    """The picture loops until the utterance ends, so the transcript is the whole sound of the file."""
    return [*BASE, '-stream_loop', '-1', '-i', clip, '-i', flac, '-map', '0:v:0', '-map', '1:a:0', '-vf',
            'scale=1280:-2', *H264, *AAC, '-shortest', '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def run_ffmpeg(ffmpeg: str, args: list[str]) -> None:
    done = run_tool([ffmpeg, *args], DERIVE_TIMEOUT_S)
    if done.returncode != 0:
        raise FetchError(f'ffmpeg failed ({done.returncode}) for {args[-1]}: {done.stderr[-400:]}')


def motion_clip(src: str, start_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{MOTION_CLIP_S:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1280:-2', *H264, *AAC, '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip


def live_clip(src: str, start_s: float, out: str, threads: int) -> list[str]:
    """An iPhone-like clip: HEVC tagged ``hvc1`` in a QuickTime file, with sound."""
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{MOTION_CLIP_S:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1280:-2', '-c:v', 'libx265', '-preset', 'fast', '-crf', '26', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1',
            '-x265-params', 'log-level=error', *AAC, '-movflags', '+faststart', '-threads', str(threads), *NO_SOURCE_EXTRAS, out]  # fmt: skip
