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
import math
import re
import shutil
import subprocess  # nosec B404  fixed argument lists, no shell
from dataclasses import dataclass
from pathlib import Path

from scripts.lib.ffmpeg_run import run_tool


POSTER_WIDTH_PX = 360  # "the poster's 360 px rendition"
POSTER_OFFSET_FRAMES = 1  # the engine stamps the shown frame's own time; +-1 is the slack of ffmpeg's -ss on a float32 second
SOURCE_LUMA_SAMPLES = (
    12  # frames sampled over a video to learn whether it has any frame that is not dark
)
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
        done = run_tool([ffmpeg, *_BASE, *argv], timeout_s)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FfmpegError(f'ffmpeg could not finish: {type(exc).__name__}') from exc
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ['no message'])[-1]
        raise FfmpegError(f'ffmpeg exited {done.returncode}: {last}')


# --- poster ---------------------------------------------------------------------------------------


def reference_frame_argv(
    src: Path, t_s: float, out: Path, width: int = POSTER_WIDTH_PX
) -> list[str]:
    """The first frame of a video at or after ``t_s``, scaled to ``width`` wide (the poster's source frame by
    default). ``t_s`` keeps microseconds: an input ``-ss`` decodes and drops every frame before it
    (https://ffmpeg.org/ffmpeg.html#Main-options, ``-ss`` and ``-accurate_seek``), so a second rounded up to the
    millisecond lands past a frame stamped 0.041667 and returns the next one.

    The scale keeps full chroma (``full_chroma_int``, ``accurate_rnd``,
    https://ffmpeg.org/ffmpeg-scaler.html#Scaler-Options): without it swscale's RGB output carries chroma at half
    the output width, so the reference blurred colour detail the poster keeps and a true poster scored below the
    bar (gate w34d: av1/tos_08 0.948 at its own frame, 0.960 with full chroma)."""
    return [
        '-ss', f'{t_s:.6f}', '-i', str(src), '-frames:v', '1',
        '-vf', f'scale={width}:-2:flags=bicubic+accurate_rnd+full_chroma_int', str(out),
    ]  # fmt: skip


def ssim_argv(a: Path, b: Path, stats_file: Path) -> list[str]:
    """SSIM of two pictures, both scaled to one fixed box so the sizes agree. ``scale=W:-2`` is not enough: it
    rounds each height from its own aspect, so a 360x203 poster and a 360x202 frame came out 360x204 and
    360x202 and the ``ssim`` filter refused them (ffmpeg exit 234, build w26). Both get the same stretch, so
    the score still compares like with like.

    Both are also converted to limited-range ``yuv444p`` (``scale`` ``out_range=tv``,
    https://ffmpeg.org/ffmpeg-filters.html#scale-1): the ``ssim`` filter
    (https://ffmpeg.org/ffmpeg-filters.html#ssim) compares raw samples and a poster (full-range JPEG) and a
    frame (RGB PNG) otherwise reach it in whatever range each side was negotiated to. In full range a dark
    picture sits at the bottom of the scale and its small differences weigh most: the same pixels scored
    0.93 against themselves, and real posters whose frames matched 0.84 (build w32)."""
    box = f'scale={POSTER_WIDTH_PX}:{POSTER_WIDTH_PX}:out_range=tv,format=yuv444p'
    graph = f'[0:v]{box}[a];[1:v]{box}[b];[a][b]ssim=stats_file={stats_file}'
    return ['-i', str(a), '-i', str(b), '-lavfi', graph, '-f', 'null', '-']


@dataclass(frozen=True)
class PosterMeasure:
    """What one video's poster was compared with: the best SSIM over the source frames within
    ``POSTER_OFFSET_FRAMES`` of the poster's second, that frame's offset in frames (the engine's own time is 0; any other
    offset is evidence, not hidden), the poster's mean luma, and the brightest mean luma of the source's sampled frames
    (``None`` when it could not be measured)."""

    ssim: float | None
    offset_frames: int
    poster_luma: float | None
    source_max_luma: float | None


def candidate_times(t_s: float, frame_s: float) -> list[tuple[int, float]]:
    """``(offset in frames, second to seek)`` of the 3 source frames within ``POSTER_OFFSET_FRAMES`` of ``t_s``;
    a frame before the start of the video is left out. The seek is half a frame before each frame's time, so
    the first frame ffmpeg keeps (:func:`reference_frame_argv`) is the frame nearest that time whichever way
    its stamp rounds; the first frame seeks to 0."""
    span = range(-POSTER_OFFSET_FRAMES, POSTER_OFFSET_FRAMES + 1)
    return [
        (k, max(0.0, t_s + (k - 0.5) * frame_s)) for k in span if t_s + k * frame_s > -frame_s / 2
    ]


def best_candidate(scores: list[tuple[int, float]]) -> tuple[int, float]:
    """The ``(offset, ssim)`` with the highest SSIM; a tie goes to the offset nearest zero."""
    return max(scores, key=lambda s: (s[1], -abs(s[0])))


def luma_samples_argv(src: Path, duration_s: float, out_file: Path) -> list[str]:
    """Mean luma (``YAVG``) of ``SOURCE_LUMA_SAMPLES`` frames spread over a video, one per line of ``out_file``.
    The frames are converted to full range first (``scale`` ``in_range=auto:out_range=pc``, the source's own range tag read,
    https://ffmpeg.org/ffmpeg-filters.html#scale-1): ``signalstats`` reads raw samples, black is Y=16 in a
    limited-range video, and the poster is a full-range JPEG, so the bar compares like with like."""
    rate = SOURCE_LUMA_SAMPLES / max(duration_s, 0.1)
    graph = (
        f'fps={rate:.6f},scale=64:-2:in_range=auto:out_range=pc,signalstats,'
        f'metadata=mode=print:key=lavfi.signalstats.YAVG:file={out_file}'
    )
    return ['-i', str(src), '-vf', graph, '-an', '-f', 'null', '-']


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


def parse_luma_max(metadata_text: str) -> float | None:
    """The largest ``YAVG`` value of a ``metadata=mode=print`` file; ``None`` when it holds none."""
    values = [float(m.group('v')) for m in _YAVG.finditer(metadata_text)]
    return max(values) if values else None


# --- ffprobe: colour tags and media facts of a file the kit fetched --------------------------------------


def ffprobe_of(ffmpeg: str, explicit: str | None = None) -> str:
    """The ffprobe the kit runs: ``explicit`` (``--ffprobe``) when given; else the one beside the product's
    ffmpeg when that file is there; else the first ``ffprobe`` on the ``PATH``. The product's media image ships
    ``/opt/ffmpeg/ffmpeg`` alone, so a copy of it is run with the host's ffprobe (same ffmpeg family)."""
    if explicit:
        return explicit
    beside = Path(ffmpeg).with_name('ffprobe')
    if Path(ffmpeg).parent != Path() and beside.is_file():
        return str(beside)
    return shutil.which('ffprobe') or 'ffprobe'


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


CONTAINER_DATE_TAGS = ('creation_time', 'com.apple.quicktime.creationdate')


def container_tags_argv(path: Path) -> list[str]:
    """The container's own tags (``format_tags``): where a capture date is kept, if the file has one."""
    return ['-v', 'error', '-show_entries', 'format_tags', '-of', 'json', str(path)]


def parse_has_container_date(json_text: str) -> bool:
    """The container carries a capture date: a ``creation_time`` tag or the QuickTime ``creationdate`` tag
    with a value (tag names are case-insensitive)."""
    tags = json.loads(json_text).get('format', {}).get('tags') or {}
    return any(str(v).strip() for k, v in tags.items() if k.lower() in CONTAINER_DATE_TAGS)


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


# --- loudness (ebur128) ----------------------------------------------------------------------------------

SPEECH_MIN_LUFS = (
    -45.0
)  # a momentary loudness above this in a span means there is sound to cut through
SILENCE_LUFS = -70.0  # ebur128's absolute gate: below it nothing is audible


def loudness_argv(src: Path, start_s: float, duration_s: float, out_file: Path) -> list[str]:
    """Momentary loudness of ``duration_s`` of the audio from ``start_s``, written by ``ametadata`` to ``out_file``."""
    graph = f'ebur128=metadata=1,ametadata=mode=print:file={out_file}'
    return [
        '-ss', f'{start_s:.3f}', '-t', f'{duration_s:.3f}', '-i', str(src),
        '-vn', '-af', graph, '-f', 'null', '-',
    ]  # fmt: skip


def loudness_file_argv(src: Path, out_file: Path) -> list[str]:
    """Momentary loudness over the whole audio of ``src`` (https://ffmpeg.org/ffmpeg-filters.html#ebur128-1)."""
    graph = f'ebur128=metadata=1,ametadata=mode=print:file={out_file}'
    return ['-i', str(src), '-vn', '-af', graph, '-f', 'null', '-']


MOMENTARY_WINDOW_S = (
    0.4  # ebur128's momentary window: a value before it has filled reads low without a pause
)


def file_has_pause(curve: list[tuple[float, float]]) -> bool:
    """A pause anywhere: some momentary value (from the first full window on) at or below ``SPEECH_MIN_LUFS``."""
    return any(v <= SPEECH_MIN_LUFS for t, v in curve if t >= MOMENTARY_WINDOW_S)


def parse_momentary(text: str) -> list[tuple[float, float]]:
    """``(pts_time, momentary LUFS)`` pairs of an ``ametadata=mode=print`` file of ``ebur128=metadata=1``."""
    curve: list[tuple[float, float]] = []
    at = 0.0
    for line in text.splitlines():
        t = _PTS_TIME.search(line)
        if t:
            at = float(t.group('t'))
            continue
        m = _R128_M.search(line)
        if m:
            curve.append((at, float(m.group('v'))))
    return curve


def energy_mean_lufs(values: list[float]) -> float | None:
    """The loudness of the mean energy of momentary values (``-inf`` is silence); ``None`` with no value."""
    if not values:
        return None
    mean = sum(10.0 ** (v / 10.0) for v in values) / len(values)
    return 10.0 * math.log10(mean) if mean > 0 else float('-inf')


def loudness_near(curve: list[tuple[float, float]], t_s: float) -> float | None:
    """The momentary loudness of the curve point nearest ``t_s`` (``None`` for an empty curve)."""
    return min(curve, key=lambda p: abs(p[0] - t_s))[1] if curve else None


def music_below_speech_db(speech_lufs: float, mix_lufs: float) -> float:
    """How far below the clip's speech the music sits, from two loudness readings, in dB.

    The mix holds the speech and the ducked music, which do not correlate, so their energies add:
    ``music = mix - speech`` in energy. A mix no louder than the speech alone leaves no music to hear
    (reported as ``MUSIC_INAUDIBLE_DB``)."""
    music = 10.0 ** (mix_lufs / 10.0) - 10.0 ** (speech_lufs / 10.0)
    if music <= 0.0:
        return MUSIC_INAUDIBLE_DB
    return min(MUSIC_INAUDIBLE_DB, speech_lufs - 10.0 * math.log10(music))


MUSIC_INAUDIBLE_DB = 99.0


# --- the judge's rubric for a highlight ------------------------------------------------------------------

HIGHLIGHT_RUBRIC = f"""\
You are shown the frames of one highlight clip of a home video (the start, the middle and the end of the
span), and two numbers: the loudness of the sound at the first and the last second of the span (LUFS,
momentary; {SILENCE_LUFS:g} or lower is silence; above {SPEECH_MIN_LUFS:g} there is sound). A loudness of null (with a
loud_note of "no audio stream") means the clip has no sound track: nothing was measured, so it is not quiet and
not loud; judge it on the frames alone. Each row also says cut_rule_applies. Answer three questions about this clip only.

1. subject_in_view: is there a clear subject (a person, an animal or an object the shot is about) in view in
   the frames? true or false.
2. blurred: is the picture blurred (motion blur or out of focus) so that the subject is hard to see in
   more than one of the frames? true or false.
3. cut_mid_word: if the sound at the start or the end of the span is above {SPEECH_MIN_LUFS:g} LUFS, does the clip begin or
   end in the middle of speech or of a sound? true or false; null when the sound at both ends is silence or the clip has no audio.
   Where cut_rule_applies is false, cut_mid_word must be null (not applicable): the file has no pause and no
   speech cues anywhere (continuous ambient sound), so no span could end in a gap and the item cannot be judged.

Write one JSON object per clip on its own line: {{"id": "<id of the sheet row>", "subject_in_view": true,
"blurred": false, "cut_mid_word": null}}. Do not name anyone. Do not add keys.
"""
ANSWER_KEYS = ('id', 'subject_in_view', 'blurred', 'cut_mid_word')


def cut_mid_word_of(answer: dict[str, object], row: dict[str, object]) -> object:
    """The judge's ``cut_mid_word``, or null where the sheet row says the rule does not apply (the kit decides
    applicability from its measurements, not the judge)."""
    return answer['cut_mid_word'] if row['cut_rule_applies'] else None


def good_by_rubric(answer: dict[str, object]) -> bool:
    """A highlight is good: a subject in view, not blurred, and not cut mid-word (null counts as not cut)."""
    return (
        bool(answer['subject_in_view'])
        and not answer['blurred']
        and answer['cut_mid_word'] is not True
    )


def answer_problems(answers: list[dict[str, object]], sheet_ids: list[str]) -> list[str]:
    """What is wrong with the judge's file: a missing or repeated id, an unknown id, a key left out or not
    a true/false (``cut_mid_word`` may also be null)."""
    problems: list[str] = []
    ids = [a.get('id') for a in answers]
    problems += [f'no answer for {i}' for i in sheet_ids if i not in ids]
    problems += [f'unknown id {i}' for i in ids if i not in sheet_ids]
    problems += [f'id {i} answered twice' for i in set(ids) if ids.count(i) > 1]
    for a in answers:
        for key in ANSWER_KEYS[1:]:
            ok = key in a and (
                isinstance(a[key], bool) or (key == 'cut_mid_word' and a[key] is None)
            )
            if not ok:
                problems.append(f'id {a.get("id")}: "{key}" is missing or not true or false')
    return problems
