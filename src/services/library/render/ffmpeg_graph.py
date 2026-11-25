"""The FFmpeg filtergraph of a slideshow render, built from a timeline, with no picture read.

Python never decodes a photo (``tests/library/test_no_python_pixels.py``): every shot is a file the
engine cut (``crops.py``) and this module only writes the arguments and the graph FFmpeg runs on them.
Filters used, from https://ffmpeg.org/ffmpeg-filters.html (FFmpeg 7.1): ``zoompan`` (``d`` is the
number of output frames made from one input image), ``xfade`` (both inputs must share size, pixel
format, frame rate and timebase; ``offset`` is where the fade starts on the first input), ``concat``,
``overlay``, ``gblur``, ``pad`` and ``scale``.

Time is whole frames. The layout is the timeline's (``src/domain/memory_timeline.py``): the items abut
and a dissolve of ``transition_s`` starts at the item's start and blends the previous picture into it.
So a clip is its item's picture until the next item starts, plus the next dissolve's length (the
picture keeps moving under the fade-in of the next one). Clips joined by a cut are ``concat``-ed into a
run; runs are joined by ``xfade`` at the start of the next run's first item. The title card is a clip
joined to the first item by that item's transition; the end card follows the last item by a cut.

A shot is one of two kinds, decided by ``framing.fits_preset`` (``ASPECT_TOLERANCE`` is read there,
never copied): a crop of the preset's aspect moved and zoomed by ``zoompan`` between its two rectangles
inside the file the engine cut for their union; or, when a rectangle is not a crop of the preset's
aspect, the whole photo on a blurred copy of itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Final, Literal

from src.domain.framing import ASPECT_TOLERANCE, PRESET_ASPECT, fits_preset


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.memory_timeline import Preset, Rect

PRESET_SIZE: Final[dict[str, tuple[int, int]]] = {
    'landscape_1080p': (1920, 1080),
    'portrait_1080p': (1080, 1920),
    'square_1080p': (1080, 1080),
}
CROP_OVERSAMPLE: Final = 1.12
"""A shot's file is cut at this times the output's long side, so the deepest zoom (1.12) stays sharp."""
OVERSAMPLE: Final = 2
"""``zoompan`` places its window on whole input pixels; the file is scaled up by this first so the
motion does not step visibly."""
BLUR_SIGMA: Final = 40
_BOX_DECIMALS: Final = 4
"""The derived-file key writes a box with four decimals (chapter 1 ``INTERFACE.md`` section 7)."""
AUDIO_BITRATE: Final = '192k'
CPU_ARGS: Final = ('-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20')
HARDWARE_ARGS: Final = (
    '-c:v',
    'h264_nvenc',
    '-preset',
    'p5',
    '-rc',
    'vbr',
    '-cq',
    '21',
    '-b:v',
    '0',
)
Encoder = Literal['hardware', 'cpu']


@dataclass(frozen=True)
class CardInput:
    """A title or end card: the picture drawn for it and how long it shows (seconds)."""

    image: str
    duration_s: float


@dataclass(frozen=True)
class ShotInput:
    """One item of the timeline with its file.

    ``image`` is the file the engine cut for ``crop_box`` (:func:`shot_crop_box`); for a blurred fill
    it is the whole photo. ``overlay`` is the transparent picture of the shot's chapter title and
    caption, if it has either.
    """

    image: str
    start_s: float
    duration_s: float
    transition: Literal['cut', 'dissolve']
    transition_s: float
    from_: Rect
    to: Rect
    photo_aspect: float
    crop_box: Rect
    overlay: str | None = None


@dataclass(frozen=True)
class MusicInput:
    path: str
    start_s: float
    gain_db: float
    fade_in_s: float
    fade_out_s: float


@dataclass(frozen=True)
class BuiltGraph:
    """What FFmpeg is given: the inputs (each its option words), the filtergraph, the labels to map
    and the length of the video in seconds."""

    inputs: tuple[tuple[str, ...], ...]
    filter_complex: str
    video_label: str
    audio_label: str | None
    total_s: float
    fps: int


def needs_fill(shot_from: Rect, shot_to: Rect, photo_aspect: float, preset: Preset) -> bool:
    """Whether a shot is the whole photo on a blurred fill: a rectangle of it is not a crop of the
    preset's aspect, past ``ASPECT_TOLERANCE``."""
    return not (
        fits_preset(shot_from, photo_aspect, preset) and fits_preset(shot_to, photo_aspect, preset)
    )


def shot_crop_box(shot_from: Rect, shot_to: Rect) -> Rect:
    """The box of the file a motion shot needs: the union of its two rectangles, widened to the four
    decimals of the derived-file key (outward, so both rectangles stay inside)."""
    scale = 10**_BOX_DECIMALS
    return (
        math.floor(min(shot_from[0], shot_to[0]) * scale) / scale,
        math.floor(min(shot_from[1], shot_to[1]) * scale) / scale,
        math.ceil(max(shot_from[2], shot_to[2]) * scale) / scale,
        math.ceil(max(shot_from[3], shot_to[3]) * scale) / scale,
    )


def crop_max_side(preset: Preset) -> int:
    """The ``max_side`` a shot's file is cut at for a preset."""
    return math.ceil(CROP_OVERSAMPLE * max(PRESET_SIZE[preset]))


def _n(value: float) -> str:
    return f'{value:.9f}'.rstrip('0').rstrip('.') or '0'


def _frames(seconds: float, fps: int) -> int:
    return round(seconds * fps)


@dataclass
class _Clip:
    kind: Literal['title', 'shot', 'end']
    index: int
    t0: int
    base: int
    fade: int = 0
    pad: int = 0

    @property
    def length(self) -> int:
        return self.base + self.pad

    @property
    def label(self) -> str:
        return f'c{self.t0}_{self.kind}{self.index}'


def _plan(
    shots: Sequence[ShotInput], fps: int, title: CardInput | None, end: CardInput | None
) -> list[_Clip]:
    starts = [_frames(s.start_s, fps) for s in shots]
    clips: list[_Clip] = []
    if title is not None:
        clips.append(_Clip('title', 0, 0, max(starts[0], 1)))
    for i, shot in enumerate(shots):
        until = starts[i + 1] if i + 1 < len(shots) else starts[i] + _frames(shot.duration_s, fps)
        clips.append(_Clip('shot', i, starts[i], max(until - starts[i], 1)))
    if end is not None:
        last = clips[-1]
        clips.append(_Clip('end', 0, last.t0 + last.base, max(_frames(end.duration_s, fps), 1)))
    for before, clip in pairwise(clips):
        if clip.kind != 'shot' or shots[clip.index].transition != 'dissolve':
            continue
        wanted = _frames(shots[clip.index].transition_s, fps)
        clip.fade = min(max(wanted, 1), before.base, clip.base)
        before.pad = clip.fade
    return clips


def _window(rect: Rect, box: Rect, photo_aspect: float, target: float) -> tuple[float, ...]:
    """``rect`` as fractions of the padded file: ``(x0, y0, width, height)``.

    ``zoompan`` shows windows of the file's own aspect, so a file whose aspect is not the preset's is
    padded (centred) to it first; the pad is never inside a window, because ``rect`` is inside ``box``.
    """
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0, y0 = (rect[0] - box[0]) / bw, (rect[1] - box[1]) / bh
    w, h = (rect[2] - rect[0]) / bw, (rect[3] - rect[1]) / bh
    file_aspect = bw / bh * photo_aspect
    if abs(file_aspect / target - 1) <= ASPECT_TOLERANCE:
        return x0, y0, w, h
    if file_aspect > target:
        k = target / file_aspect
        return x0, 0.5 + (y0 - 0.5) * k, w, h * k
    k = file_aspect / target
    return 0.5 + (x0 - 0.5) * k, y0, w * k, h


def _pad_filter(box: Rect, photo_aspect: float, target: float) -> str:
    file_aspect = (box[2] - box[0]) / (box[3] - box[1]) * photo_aspect
    if abs(file_aspect / target - 1) <= ASPECT_TOLERANCE:
        return ''
    if file_aspect > target:
        return f"pad=w=iw:h='ceil(iw/{_n(target)}/2)*2':x=0:y='(oh-ih)/2',"
    return f"pad=w='ceil(ih*{_n(target)}/2)*2':h=ih:x='(ow-iw)/2':y=0,"


def _motion_chain(src: str, shot: ShotInput, preset: Preset, fps: int, n: int) -> str:
    target = PRESET_ASPECT[preset]
    size = PRESET_SIZE[preset]
    a = _window(shot.from_, shot.crop_box, shot.photo_aspect, target)
    b = _window(shot.to, shot.crop_box, shot.photo_aspect, target)
    ramp = f'on/{max(n - 1, 1)}'
    z = f'1/({_n(a[2])}+({_n(b[2] - a[2])})*{ramp})'
    x = f'iw*({_n(a[0])}+({_n(b[0] - a[0])})*{ramp})'
    y = f'ih*({_n(a[1])}+({_n(b[1] - a[1])})*{ramp})'
    return (
        f'[{src}]{_pad_filter(shot.crop_box, shot.photo_aspect, target)}'
        f'scale=iw*{OVERSAMPLE}:ih*{OVERSAMPLE}:flags=bicubic,'
        f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={size[0]}x{size[1]}:fps={fps},"
        'setsar=1,format=yuv420p'
    )


def _fill_chain(src: str, tag: str, size: tuple[int, int], fps: int, n: int) -> str:
    w, h = size
    return (
        f'[{src}]split=2[bg{tag}][fg{tag}];'
        f'[bg{tag}]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},'
        f'gblur=sigma={BLUR_SIGMA}[bgb{tag}];'
        f'[fg{tag}]scale={w}:{h}:force_original_aspect_ratio=decrease[fgs{tag}];'
        f'[bgb{tag}][fgs{tag}]overlay=x=(main_w-overlay_w)/2:y=(main_h-overlay_h)/2,'
        f'zoompan=z=1:d={n}:s={w}x{h}:fps={fps},setsar=1,format=yuv420p'
    )


def _card_chain(src: str, size: tuple[int, int], fps: int, n: int) -> str:
    return f'[{src}]zoompan=z=1:d={n}:s={size[0]}x{size[1]}:fps={fps},setsar=1,format=yuv420p'


def _joined(clips: Sequence[_Clip], fps: int) -> tuple[list[str], str]:
    """The ``concat`` of each run of cut-joined clips and the ``xfade`` chain over the runs."""
    runs: list[list[_Clip]] = []
    for clip in clips:
        if runs and not clip.fade:
            runs[-1].append(clip)
        else:
            runs.append([clip])
    parts: list[str] = []
    labels: list[str] = []
    for j, run in enumerate(runs):
        if len(run) == 1:
            labels.append(run[0].label)
            continue
        joined = ''.join(f'[{c.label}]' for c in run)
        parts.append(f'{joined}concat=n={len(run)}:v=1:a=0,fps={fps}[run{j}]')
        labels.append(f'run{j}')
    acc = labels[0]
    for j in range(1, len(runs)):
        offset = (runs[j][0].t0 - clips[0].t0) / fps
        fade = runs[j][0].fade / fps
        parts.append(
            f'[{acc}][{labels[j]}]xfade=transition=fade:duration={_n(fade)}:offset={_n(offset)}[x{j}]'
        )
        acc = f'x{j}'
    return parts, acc


def _audio(music: MusicInput, index: int, total_s: float) -> str:
    fade_in = min(music.fade_in_s, total_s)
    fade_out = min(music.fade_out_s, total_s)
    chain = (
        f'[{index}:a]atrim=duration={_n(total_s)},asetpts=PTS-STARTPTS,volume={_n(music.gain_db)}dB'
    )
    if fade_in > 0:
        chain += f',afade=t=in:st=0:d={_n(fade_in)}'
    if fade_out > 0:
        chain += f',afade=t=out:st={_n(total_s - fade_out)}:d={_n(fade_out)}'
    return f'{chain}[aout]'


def build_graph(
    *,
    preset: Preset,
    fps: int,
    shots: Sequence[ShotInput],
    title_card: CardInput | None = None,
    end_card: CardInput | None = None,
    music: MusicInput | None = None,
) -> BuiltGraph:
    """The inputs and the filtergraph of a render.

    Raises:
        ValueError: ``shots`` is empty (there is nothing to render).
    """
    if not shots:
        raise ValueError('a render needs at least one shot')
    size = PRESET_SIZE[preset]
    clips = _plan(shots, fps, title_card, end_card)
    inputs: list[tuple[str, ...]] = []
    parts: list[str] = []

    def add_input(path: str) -> str:
        inputs.append(('-i', path))
        return f'{len(inputs) - 1}:v'

    for clip in clips:
        if clip.kind == 'shot':
            shot = shots[clip.index]
            src = add_input(shot.image)
            if needs_fill(shot.from_, shot.to, shot.photo_aspect, preset):
                chain = _fill_chain(src, clip.label, size, fps, clip.length)
            else:
                chain = _motion_chain(src, shot, preset, fps, clip.length)
            if shot.overlay is None:
                parts.append(f'{chain}[{clip.label}]')
            else:
                parts.append(f'{chain}[{clip.label}b]')
                over = add_input(shot.overlay)
                parts.append(
                    f'[{clip.label}b][{over}]overlay=x=0:y=0:format=auto,format=yuv420p[{clip.label}]'
                )
        else:
            card = title_card if clip.kind == 'title' else end_card
            if card is None:
                raise ValueError('a card clip needs its card')
            parts.append(
                _card_chain(add_input(card.image), size, fps, clip.length) + f'[{clip.label}]'
            )
    joins, video = _joined(clips, fps)
    parts += joins
    total_s = (clips[-1].t0 + clips[-1].base - clips[0].t0) / fps
    audio_label = None
    if music is not None:
        inputs.append(
            ('-stream_loop', '-1', '-ss', _n(music.start_s), '-i', music.path),
        )
        parts.append(_audio(music, len(inputs) - 1, total_s))
        audio_label = 'aout'
    return BuiltGraph(
        inputs=tuple(inputs),
        filter_complex=';'.join(parts),
        video_label=video,
        audio_label=audio_label,
        total_s=total_s,
        fps=fps,
    )


def ffmpeg_arguments(
    graph: BuiltGraph, *, graph_file: str, output: str, encoder: Encoder
) -> list[str]:
    """The arguments of the encode, for ``video.ffmpeg.run``, which adds the program and the global
    flags (``-nostdin``, ``-loglevel``, ``-progress``).

    The graph is read from ``graph_file`` (``-/filter_complex``, FFmpeg 7.0 and later: a graph of
    hundreds of shots is longer than one argument may be); ``-t`` bounds the output to the video's
    length, so the looped music cannot run on. Every input allows only the ``file`` protocol
    (ffmpeg-protocols, "Protocol Options"): a render reads files the engine and this job wrote.
    """
    command = ['-y']
    for words in graph.inputs:
        command += ['-protocol_whitelist', 'file', *words]
    command += ['-/filter_complex', graph_file, '-map', f'[{graph.video_label}]']
    if graph.audio_label is not None:
        command += ['-map', f'[{graph.audio_label}]', '-c:a', 'aac', '-b:a', AUDIO_BITRATE]
    command += list(HARDWARE_ARGS if encoder == 'hardware' else CPU_ARGS)
    command += ['-pix_fmt', 'yuv420p', '-r', str(graph.fps), '-t', _n(graph.total_s)]
    command += ['-movflags', '+faststart', output]
    return command
