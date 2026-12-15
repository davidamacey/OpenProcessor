"""The render graph runs in FFmpeg: a 4-shot slideshow on synthetic pictures, encoded on the CPU.

It proves what the string tests of ``tests/domain/test_render_graph.py`` cannot: that FFmpeg accepts the
graph (the inputs of ``xfade`` and ``concat`` agree) and that the video is as long as the timeline.
Skipped when there is no ``ffmpeg``; the render image (``docker/library-render``) runs it with its own.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from src.services.library.render import ffmpeg_graph as g
from tests._fake_args import present


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.memory_timeline import Rect
    from src.schemas.curation.library_timeline import Transition

pytestmark = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='no ffmpeg on this host')

LIMIT_S = 240
CROP_43 = (0.0, 0.125, 1.0, 0.875)


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=LIMIT_S, check=False)


def _make(tmp: Path, name: str, lavfi: str) -> str:
    path = str(tmp / name)
    done = _run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', lavfi, '-frames:v', '1', path])
    assert done.returncode == 0, done.stderr
    return path


def _shot(
    image: str,
    start_s: float,
    duration_s: float,
    transition: Transition,
    aspect: float,
    a: Rect,
    b: Rect,
) -> g.ShotInput:
    return g.ShotInput(
        image=image,
        start_s=start_s,
        duration_s=duration_s,
        transition=transition,
        transition_s=0.5 if transition == 'dissolve' else 0.0,
        from_=a,
        to=b,
        photo_aspect=aspect,
        crop_box=g.shot_crop_box(a, b),
    )


def _ffmpeg_major() -> int:
    banner = _run(['ffmpeg', '-version']).stdout
    found = re.search(r'ffmpeg version n?(\d+)', banner)
    return int(found.group(1)) if found else 0


def _encode(built: g.BuiltGraph, tmp_path: Path) -> str:
    """Encode ``built`` on the CPU into ``tmp_path / 'out.mp4'`` and return its path."""
    graph_file = tmp_path / 'graph.txt'
    graph_file.write_text(built.filter_complex, encoding='utf-8')
    out = str(tmp_path / 'out.mp4')
    command = [
        'ffmpeg',
        '-v',
        'error',
        *g.ffmpeg_arguments(built, graph_file=str(graph_file), output=out, encoder='cpu'),
    ]
    if _ffmpeg_major() < 7:  # `-/filter_complex` is FFmpeg 7.0; the graph text is the same
        at = command.index('-/filter_complex')
        command[at : at + 2] = ['-filter_complex', built.filter_complex]
    done = _run(command)
    assert done.returncode == 0, done.stderr
    return out


def test_a_four_shot_slideshow_with_cards_and_music_encodes_to_the_timeline_length(
    tmp_path: Path,
) -> None:
    wide = _make(tmp_path, 'wide.jpg', 'testsrc2=size=1920x1080')
    four_three = _make(tmp_path, 'four_three.jpg', 'smptebars=size=1600x1200')
    card = _make(tmp_path, 'card.png', 'color=c=0x202020:s=1920x1080')
    music = str(tmp_path / 'music.wav')
    made = _run(
        ['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=5', music]
    )
    assert made.returncode == 0, made.stderr
    corners = ((0.0, 0.0, 0.4, 0.3), (0.6, 0.7, 1.0, 1.0))
    full = (0.0, 0.0, 1.0, 1.0)
    shots = [
        _shot(wide, 3.0, 2.4, 'dissolve', 16 / 9, full, (0.05, 0.05, 0.95, 0.95)),
        _shot(four_three, 5.4, 2.4, 'cut', 4 / 3, full, full),
        _shot(four_three, 7.8, 2.4, 'dissolve', 4 / 3, CROP_43, CROP_43),
        _shot(four_three, 10.2, 3.0, 'cut', 4 / 3, corners[0], corners[1]),
    ]
    built = g.build_graph(
        preset='landscape_1080p',
        fps=30,
        shots=shots,
        title_card=g.CardInput(card, 3.0),
        end_card=g.CardInput(card, 3.0),
        music=g.MusicInput(music, 0.0, -3.0, 1.0, 2.5),
    )
    out = _encode(built, tmp_path)
    probe = _run(
        [
            'ffprobe',
            '-v',
            'error',
            '-show_entries',
            'format=duration:stream=codec_name,width,height',
            '-of',
            'default=nw=1',
            out,
        ]
    )
    assert 'codec_name=h264' in probe.stdout
    assert 'width=1920' in probe.stdout
    assert 'codec_name=aac' in probe.stdout
    duration = float(present(re.search(r'duration=([\d.]+)', probe.stdout)).group(1))
    assert duration == pytest.approx(built.total_s, abs=0.15)


@pytest.mark.parametrize(
    ('size', 'aspect', 'start', 'end', 'box'),
    [
        # the shots of the live render that failed: a crop the engine cut to the pixel has an odd side, and
        # its aspect is not the preset's, so it is padded to it
        ('1600x1177', 4 / 3, (0, 0, 1, 0.75), (0, 0.1, 1, 0.85), (0, 0, 1, 0.85)),
        (
            '1719x1305',
            0.6876,
            (0, 0.1744, 1, 0.5612),
            (0, 0.3098, 1, 0.6966),
            (0, 0.1744, 1, 0.6966),
        ),
        ('2151x895', 7.018, (0.4254, 0, 0.6788, 1), (0.5141, 0, 0.7674, 1), (0.4254, 0, 0.7674, 1)),
    ],
)
def test_a_picture_of_odd_size_that_needs_padding_to_the_preset_encodes(
    tmp_path: Path,
    size: str,
    aspect: float,
    start: Rect,
    end: Rect,
    box: Rect,
) -> None:
    """``pad`` rounds its output down to the chroma grid, so an odd size kept as one side of the padded
    picture was refused with "Padded dimensions cannot be smaller than input dimensions"."""
    width, height = (int(n) for n in size.split('x'))
    # the source is cut to the odd size afterwards: testsrc2 and the JPEG encoder round an odd size down
    picture = _make(
        tmp_path,
        'odd.jpg',
        f'testsrc2=size={width + 2}x{height + 2},format=yuvj420p,crop={width}:{height}:exact=1',
    )
    shot = g.ShotInput(
        image=picture,
        start_s=0.0,
        duration_s=1.0,
        transition='cut',
        transition_s=0.0,
        from_=start,
        to=end,
        photo_aspect=aspect,
        crop_box=box,
    )
    built = g.build_graph(preset='landscape_1080p', fps=30, shots=[shot])
    assert 'pad=' in built.filter_complex
    out = _encode(built, tmp_path)
    probe = _run(
        ['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', out]
    )
    assert probe.stdout.strip() == '1920,1080'


def test_the_hardware_arguments_are_the_working_nvenc_combination() -> None:
    """The transcode's combination (vbr, cq, a bounded rate) opens on the cards; ``-b:v 0`` with no rate bound made
    ``h264_nvenc`` fail with "Could not open encoder before EOF" on the render's 1080p graph."""
    from src.services.library.video.gpu_media import render_args

    args = render_args('hardware')
    assert '-b:v' not in args
    for flag in ('-maxrate', '-bufsize', '-profile:v'):
        assert flag in args
    assert args[args.index('-rc') + 1] == 'vbr'
    assert args[args.index('-preset') + 1] == 'p5'
