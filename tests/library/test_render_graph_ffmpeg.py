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


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.memory_timeline import Rect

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
    image: str, start_s: float, duration_s: float, transition: str, aspect: float, a: Rect, b: Rect
) -> g.ShotInput:
    return g.ShotInput(
        image=image,
        start_s=start_s,
        duration_s=duration_s,
        transition=transition,  # type: ignore[arg-type]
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
    duration = float(re.search(r'duration=([\d.]+)', probe.stdout).group(1))  # type: ignore[union-attr]
    assert duration == pytest.approx(built.total_s, abs=0.15)
