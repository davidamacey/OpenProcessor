"""``op-frame-engine host-decode``: what the host route makes of a photo on the CPU, with no card (plan 08
section 4.11; marker ``native``, no GPU). It writes the upright frame as PNG, or one JSON line per photo
of a list, so a person can ask why a RAW was refused."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image


pytestmark = pytest.mark.native

RAW = (
    Path(__file__).resolve().parents[2]
    / 'engine'
    / 'crates'
    / 'frame_engine'
    / 'tests'
    / 'golden'
    / 'raw'
)


def run(binary: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # the release binary of this checkout, a fixed argument list
        [str(binary), 'host-decode', *args], env={'PATH': '/usr/bin:/bin'}, capture_output=True,
        text=True, timeout=60, check=False,
    )  # fmt: skip


def test_the_png_is_the_upright_frame_of_the_raw_with_no_colour_profile(
    binary: Path, tmp_path: Path
) -> None:
    out = tmp_path / 'frame.png'
    done = run(binary, ['--png', str(out), str(RAW / 'rggb_o6.dng')])
    assert done.returncode == 0, done.stderr
    with Image.open(io.BytesIO(out.read_bytes())) as image:
        assert image.mode == 'RGB'
        assert image.size == (24, 32)  # a 32 x 24 file turned a quarter by orientation 6
        assert 'icc_profile' not in image.info
        pixels = image.tobytes()
    assert pixels == (RAW / 'rggb_o6.rgb').read_bytes()


def test_a_sweep_prints_one_json_line_a_file_with_the_reason_a_file_was_refused(
    binary: Path, tmp_path: Path
) -> None:
    names = ['rggb_o1.dng', 'truncated.dng', 'bad_offset.dng']
    listing = tmp_path / 'list.txt'
    listing.write_text('\n'.join(names) + '\n', encoding='utf-8')
    done = run(binary, ['--sweep', str(listing), '--root', str(RAW)])
    assert done.returncode == 0, done.stderr
    rows = [json.loads(line) for line in done.stdout.splitlines()]
    assert [r['file'] for r in rows] == names
    first = rows[0]
    assert (first['status'], first['container'], first['reason']) == ('ok', 'raw', None)
    assert (first['width'], first['height']) == (32, 24)
    assert first['need'] > 0
    assert first['seconds'] >= 0
    for refused in rows[1:]:
        assert refused['container'] == 'raw'
        assert refused['status'] in {'corrupt', 'decoder'}
        assert refused['reason'] in {'corrupt', 'unsupported'}
        assert refused['width'] is None


def test_a_refused_photo_for_png_exits_1_and_says_why(binary: Path, tmp_path: Path) -> None:
    out = tmp_path / 'never.png'
    done = run(binary, ['--png', str(out), str(RAW / 'truncated.dng')])
    assert done.returncode == 1
    assert 'refused as corrupt' in done.stderr
    assert not out.exists()


def test_the_command_wants_a_png_or_a_sweep(binary: Path) -> None:
    done = run(binary, [])
    assert done.returncode == 2
    assert '--png' in done.stderr
