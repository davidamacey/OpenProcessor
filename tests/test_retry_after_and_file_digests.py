"""One ``Retry-After`` parser, one file digest and one tool runner, shared by the product and the scripts."""

from __future__ import annotations

import hashlib
import sys
from typing import TYPE_CHECKING

import pytest

from scripts.lib.ffmpeg_run import ffmpeg_version, run_tool
from src.utils.http_download import md5_file, parse_retry_after, sha256_file


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ('header', 'seconds'),
    [('5', 5.0), (' 30 ', 30.0), ('0', 0.0), ('1.5', 1.5)],
)
def test_delay_seconds_are_read_as_they_are(header: str, seconds: float) -> None:
    assert parse_retry_after(header) == seconds
    assert parse_retry_after(header, http_date=False) == seconds


@pytest.mark.parametrize('header', [None, '', 'soon', '-3', 'nan', 'inf', '1e3', '5 s'])
def test_a_header_that_is_not_a_delay_or_a_date_is_none(header: str | None) -> None:
    assert parse_retry_after(header) is None
    assert parse_retry_after(header, http_date=False) is None


def test_an_http_date_is_read_unless_the_caller_does_not_wait_for_one() -> None:
    date = 'Wed, 21 Oct 2026 07:28:00 GMT'
    assert parse_retry_after(date) == 0.0  # a date in the past: no wait, never negative
    assert parse_retry_after(date, http_date=False) is None
    far_future = parse_retry_after('Wed, 21 Oct 2099 07:28:00 GMT')
    assert far_future is not None
    assert far_future > 1e6


def test_the_file_digests_match_hashlib(tmp_path: Path) -> None:
    body = b'a' * (3 << 20) + b'tail'
    path = tmp_path / 'f.bin'
    path.write_bytes(body)
    assert sha256_file(path) == hashlib.sha256(body).hexdigest()
    assert md5_file(path) == hashlib.md5(body, usedforsecurity=False).hexdigest()


def test_a_tool_runs_bounded_and_its_version_line_is_read(tmp_path: Path) -> None:
    tool = tmp_path / 'tool.py'
    tool.write_text(
        'import sys\n'
        'if sys.argv[1:] == ["-version"]:\n'
        '    print("tool version 1.2\\nsecond line")\n'
        'else:\n'
        '    sys.stderr.write("err")\n'
        '    raise SystemExit(3)\n'
    )
    done = run_tool([sys.executable, str(tool), 'x'], 30)
    assert (done.returncode, done.stderr) == (3, 'err')
    ok = run_tool([sys.executable, str(tool), '-version'], 30)
    assert ok.stdout.splitlines()[0] == 'tool version 1.2'
    wrapper = tmp_path / 'wrapper'
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {tool} "$@"\n')
    wrapper.chmod(0o755)
    assert ffmpeg_version(str(wrapper)) == 'tool version 1.2'
