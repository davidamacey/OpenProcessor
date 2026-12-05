"""library_eval_video: the poster row and the ssim step on pictures ffmpeg cannot pair (build w26)."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import httpx
import pytest

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_rows_intake as ve_rows_intake,
    _video_rubrics as rub,
    _video_set_v_input as vin,
)
from tests.bench import _video_eval_fakes as fx


if TYPE_CHECKING:
    from pathlib import Path


def test_poster_row_lists_a_file_ffmpeg_cannot_compare_and_scores_the_rest(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a'), fx.file_entry('b')]))
    gets = fx.library([fx.tile('i1'), fx.tile('i2')], {'i1': 'a.mp4', 'i2': 'b.mp4'})
    fetch = fx.FakeFetch(
        {
            '/library/videos/i1/storyboard.vtt': 'WEBVTT',
            '/library/videos/i2/storyboard.vtt': 'WEBVTT',
        }
    )

    def checks(src: Path, poster: Path, t_s: float) -> tuple[float, float]:
        if src.name == 'a.mp4':
            raise rub.FfmpegError('ffmpeg exited 234: Nothing was written into output file')
        return 0.99, 100.0

    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path, fetch=fetch, frame_checks=checks)
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ve_rows_intake.row_poster(ctx)}
    ssim = rows[ve_bars.POSTER_SSIM.name]
    assert (ssim['verdict'], ssim['n'], ssim['value']) == ('pass', 1, 0.99)
    assert ssim['not_measurable'] == [
        'a.mp4: not measurable: ffmpeg exited 234: Nothing was written into output file'
    ]
    assert rows[ve_bars.POSTER_LUMA_MIN.name]['not_measurable'] == ssim['not_measurable']
    assert 'not_measurable' not in rows[ve_bars.POSTER_MISSING.name]


def test_poster_rows_name_the_files_beyond_each_bar_worst_first(tmp_path: Path) -> None:
    names = ['a', 'b', 'c', 'd']
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry(n) for n in names]))
    gets = fx.library([fx.tile(f'i{n}') for n in names], {f'i{n}': f'{n}.mp4' for n in names})
    fetch = fx.FakeFetch({f'/library/videos/i{n}/storyboard.vtt': 'WEBVTT' for n in names})
    measured = {
        'a.mp4': (0.99, 100.0),
        'b.mp4': (0.30, 10.0),
        'c.mp4': (0.20, 5.0),
        'd.mp4': (0.9, 250.0),
    }

    def checks(src: Path, poster: Path, t_s: float) -> tuple[float, float]:
        return measured[src.name]

    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path, fetch=fetch, frame_checks=checks)
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ve_rows_intake.row_poster(ctx)}
    ssim = rows[ve_bars.POSTER_SSIM.name]
    assert (ssim['value'], ssim['k']) == (0.20, 3)
    assert [(b['file'], b['value']) for b in ssim['beyond']] == [
        ('c.mp4', 0.20),
        ('b.mp4', 0.30),
        ('d.mp4', 0.9),
    ]
    low = rows[ve_bars.POSTER_LUMA_MIN.name]
    assert (low['value'], low['k'], [b['file'] for b in low['beyond']]) == (
        5.0,
        2,
        ['c.mp4', 'b.mp4'],
    )
    high = rows[ve_bars.POSTER_LUMA_MAX.name]
    assert (high['value'], high['k'], high['beyond']) == (
        250.0,
        1,
        [{'file': 'd.mp4', 'value': 250.0}],
    )


def test_beyond_list_is_capped_at_twenty() -> None:
    measured = [(f'f{n}.mp4', 0.1 + n / 1000) for n in range(30)]
    out = ve_bars.beyond_bar(ve_bars.POSTER_SSIM, measured)
    assert (out['k'], len(out['beyond']), out['beyond'][0]['file']) == (30, 20, 'f0.mp4')


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg CLI on the PATH')
def test_ssim_scores_two_pictures_whose_scaled_heights_differ_by_a_pixel(tmp_path: Path) -> None:
    """A poster 360x203 and its source frame 360x202 (``scale=360:-2`` rounds 203 up to 204, 202 stays) made
    ffmpeg exit 234 on build w26; both are now brought to one size inside the graph."""
    poster, frame = tmp_path / 'poster.jpg', tmp_path / 'frame.png'
    for path, size in ((poster, '360x203'), (frame, '360x202')):
        rub.run_ffmpeg(
            'ffmpeg',
            ['-f', 'lavfi', '-i', f'testsrc=size={size}:rate=1', '-frames:v', '1', str(path)],
        )
    stats = tmp_path / 'ssim.txt'
    rub.run_ffmpeg('ffmpeg', rub.ssim_argv(poster, frame, stats))
    assert (rub.parse_ssim_all(stats.read_text()) or 0.0) > 0.9


class _Missing404Fetch(fx.FakeFetch):
    def __init__(self, texts: dict[str, str], missing: str) -> None:
        super().__init__(texts)
        self.missing = missing

    def get_text(self, path: str) -> str:
        if path == self.missing:
            req = httpx.Request('GET', 'http://x' + path)
            raise httpx.HTTPStatusError(
                '404', request=req, response=httpx.Response(404, request=req)
            )
        return super().get_text(path)


def test_poster_row_counts_an_unserved_storyboard_and_scores_the_rest(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a'), fx.file_entry('b')]))
    gets = fx.library([fx.tile('i1'), fx.tile('i2')], {'i1': 'a.mp4', 'i2': 'b.mp4'})
    sb = '/library/videos/i{}/storyboard.vtt'
    fetch = _Missing404Fetch({sb.format(1): 'WEBVTT', sb.format(2): 'WEBVTT'}, sb.format(1))
    ctx = fx.make_ctx(
        fx.FakeApi(gets), set_v, tmp_path, fetch=fetch, frame_checks=lambda s, p, t: (0.99, 100.0)
    )
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ve_rows_intake.row_poster(ctx)}
    tiles = rows[ve_bars.STORYBOARD_TILES_WRONG.name]
    assert tiles['files'] == ['a.mp4']
    assert rows[ve_bars.POSTER_SSIM.name]['n'] == 2
