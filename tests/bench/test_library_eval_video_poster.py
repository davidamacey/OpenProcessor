"""library_eval_video: the poster row and the ssim step on pictures ffmpeg cannot pair (build w26)."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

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
