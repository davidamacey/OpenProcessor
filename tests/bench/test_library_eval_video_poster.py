"""library_eval_video: the poster row and the ssim step on pictures ffmpeg cannot pair (build w26)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_rows_intake as ve_rows_intake,
    _video_rubrics as rub,
    _video_set_v_input as vin,
)
from tests.bench import _video_eval_fakes as fx


def measure(
    ssim: float | None, luma: float | None, offset: int = 0, source_max: float | None = 120.0
) -> rub.PosterMeasure:
    return rub.PosterMeasure(ssim, offset, luma, source_max)


def test_poster_row_lists_a_file_ffmpeg_cannot_compare_and_scores_the_rest(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a'), fx.file_entry('b')]))
    gets = fx.library([fx.tile('i1'), fx.tile('i2')], {'i1': 'a.mp4', 'i2': 'b.mp4'})
    fetch = fx.FakeFetch(
        {
            '/library/videos/i1/storyboard.vtt': 'WEBVTT',
            '/library/videos/i2/storyboard.vtt': 'WEBVTT',
        }
    )

    def checks(
        src: Path, poster: Path, t_s: float, frame_s: float, dur: float
    ) -> rub.PosterMeasure:
        if src.name == 'a.mp4':
            raise rub.FfmpegError('ffmpeg exited 234: Nothing was written into output file')
        return measure(0.99, 100.0)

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

    def checks(
        src: Path, poster: Path, t_s: float, frame_s: float, dur: float
    ) -> rub.PosterMeasure:
        return measure(*measured[src.name])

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


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg CLI on the PATH')
def test_ssim_of_a_dark_poster_does_not_depend_on_the_range_the_pictures_are_read_in(
    tmp_path: Path,
) -> None:
    """A poster is a full-range JPEG and its source frame a PNG of the same pixels. Read as raw full-range
    samples a dark picture scored 0.93 against itself (w32: 0.84 on real posters whose frames matched);
    the pictures are now both brought to limited range before ``ssim``, where it scores 0.97."""
    np = pytest.importorskip('numpy')
    pil = pytest.importorskip('PIL.Image')
    rng = np.random.default_rng(1)
    rows, cols = np.mgrid[0:270, 0:360]
    luma = 4 + 6 * np.sin(cols / 17.0) * np.cos(rows / 11.0) + rng.normal(0, 5, (270, 360))
    dark = np.clip(np.stack([luma] * 3, -1), 0, 255).astype(np.uint8)
    poster, frame = tmp_path / 'poster.jpg', tmp_path / 'frame.png'
    pil.fromarray(dark).save(poster, quality=85)
    pil.fromarray(dark).save(frame)
    stats = tmp_path / 'ssim.txt'
    rub.run_ffmpeg('ffmpeg', rub.ssim_argv(poster, frame, stats))
    assert (rub.parse_ssim_all(stats.read_text()) or 0.0) >= 0.95


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg CLI on the PATH')
def test_the_default_check_compares_the_frame_the_engine_stamped_when_its_time_rounds_up(
    tmp_path: Path,
) -> None:
    """Frame 1 of a 24 fps clip is at 0.041667 s. The kit sought ``-ss 0.042`` (three decimals, rounded up past
    the frame), so ffmpeg's accurate seek returned frame 2, and its neighbours were frames 0 and 2: the frame
    the poster was cut from was never compared (gate w34c: av1/tos_09 0.777 against 0.95 at its own frame)."""
    clip, poster = tmp_path / 'clip.mp4', tmp_path / 'poster.jpg'
    rub.run_ffmpeg(
        'ffmpeg',
        ['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24', '-t', '1',
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(clip)],
    )  # fmt: skip
    rub.run_ffmpeg(
        'ffmpeg',
        ['-i', str(clip), '-vf', r'select=eq(n\,1)', '-frames:v', '1', '-q:v', '2', str(poster)],
    )
    ctx = fx.make_ctx(fx.FakeApi({}), None, tmp_path)
    got = ve_rows_intake.default_frame_checks(ctx)(clip, poster, 1 / 24, 1 / 24, 1.0)
    assert got.offset_frames == 0
    assert (got.ssim or 0.0) >= 0.95


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg CLI on the PATH')
def test_the_reference_frame_keeps_full_chroma_so_a_true_poster_of_fine_colour_detail_passes(
    tmp_path: Path,
) -> None:
    """Red and blue stripes 16 px apart. The poster is the frame's full-chroma RGB, resized and saved at 4:4:4,
    as the engine's rendition is. The kit's reference came from one swscale pass without ``full_chroma_int``,
    whose RGB output keeps chroma at half the output width, so the stripes blurred out of the reference and a
    true poster scored 0.76 (gate w34d: av1/tos_08 0.948 at its own frame, 0.960 with full chroma)."""
    clip, poster = tmp_path / 'clip.mp4', tmp_path / 'poster.jpg'
    stripes = "geq=r='128+100*sin(2*PI*X/16)':g='100':b='128-100*sin(2*PI*X/16)'"
    rub.run_ffmpeg(
        'ffmpeg',
        ['-f', 'lavfi', '-i', 'color=size=1280x720:rate=24', '-vf', f'format=gbrp,{stripes}',
         '-frames:v', '3', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', str(clip)],
    )  # fmt: skip
    rub.run_ffmpeg(
        'ffmpeg',
        ['-i', str(clip), '-frames:v', '1', '-vf',
         'scale=360:203:flags=lanczos+accurate_rnd+full_chroma_int,format=yuvj444p', '-q:v', '2',
         str(poster)],
    )  # fmt: skip
    ctx = fx.make_ctx(fx.FakeApi({}), None, tmp_path)
    got = ve_rows_intake.default_frame_checks(ctx)(clip, poster, 0.0, 1 / 24, 3 / 24)
    assert (got.ssim or 0.0) >= 0.95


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
        fx.FakeApi(gets), set_v, tmp_path, fetch=fetch, frame_checks=lambda *a: measure(0.99, 100.0)
    )
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ve_rows_intake.row_poster(ctx)}
    tiles = rows[ve_bars.STORYBOARD_TILES_WRONG.name]
    assert tiles['files'] == ['a.mp4']
    assert rows[ve_bars.POSTER_SSIM.name]['n'] == 2


def _poster_rows(
    tmp_path: Path, names: list[str], checks: Any, **detail: Any
) -> dict[str, dict[str, Any]]:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry(n) for n in names]))
    gets = fx.library([fx.tile(f'i{n}') for n in names], {f'i{n}': f'{n}.mp4' for n in names})
    for n in names:
        gets[f'/library/videos/i{n}'] = fx.detail(f'{n}.mp4', **detail)
    fetch = fx.FakeFetch({f'/library/videos/i{n}/storyboard.vtt': 'WEBVTT' for n in names})
    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path, fetch=fetch, frame_checks=checks)
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    return {r['bar']: r for r in ve_rows_intake.row_poster(ctx)}


def test_the_best_of_three_source_frames_wins_and_its_offset_is_reported() -> None:
    scores = [(-1, 0.85), (0, 0.90), (1, 0.93)]
    assert rub.best_candidate(scores) == (1, 0.93)
    assert rub.best_candidate([(1, 0.9), (-1, 0.9), (0, 0.9)]) == (
        0,
        0.9,
    )  # a tie keeps the nearest
    times = rub.candidate_times(10.0, 0.5)
    assert times == [(-1, 9.25), (0, 9.75), (1, 10.25)]  # half a frame before each frame's time
    assert rub.candidate_times(0.25, 0.5) == [(0, 0.0), (1, 0.5)]  # none before the start
    assert rub.candidate_times(0.0, 0.5) == [(0, 0.0), (1, 0.25)]  # the first frame seeks to 0


def test_poster_row_scores_the_best_frame_and_reports_each_files_offset(tmp_path: Path) -> None:
    seen: list[tuple[float, float]] = []

    def checks(
        src: Path, poster: Path, t_s: float, frame_s: float, dur: float
    ) -> rub.PosterMeasure:
        seen.append((frame_s, dur))
        return measure(0.99, 100.0, offset=1 if src.name == 'a.mp4' else 0)

    rows = _poster_rows(tmp_path, ['a', 'b'], checks, frame_rate=25.0)
    ssim = rows[ve_bars.POSTER_SSIM.name]
    assert ssim['per_file'] == [
        {'file': 'a.mp4', 'ssim': 0.99, 'offset_frames': 1},
        {'file': 'b.mp4', 'ssim': 0.99, 'offset_frames': 0},
    ]
    assert ssim['verdict'] == 'pass'
    assert seen[0][0] == pytest.approx(0.04)  # the served frame rate, 25 fps


def test_a_video_with_only_dark_frames_is_exempt_from_the_luma_floor(tmp_path: Path) -> None:
    measured = {'a.mp4': measure(0.99, 3.0, source_max=4.0), 'b.mp4': measure(0.99, 100.0)}
    rows = _poster_rows(tmp_path, ['a', 'b'], lambda src, *a: measured[src.name])
    low = rows[ve_bars.POSTER_LUMA_MIN.name]
    assert (low['verdict'], low['n'], low['value']) == ('pass', 1, 100.0)
    assert low['exempt_no_usable_frame'] == [{'file': 'a.mp4', 'source_max_luma': 4.0}]


def test_a_video_with_a_usable_frame_and_a_dark_poster_still_fails(tmp_path: Path) -> None:
    measured = {'a.mp4': measure(0.99, 3.0, source_max=90.0), 'b.mp4': measure(0.99, 100.0)}
    rows = _poster_rows(tmp_path, ['a', 'b'], lambda src, *a: measured[src.name])
    low = rows[ve_bars.POSTER_LUMA_MIN.name]
    assert (low['verdict'], low['n'], low['value']) == ('fail', 2, 3.0)
    assert low['beyond'] == [{'file': 'a.mp4', 'value': 3.0}]
    assert low['exempt_no_usable_frame'] == []


def test_the_default_check_runs_three_comparisons_and_measures_the_sampled_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ssim_of = {'ref-1.png': 0.7, 'ref0.png': 0.8, 'ref1.png': 0.97}  # the other offsets score 0.5
    seen: list[list[str]] = []

    def fake_ffmpeg(ffmpeg: str, argv: list[str], timeout_s: float = 0.0) -> None:
        seen.append(argv)
        graph = argv[argv.index('-lavfi') + 1] if '-lavfi' in argv else ''
        if 'ssim=stats_file=' in graph:
            name = Path(argv[3]).name
            Path(graph.split('stats_file=')[1]).write_text(
                f'n:1 Y:1 All:{ssim_of.get(name, 0.5)} (9)'
            )
        elif 'YAVG:file=' in ' '.join(argv):
            out = Path(' '.join(argv).split('YAVG:file=')[1].split()[0])
            out.write_text(
                'lavfi.signalstats.YAVG=3.0\nlavfi.signalstats.YAVG=70.5\n'
                if 'source_luma' in out.name
                else 'lavfi.signalstats.YAVG=40.0\n'
            )

    monkeypatch.setattr(rub, 'run_ffmpeg', fake_ffmpeg)
    ctx = fx.make_ctx(fx.FakeApi({}), None, tmp_path)
    got = ve_rows_intake.default_frame_checks(ctx)(
        tmp_path / 's.mp4', tmp_path / 'p.jpg', 10.0, 0.5, 8.0
    )
    assert (got.ssim, got.offset_frames, got.poster_luma, got.source_max_luma) == (
        0.97,
        1,
        40.0,
        70.5,
    )
    assert sum('-frames:v' in a for a in seen) == 3  # one source frame per candidate offset
    assert rub.parse_luma_max('lavfi.signalstats.YAVG=1.5\nlavfi.signalstats.YAVG=9.0') == 9.0
    assert rub.parse_luma_max('') is None


def test_the_source_luma_sampling_converts_limited_range_to_full_range_before_signalstats() -> None:
    argv = rub.luma_samples_argv(Path('s.mp4'), 8.0, Path('out.txt'))
    graph = argv[argv.index('-vf') + 1]
    assert 'in_range=auto:out_range=pc' in graph
    assert graph.index('out_range=pc') < graph.index('signalstats')


def _limited_range_source(lit: bool) -> Callable[..., None]:
    """A fake ffmpeg: a limited-range source reads Y 16-18 for black and 90 for a lit frame, but 0 for black
    once the graph converts to full range."""

    def fake(ffmpeg: str, argv: list[str], timeout_s: float = 0.0) -> None:
        if '-lavfi' in argv:
            graph = argv[argv.index('-lavfi') + 1]
            if 'ssim=stats_file=' in graph:
                Path(graph.split('stats_file=')[1]).write_text('n:1 Y:1 All:0.99 (9)')
            return
        graph = argv[argv.index('-vf') + 1] if '-vf' in argv else ''
        if 'YAVG:file=' not in graph:
            return
        out = Path(graph.split('YAVG:file=')[1])
        converted = 'out_range=pc' in graph
        if 'source_luma' not in out.name:
            out.write_text('lavfi.signalstats.YAVG=100.0\n')
        elif lit:
            out.write_text('lavfi.signalstats.YAVG=90.0\n')
        else:
            out.write_text(f'lavfi.signalstats.YAVG={0.0 if converted else 17.0}\n')

    return fake


def _checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lit: bool) -> rub.PosterMeasure:
    monkeypatch.setattr(rub, 'run_ffmpeg', _limited_range_source(lit))
    ctx = fx.make_ctx(fx.FakeApi({}), None, tmp_path)
    return ve_rows_intake.default_frame_checks(ctx)(
        tmp_path / 's.mp4', tmp_path / 'p.jpg', 10.0, 0.5, 8.0
    )


def test_a_limited_range_black_source_reads_near_zero_and_is_exempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = _checked(tmp_path, monkeypatch, lit=False)
    assert got.source_max_luma is not None
    assert got.source_max_luma < ve_bars.POSTER_LUMA_MIN.bar


def test_a_limited_range_source_with_a_lit_frame_is_not_exempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = _checked(tmp_path, monkeypatch, lit=True)
    assert got.source_max_luma is not None
    assert got.source_max_luma >= ve_bars.POSTER_LUMA_MIN.bar
