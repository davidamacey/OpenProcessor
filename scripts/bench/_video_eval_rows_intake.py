"""Video kit rows: ingest, poster and storyboard, decode, speed."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from prometheus_client.openmetrics.parser import text_string_to_metric_families

from scripts.bench import _video_rubrics as rub
from scripts.bench._eval_api import post_when_free, refuse, wait_job


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

from scripts.bench._video_eval_bars import (
    DECODE_CLASSES,
    DECODE_RATIO,
    END_TO_END_RATIO,
    HOST_FRAME_BYTES,
    INGEST_FAILED_FILES,
    INGEST_INCOMPLETE_ITEMS,
    INGEST_LIVE_PAIRS_MISSING,
    INGEST_REFUSAL_CODE_WRONG,
    INGEST_RESCAN_NEW_ITEMS,
    INGEST_TOMBSTONES_REGISTERED,
    JOB_TIMEOUT_S,
    POSTER_LUMA_MAX,
    POSTER_LUMA_MIN,
    POSTER_MISSING,
    POSTER_SSIM,
    SAMPLE_RATIO,
    SPEED_CLASS,
    STORYBOARD_CUES_OUTSIDE,
    STORYBOARD_EVERY_S,
    STORYBOARD_MAX_TILES,
    STORYBOARD_SHEET_COLUMNS,
    STORYBOARD_SHEET_ROWS,
    STORYBOARD_TILES_WRONG,
    TIMING_REPETITIONS,
    VIDEO_MIN_PER_WALL_MIN,
    judge_threshold,
    median_of,
    predicted_rate,
    ratio,
    require_confirmed_floor,
    video_minutes_per_wall_minute,
    void_under_load,
)
from scripts.bench._video_eval_ctx import Ctx, Cue, Item, library_items, library_tiles, video_count
from scripts.bench._video_eval_names import ENGINE_SERIES, ROUTE_ANALYSE, ROUTE_STORYBOARD


def row_ingest(ctx: Ctx) -> list[dict[str, Any]]:
    """Every file of set V registered with its date, length and poster; crafted files refused with their
    code; erased videos absent; a re-scan registers nothing twice; a Live still carries its clip."""
    set_v = ctx.need_set_v()
    tiles = library_tiles(ctx.api)
    items = library_items(ctx.api, tiles)
    clips = set_v.of_kind('clip')
    missing = [f.name for f in clips if f.name not in items]
    incomplete = [
        f.name for f in clips if f.name in items and not _has_date_length_poster(items[f.name])
    ]
    crafted = set_v.of_kind('crafted_bad')
    wrong_code = [
        f.name
        for f in crafted
        if f.name not in items
        or items[f.name].detail.get('analysis', {}).get('refusal') != f.refusal_code
    ]
    erased = [n for n in ctx.measurements.get('erased', []) if n in items]
    lives = set_v.of_kind('live_still')
    no_clip = [
        f.name for f in lives if f.name not in items or not items[f.name].tile.get('motion_url')
    ]
    rows = [
        judge_threshold(INGEST_FAILED_FILES, len(missing), len(clips), files=missing[:10]),
        judge_threshold(
            INGEST_INCOMPLETE_ITEMS, len(incomplete), len(clips), files=incomplete[:10]
        ),
        judge_threshold(
            INGEST_REFUSAL_CODE_WRONG, len(wrong_code), len(crafted), files=wrong_code[:10]
        ),
        judge_threshold(INGEST_TOMBSTONES_REGISTERED, len(erased), files=erased[:10]),
        judge_threshold(INGEST_LIVE_PAIRS_MISSING, len(no_clip), len(lives), files=no_clip[:10]),
    ]
    rows.append(_rescan_row(ctx, video_count(tiles)))
    return rows


def _has_date_length_poster(item: Item) -> bool:
    return bool(
        item.tile.get('taken_local')
        and item.tile.get('duration_s') is not None
        and item.detail.get('poster_url')
    )


def _rescan_row(ctx: Ctx, before: int) -> dict[str, Any]:
    if ctx.rescan is None:
        return judge_threshold(
            INGEST_RESCAN_NEW_ITEMS, None, note='no --set-root: the re-scan was not run'
        )
    ctx.rescan()
    after = video_count(library_tiles(ctx.api))
    return judge_threshold(INGEST_RESCAN_NEW_ITEMS, after - before, before=before, after=after)


def expected_tiles(duration_s: float) -> int:
    """``min(200, ceil(duration / 2))`` tiles (at least one)."""
    return max(1, min(STORYBOARD_MAX_TILES, math.ceil(duration_s / STORYBOARD_EVERY_S)))


def parse_xywh(cue_text: str) -> Cue | None:
    """``sheet#xywh=x,y,w,h`` of a storyboard cue payload; ``None`` for any other shape."""
    sheet, sep, frag = cue_text.strip().partition('#xywh=')
    parts = frag.split(',')
    if not sep or not sheet or len(parts) != 4 or not all(p.isdigit() for p in parts):
        return None
    x, y, w, h = (int(p) for p in parts)
    return (sheet, x, y, w, h)


def cue_inside_sheet(x: int, y: int, w: int, h: int) -> bool:
    """A tile of a 10 x 10 sheet: positive size, on the tile grid, inside ``columns*w`` by ``rows*h``."""
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x % w or y % h:
        return False
    return x + w <= STORYBOARD_SHEET_COLUMNS * w and y + h <= STORYBOARD_SHEET_ROWS * h


def check_storyboard(duration_s: float, cues: list[Cue]) -> tuple[bool, int]:
    """(tile count right, cues outside their sheet) of one video's storyboard."""
    outside = sum(1 for _, x, y, w, h in cues if not cue_inside_sheet(x, y, w, h))
    return (len(cues) == expected_tiles(duration_s), outside)


def read_storyboard_cues(text: str) -> list[Cue]:
    """The cues of a storyboard WebVTT, parsed by webvtt-py (https://github.com/glut23/webvtt-py)."""
    try:
        import webvtt
    except ModuleNotFoundError:
        refuse(
            'the poster row reads WebVTT with webvtt-py, which is not installed in this environment'
        )
    return [parse_xywh(c.text) or ('', -1, -1, 0, 0) for c in webvtt.from_string(text).captions]


def default_frame_checks(
    ctx: Ctx,
) -> Callable[[Path, Path, float], tuple[float | None, float | None]]:
    """(SSIM, mean luma) of a poster against the original's frame at ``t_s`` through the ffmpeg CLI."""

    def check(src: Path, poster: Path, t_s: float) -> tuple[float | None, float | None]:
        scratch = ctx.work / 'poster_check'
        scratch.mkdir(parents=True, exist_ok=True)
        ref, ssim_file, luma_file = scratch / 'ref.png', scratch / 'ssim.txt', scratch / 'luma.txt'
        rub.run_ffmpeg(ctx.ffmpeg, rub.reference_frame_argv(src, t_s, ref))
        rub.run_ffmpeg(ctx.ffmpeg, rub.ssim_argv(poster, ref, ssim_file))
        rub.run_ffmpeg(ctx.ffmpeg, rub.luma_argv(poster, luma_file))
        return rub.parse_ssim_all(ssim_file.read_text()), rub.parse_luma(luma_file.read_text())

    return check


def row_poster(ctx: Ctx) -> list[dict[str, Any]]:
    """Posters of the analysed videos (not blank, like their source frame) and their storyboards."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    checks = ctx.frame_checks or default_frame_checks(ctx)
    cues_of = ctx.storyboard_cues or read_storyboard_cues
    analysed = [
        (f, items[f.name])
        for f in set_v.of_kind('clip')
        if f.name in items and items[f.name].detail.get('analysis', {}).get('state') == 'done'
    ]
    no_poster: list[str] = []
    ssims: list[float] = []
    lumas: list[float] = []
    wrong_tiles: list[str] = []
    outside = 0
    for f, item in analysed:
        url = item.detail.get('poster_url')
        if not url:
            no_poster.append(f.name)
        else:
            poster = ctx.fetch.get_file(url, ctx.work / 'posters' / f'{f.id}.jpg')
            ssim, luma = checks(set_v.root / f.file, poster, item.detail['analysis']['poster_t_s'])
            ssims += [] if ssim is None else [ssim]
            lumas += [] if luma is None else [luma]
        tiles_ok, bad = check_storyboard(
            f.duration_s, cues_of(ctx.fetch.get_text(ROUTE_STORYBOARD.format(item.image_id)))
        )
        outside += bad
        if not tiles_ok:
            wrong_tiles.append(f.name)
    n = len(analysed)
    return [
        judge_threshold(POSTER_MISSING, len(no_poster), n, files=no_poster[:10]),
        judge_threshold(POSTER_SSIM, min(ssims) if ssims else None, len(ssims)),
        judge_threshold(POSTER_LUMA_MIN, min(lumas) if lumas else None, len(lumas)),
        judge_threshold(POSTER_LUMA_MAX, max(lumas) if lumas else None, len(lumas)),
        judge_threshold(STORYBOARD_TILES_WRONG, len(wrong_tiles), n, files=wrong_tiles[:10]),
        judge_threshold(STORYBOARD_CUES_OUTSIDE, outside, n),
    ]


def row_decode(ctx: Ctx) -> list[dict[str, Any]]:
    """Engine decode-only frames per second against ffmpeg's NVDEC rate, per codec class, from the
    measurements of the engine's decode test and the baseline run (``--measurements``: ``decode`` entries with ``engine_fps`` and
    ``ffmpeg_fps`` lists, one value per repetition, and ``load_average``)."""
    entries = {e['codec_class']: e for e in ctx.measurements.get('decode', [])}
    rows = []
    for cls in DECODE_CLASSES:
        entry = entries.get(cls)
        if entry is None:
            rows.append(judge_threshold(DECODE_RATIO, None, codec_class=cls, note='no measurement'))
            continue
        engine, ffmpeg = entry['engine_fps'], entry['ffmpeg_fps']
        value = ratio(median_of(engine), median_of(ffmpeg))
        row = judge_threshold(
            DECODE_RATIO, value, codec_class=cls, repetitions=min(len(engine), len(ffmpeg))
        )
        if ctx.timing and row['repetitions'] < TIMING_REPETITIONS:
            row['verdict'] = 'too_few'
        rows.append(void_under_load(row, max(entry.get('load_average', [0.0]))))
    return rows


@dataclass(frozen=True)
class Counters:
    """The engine's video counters at one moment."""

    decoded: float = 0.0
    sampled: float = 0.0
    decode_seconds: float = 0.0
    model_seconds: float = 0.0
    host_bytes: float = 0.0
    windows_gpu: float = 0.0
    windows_prepared: float = 0.0

    def minus(self, before: Counters) -> Counters:
        return Counters(*(a - b for a, b in zip(self._values(), before._values(), strict=True)))

    def _values(self) -> tuple[float, ...]:
        return (
            self.decoded, self.sampled, self.decode_seconds, self.model_seconds,
            self.host_bytes, self.windows_gpu, self.windows_prepared,
        )  # fmt: skip


def read_counters(text: str) -> Counters:
    """The video series of the engine's OpenMetrics text; a series never counted is 0."""
    totals: dict[tuple[str, str], float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            key = (sample.name, sample.labels.get('route', ''))
            totals[key] = totals.get(key, 0.0) + sample.value
    s = ENGINE_SERIES

    def get(name: str, route: str = '') -> float:
        return totals.get((f'{name}_total', route), 0.0)

    return Counters(
        decoded=get(s['decoded']),
        sampled=get(s['sampled']),
        decode_seconds=get(s['decode_seconds']),
        model_seconds=get(s['model_seconds']),
        host_bytes=get(s['host_bytes'], 'video_gpu'),
        windows_gpu=get(s['windows'], 'video_gpu'),
        windows_prepared=get(s['windows'], 'video_prepared'),
    )


def row_speed(ctx: Ctx) -> list[dict[str, Any]]:
    """Re-analyse the 1080p30 H.264 clips of set V (three repetitions with ``--timing``) and score the
    sampling speed against the photo engine's, the end-to-end rate against its prediction, the floor, and
    the zero-copy counter. The photo engine's rate comes from the same session's MS14 run (``--measurements``:
    ``photo.photos_per_s``)."""
    require_confirmed_floor()
    set_v = ctx.need_set_v()
    if ctx.engine_metrics_url is None:
        refuse('the speed row needs --engine-metrics (the engine metrics URL)')
    names = {f.name: f for f in set_v.of_kind('clip') if f.codec_class == SPEED_CLASS}
    items = library_items(ctx.api, library_tiles(ctx.api))
    ids = [items[n].image_id for n in names if n in items]
    video_s = sum(names[n].duration_s for n in names if n in items)
    reps = [_speed_rep(ctx, ids, video_s) for _ in range(TIMING_REPETITIONS if ctx.timing else 1)]
    photo = ctx.measurements.get('photo', {}).get('photos_per_s')
    photo_rate = median_of(photo) if photo else None
    load = max(r['load'] for r in reps)
    gpu_windows = sum(r['counters'].windows_gpu for r in reps)
    prepared = sum(r['counters'].windows_prepared for r in reps)
    host_bytes = sum(r['counters'].host_bytes for r in reps)
    sample_ratios = [
        ratio(r['sample_rate'], photo_rate) if photo_rate and r['sample_rate'] else None
        for r in reps
    ]
    e2e = [ratio(r['measured'], r['predicted']) if r['predicted'] else None for r in reps]
    timing = [
        judge_threshold(
            SAMPLE_RATIO, _median_or_none(sample_ratios), videos=len(ids), repetitions=len(reps)
        ),
        judge_threshold(
            END_TO_END_RATIO, _median_or_none(e2e), videos=len(ids), repetitions=len(reps)
        ),
        judge_threshold(
            VIDEO_MIN_PER_WALL_MIN,
            median_of([video_minutes_per_wall_minute(video_s, r['wall']) for r in reps]),
            repetitions=len(reps),
        ),
    ]
    zero_copy = judge_threshold(
        HOST_FRAME_BYTES,
        host_bytes if gpu_windows else None,
        video_gpu_windows=int(gpu_windows),
        video_prepared_windows=int(prepared),
    )
    return [*(void_under_load(r, load) for r in timing), zero_copy]


def _median_or_none(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return median_of(known) if known else None


def _speed_rep(ctx: Ctx, image_ids: list[str], video_s: float) -> dict[str, Any]:
    """One re-analysis of the speed clips: wall time, load and the engine counters it moved."""
    assert ctx.engine_metrics_url is not None
    load = ctx.load_average()
    before = read_counters(ctx.fetch.get_url_text(ctx.engine_metrics_url))
    start = ctx.clock()
    ref = post_when_free(ctx.api, ROUTE_ANALYSE, {'image_ids': image_ids}, JOB_TIMEOUT_S)
    status = wait_job(ctx.api, ref['id'], JOB_TIMEOUT_S)
    wall = ctx.clock() - start
    if status != 'completed':
        refuse(f'the analysis job ended {status}: no speed can be scored')
    moved = read_counters(ctx.fetch.get_url_text(ctx.engine_metrics_url)).minus(before)
    decode_rate = moved.decoded / moved.decode_seconds if moved.decode_seconds else None
    sample_rate = moved.sampled / moved.model_seconds if moved.model_seconds else None
    predicted = (
        predicted_rate(moved.decoded / video_s, decode_rate, moved.sampled / video_s, sample_rate)
        if decode_rate and sample_rate and video_s
        else None
    )
    return {
        'load': load,
        'wall': wall,
        'counters': moved,
        'sample_rate': sample_rate,
        'predicted': predicted,
        'measured': video_s / wall if wall else None,
    }
