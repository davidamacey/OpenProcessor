"""Video kit rows: ingest, poster and storyboard."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _video_rubrics as rub
from scripts.bench._eval_api import JOB_POLL_SECONDS, refuse, wait_job
from scripts.bench._eval_rows_library import health_findings
from scripts.bench._eval_wire_ch9 import HEALTH_RUN


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from scripts.bench._video_set_v_input import SetV, VideoFile

from scripts.bench._video_eval_bars import (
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
    STORYBOARD_CUES_OUTSIDE,
    STORYBOARD_EVERY_S,
    STORYBOARD_MAX_TILES,
    STORYBOARD_SHEET_COLUMNS,
    STORYBOARD_SHEET_ROWS,
    STORYBOARD_TILES_WRONG,
    beyond_bar,
    judge_threshold,
)
from scripts.bench._video_eval_ctx import Ctx, Cue, Item, library_items, library_tiles, video_count
from scripts.bench._video_eval_names import ROUTE_STORYBOARD, ROUTE_VIDEO


def row_ingest(ctx: Ctx) -> list[dict[str, Any]]:
    """Every file of set V registered with its date, length and poster; crafted files refused with their
    code; erased videos absent; a re-scan registers nothing twice; a Live still carries its clip."""
    set_v = ctx.need_set_v()
    tiles = library_tiles(ctx.api)
    items = library_items(ctx.api, tiles, ctx.set_v)
    clips = set_v.of_kind('clip')
    missing = [f.name for f in clips if f.name not in items]
    dated = container_dates(ctx, set_v, [f for f in clips if f.name in items])
    incomplete = [
        f.name
        for f in clips
        if f.name in items and not _has_date_length_poster(items[f.name], dated[f.name])
    ]
    exempt = sum(1 for f in clips if f.name in items and not dated[f.name])
    crafted = set_v.of_kind('crafted_bad')
    refusals = {f.name: crafted_refusal(f, items.get(f.name)) for f in crafted}
    _read_registration_refusals(ctx, crafted, items, refusals)
    wrong_code = [name for name, r in refusals.items() if r['served_code'] != r['expected']]
    erased = [n for n in ctx.measurements.get('erased', []) if n in items]
    lives = set_v.of_kind('live_still')
    no_clip = [
        f.name for f in lives if f.name not in items or not items[f.name].tile.get('motion_url')
    ]
    rows = [
        judge_threshold(INGEST_FAILED_FILES, len(missing), len(clips), files=missing[:10]),
        judge_threshold(
            INGEST_INCOMPLETE_ITEMS,
            len(incomplete),
            len(clips),
            files=incomplete[:10],
            exempt_no_container_date=exempt,
        ),
        judge_threshold(
            INGEST_REFUSAL_CODE_WRONG,
            len(wrong_code),
            len(crafted),
            files=wrong_code[:10],
            crafted=refusals,
        ),
        judge_threshold(INGEST_TOMBSTONES_REGISTERED, len(erased), files=erased[:10]),
        judge_threshold(INGEST_LIVE_PAIRS_MISSING, len(no_clip), len(lives), files=no_clip[:10]),
    ]
    rows.append(_rescan_row(ctx, video_count(tiles)))
    return rows


NOT_REGISTERED = 'not_registered'
REFUSED_AT_REGISTRATION = 'refused_at_registration'


def crafted_refusal(f: VideoFile, item: Item | None) -> dict[str, str | None]:
    """What the library served for one crafted file beside what the set expects of it: its analysis state
    and refusal code, or ``not_registered`` when the library holds no item for it. Kept for every crafted
    file, passing or not, so a missed bar shows a product answer or a wrong expectation at a glance."""
    analysis = item.detail.get('analysis', {}) if item else {}
    return {
        'expected': f.refusal_code,
        'served_status': analysis.get('state') or NOT_REGISTERED,
        'served_code': analysis.get('refusal'),
    }


UNSETTLED = frozenset({'pending', 'waiting', 'analysing'})
SETTLE_TIMEOUT_S = JOB_TIMEOUT_S


def _is_expected(r: dict[str, str | None]) -> bool:
    return r['served_status'] == 'refused' and r['served_code'] == r['expected']


def _reread(
    ctx: Ctx, items: dict[str, Item], f: VideoFile, refusals: dict[str, dict[str, str | None]]
) -> None:
    item = items[f.name]
    items[f.name] = replace(item, detail=ctx.api.get(ROUTE_VIDEO.format(item.image_id)))
    refusals[f.name] = crafted_refusal(f, items[f.name])


def _settle_crafted(
    ctx: Ctx,
    crafted: list[VideoFile],
    items: dict[str, Item],
    refusals: dict[str, dict[str, str | None]],
) -> None:
    """A video analysed before an upgrade goes back to pending on the health run and is re-checked; read each
    such crafted item's detail again every ``JOB_POLL_SECONDS`` until its analysis is terminal or
    ``SETTLE_TIMEOUT_S`` ends. One still unsettled at the bound keeps its last state (a miss)."""
    waiting = [f for f in crafted if refusals[f.name]['served_status'] in UNSETTLED]
    deadline = time.monotonic() + SETTLE_TIMEOUT_S
    while waiting and time.monotonic() < deadline:
        time.sleep(JOB_POLL_SECONDS)
        for f in list(waiting):
            _reread(ctx, items, f, refusals)
            if refusals[f.name]['served_status'] not in UNSETTLED:
                waiting.remove(f)


def _read_registration_refusals(
    ctx: Ctx,
    crafted: list[VideoFile],
    items: dict[str, Item],
    refusals: dict[str, dict[str, str | None]],
) -> None:
    """When any crafted file is not yet in its expected refused state the health run is started once: it
    re-checks videos analysed before an upgrade (their analysis goes back to pending, awaited here) and its
    report names a file refused at registration (no item) as an ``unknown_file`` finding carrying the
    ``refusal`` word, recorded ``refused_at_registration`` with the word and the sentence. A file no finding
    names stays ``not_registered`` (a miss)."""
    if all(_is_expected(r) for r in refusals.values()):
        return
    ref = ctx.api.post(HEALTH_RUN, {})
    status = wait_job(ctx.api, ref['id'], JOB_TIMEOUT_S)
    if status != 'completed':
        refuse(f'the health run ended {status}')
    for f in crafted:
        if f.name in items:
            _reread(ctx, items, f, refusals)
    _settle_crafted(ctx, crafted, items, refusals)
    findings = [x for x in health_findings(ctx.api) if x['kind'] == 'unknown_file']
    for name in (n for n, r in refusals.items() if r['served_status'] == NOT_REGISTERED):
        for found in findings:
            if str(found.get('path') or '').endswith(name) and found.get('refusal'):
                refusals[name].update(
                    served_status=REFUSED_AT_REGISTRATION,
                    served_code=found['refusal'],
                    health_sentence=found['sentence'],
                )
                break


CONTAINER_DATES_NAME = 'container_dates.json'


def container_dates(ctx: Ctx, set_v: SetV, files: list[VideoFile]) -> dict[str, bool]:
    """Per clip name: does the file's own container carry a capture date (ffprobe ``format_tags``)? A file is
    probed once; the answers are kept in ``container_dates.json`` of the work dir. A file's mtime is never a
    capture time, so a clip with no container date is expected to have none in the library."""
    path = ctx.work / CONTAINER_DATES_NAME
    kept: dict[str, bool] = json.loads(path.read_text()) if path.is_file() else {}
    for f in files:
        if f.name not in kept:
            kept[f.name] = rub.parse_has_container_date(
                ctx.probe(rub.container_tags_argv(set_v.root / f.file))
            )
    path.write_text(json.dumps(kept, indent=2, sort_keys=True))
    return {f.name: kept[f.name] for f in files}


def _has_date_length_poster(item: Item, needs_date: bool = True) -> bool:
    return bool(
        (item.tile.get('taken_local') or not needs_date)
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


def _fetch_or_none(get: Callable[..., Any], *args: Any) -> Any:
    """``get(*args)``, or ``None`` when the API answers 404; any other error raises."""
    try:
        return get(*args)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 404:
            raise
        return None


def row_poster(ctx: Ctx) -> list[dict[str, Any]]:
    """Posters of the analysed videos (not blank, like their source frame) and their storyboards."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
    checks = ctx.frame_checks or default_frame_checks(ctx)
    cues_of = ctx.storyboard_cues or read_storyboard_cues
    analysed = [
        (f, items[f.name])
        for f in set_v.of_kind('clip')
        if f.name in items and items[f.name].detail.get('analysis', {}).get('state') == 'done'
    ]
    no_poster: list[str] = []
    ssims: list[tuple[str, float]] = []
    lumas: list[tuple[str, float]] = []
    wrong_tiles: list[str] = []
    unmeasured: list[str] = []
    outside = 0
    for f, item in analysed:
        url = item.detail.get('poster_url')
        poster = (
            None
            if not url
            else _fetch_or_none(ctx.fetch.get_file, url, ctx.work / 'posters' / f'{f.id}.jpg')
        )
        if poster is None:
            no_poster.append(f.name)
        else:
            try:
                ssim, luma = checks(
                    set_v.root / f.file, poster, item.detail['analysis']['poster_t_s']
                )
            except rub.FfmpegError as exc:
                # one file ffmpeg cannot compare is not measurable; the rest are still scored
                unmeasured.append(f'{f.name}: not measurable: {exc}')
                ssim = luma = None
            ssims += [] if ssim is None else [(f.name, ssim)]
            lumas += [] if luma is None else [(f.name, luma)]
        text = _fetch_or_none(ctx.fetch.get_text, ROUTE_STORYBOARD.format(item.image_id))
        if text is None:
            # an analysed video whose storyboard is not served has no tiles: the tile-count check fails
            wrong_tiles.append(f.name)
            continue
        tiles_ok, bad = check_storyboard(f.duration_s, cues_of(text))
        outside += bad
        if not tiles_ok:
            wrong_tiles.append(f.name)
    n = len(analysed)
    lost = {'not_measurable': unmeasured} if unmeasured else {}
    return [
        judge_threshold(POSTER_MISSING, len(no_poster), n, files=no_poster[:10]),
        judge_threshold(
            POSTER_SSIM,
            min((v for _, v in ssims), default=None),
            len(ssims),
            **beyond_bar(POSTER_SSIM, ssims),
            **lost,
        ),
        judge_threshold(
            POSTER_LUMA_MIN,
            min((v for _, v in lumas), default=None),
            len(lumas),
            **beyond_bar(POSTER_LUMA_MIN, lumas),
            **lost,
        ),
        judge_threshold(
            POSTER_LUMA_MAX,
            max((v for _, v in lumas), default=None),
            len(lumas),
            **beyond_bar(POSTER_LUMA_MAX, lumas),
            **lost,
        ),
        judge_threshold(STORYBOARD_TILES_WRONG, len(wrong_tiles), n, files=wrong_tiles[:10]),
        judge_threshold(STORYBOARD_CUES_OUTSIDE, outside, n),
    ]
