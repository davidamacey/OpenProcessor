"""Video kit rows: highlights and memories with clips."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from scripts.bench import _video_rubrics as rub
from scripts.bench._eval_api import EXIT_TOO_FEW, paged, refuse, wait_job
from scripts.bench._video_eval_bars import (
    HIGHLIGHT_EXCLUDED_PERSON,
    HIGHLIGHT_GOOD,
    JOB_TIMEOUT_S,
    MEMORY_CLIP_SSIM,
    MEMORY_EXCLUDED_CLIPS,
    MEMORY_MUSIC_BELOW_SPEECH_DB,
    MEMORY_SPEECH_AUDIBLE,
    judge_rate,
    judge_threshold,
)
from scripts.bench._video_eval_ctx import Ctx, Item, library_items, library_tiles
from scripts.bench._video_eval_names import (
    ROUTE_CAPTURE_TIME,
    ROUTE_MEMORIES,
    ROUTE_MEMORY_TIMELINE,
    ROUTE_RENDER,
    ROUTE_RENDERS,
)
from scripts.bench._video_eval_rows_search import mean_of, overlap_s, persons_of_stills, video_names
from scripts.bench._video_set_v_input import SetV, truth_rows
from scripts.bench.library_eval_memories import build as build_memories


if TYPE_CHECKING:
    from pathlib import Path


HIGHLIGHT_SAMPLE = 40


MEMORY_SAMPLE = 10


SPAN_FRACTIONS = (0.1, 0.5, 0.9)  # the three frames of a span


JUDGE_FRAME_WIDTH_PX = 640


RENDER_PRESET = 'landscape_1080p'


SHEET_NAME = 'highlight_sheet.jsonl'


ANSWERS_NAME = 'highlight_answers.jsonl'


MEMORIES_NAME = 'memories_prepare.json'


DATES_NAME = 'memories_dates.json'


# Set V's clips carry no capture date (most Commons files have none in the container, and a file's mtime is
# never a capture time), so video memories have nothing to build from. The kit dates a fixed selection the way a
# person would, through the product's capture-time route: the first DATED_CLIPS clips by name, in DATED_DAYS
# blocks on days DATED_DAY_GAP_DAYS apart (distinct events), DATED_SLOT_MINUTES apart within a day.
DATED_CLIPS = 24


DATED_DAYS = 4


DATED_DAY_GAP_DAYS = 7


DATED_SLOT_MINUTES = 7


DATED_FIRST_LOCAL = datetime.fromisoformat(
    '2023-06-10T10:00:00'
)  # local time: the route takes no zone


def span_times(start_s: float, end_s: float) -> list[float]:
    """The times of the three frames of a span."""
    return [round(start_s + f * (end_s - start_s), 3) for f in SPAN_FRACTIONS]


def _ffmpeg(ctx: Ctx, argv: list[str]) -> None:
    (ctx.run_ffmpeg or (lambda a: rub.run_ffmpeg(ctx.ffmpeg, a)))(argv)


def _curve(
    ctx: Ctx, src: Path, start_s: float, duration_s: float, out_file: Path
) -> list[tuple[float, float]]:
    """The momentary loudness of a span, through ebur128 and ametadata into ``out_file``."""
    _ffmpeg(ctx, rub.loudness_argv(src, start_s, duration_s, out_file))
    return rub.parse_momentary(out_file.read_text())


def _curve_if_audio(
    ctx: Ctx, src: Path, start_s: float, duration_s: float, out_file: Path
) -> list[tuple[float, float]] | None:
    """``_curve``, or ``None`` for a file with no audio stream: ebur128 has no input there, so ffmpeg opens no
    output and stops; its loudness is not measured."""
    return _curve(ctx, src, start_s, duration_s, out_file) if _has_audio(ctx, src) else None


def _file_has_pause(ctx: Ctx, src: Path, folder: Path) -> bool:
    """Whether the whole file dips to the speech threshold or below somewhere (one ebur128 run over the file)."""
    out = folder / 'loudness_file.txt'
    _ffmpeg(ctx, rub.loudness_file_argv(src, out))
    return rub.file_has_pause(rub.parse_momentary(out.read_text()))


def _has_audio(ctx: Ctx, src: Path) -> bool:
    return bool(rub.parse_media(ctx.probe(rub.media_argv(src)))['audio_streams'])


def excluded_label(ctx: Ctx, items: dict[str, Item], judged: list[dict[str, Any]]) -> str | None:
    """The judged person the exclusion rows rule out: the first label whose stills the library groups."""
    people = persons_of_stills(ctx.api, items, judged)
    return sorted(people)[0] if people else None


def _excluded_spans(
    set_v: SetV, judged: list[dict[str, Any]], label: str | None, key: str
) -> list[tuple[float, float]]:
    """The excluded person's judged spans of the library video ``key``, in that video's own time: the truth
    names the judged original, and a derived copy starts ``offset_s`` after the original's start."""
    origin, offset = (
        (found[0], found[1].offset_s) if (found := set_v.origins.get(key)) else (key, 0.0)
    )
    return [
        (r['start_s'] - offset, r['end_s'] - offset)
        for r in judged
        if r['label'] == label and r['video'] == origin
    ]


def _overlaps(start_s: float, end_s: float, spans: list[tuple[float, float]]) -> bool:
    return any(overlap_s(start_s, end_s, s, e) > 0 for s, e in spans)


def prepare_highlight(ctx: Ctx) -> int:
    """Write what the judge reads: three frames of each highlight (the ffmpeg CLI) and the loudness at the
    span's ends (ebur128 into a metadata file), as one sheet row per highlight, with the rubric beside."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
    judged = truth_rows(ctx.truth, ctx.set_v, 'people') if ctx.truth else []
    label = excluded_label(ctx, items, judged) if judged else None
    folder = ctx.work / 'highlight'
    rows: list[dict[str, Any]] = []
    for f in set_v.of_kind('clip'):
        item = items.get(f.name)
        span = item.detail.get('highlight') if item else None
        if not span or len(rows) >= HIGHLIGHT_SAMPLE:
            continue
        src = set_v.root / f.file
        frames = []
        for n, t in enumerate(span_times(span['start_s'], span['end_s'])):
            out = folder / f.id / f'{n}.jpg'
            out.parent.mkdir(parents=True, exist_ok=True)
            _ffmpeg(ctx, rub.reference_frame_argv(src, t, out, JUDGE_FRAME_WIDTH_PX))
            frames.append(str(out))
        # a clip with no audio stream has nothing for ebur128 to write: its loudness is not measured
        curve = _curve_if_audio(
            ctx,
            src,
            max(0.0, span['start_s'] - 1.0),
            span['end_s'] - span['start_s'] + 2.0,
            folder / f.id / 'loudness.txt',
        )
        has_audio = curve is not None
        has_pause = _file_has_pause(ctx, src, folder / f.id) if has_audio else False
        has_cues = bool(f.caption_truth)
        rows.append(
            {
                'file_has_pause': has_pause, 'file_has_cues': has_cues, 'cut_rule_applies': has_pause or has_cues,
                'id': f.id, 'video': f.name, 'start_s': span['start_s'], 'end_s': span['end_s'], 'frames': frames,
                'loud_at_start': None if curve is None else rub.loudness_near(curve, span['start_s']),
                'loud_at_end': None if curve is None else rub.loudness_near(curve, span['end_s']),
                'loud_note': 'no audio stream' if curve is None else None,
                'in_excluded_span': _overlaps(span['start_s'], span['end_s'], _excluded_spans(set_v, judged, label, f.name)) if label else None,
            }
        )  # fmt: skip
    (ctx.work / SHEET_NAME).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (ctx.work / 'highlight_rubric.txt').write_text(rub.HIGHLIGHT_RUBRIC)
    print(
        f'{len(rows)} highlights written to {ctx.work / SHEET_NAME}; the rubric is highlight_rubric.txt'
    )
    return 0 if len(rows) >= HIGHLIGHT_SAMPLE else EXIT_TOO_FEW


def row_highlight(ctx: Ctx) -> list[dict[str, Any]]:
    """The judge's answers against the rubric: at least 0.80 of the highlights good; none in an excluded
    person's span."""
    sheet = [
        json.loads(line)
        for line in (ctx.work / SHEET_NAME).read_text().splitlines()
        if line.strip()
    ]
    answers_path = ctx.answers or ctx.work / ANSWERS_NAME
    if not answers_path.is_file():
        refuse(f'{answers_path} is missing: the judge has not answered the sheet yet')
    if any('cut_rule_applies' not in r for r in sheet):
        refuse(f'{ctx.work / SHEET_NAME} predates cut_rule_applies: run highlight --prepare again')
    answers = [json.loads(line) for line in answers_path.read_text().splitlines() if line.strip()]
    problems = rub.answer_problems(answers, [r['id'] for r in sheet])
    if problems:
        refuse('the judge file is not valid: ' + '; '.join(problems[:5]))
    by_id = {r['id']: r for r in sheet}
    good = sum(
        rub.good_by_rubric({**a, 'cut_mid_word': rub.cut_mid_word_of(a, by_id[a['id']])})
        for a in answers
    )
    flagged = [r['in_excluded_span'] for r in sheet]
    return [
        judge_rate(HIGHLIGHT_GOOD, good, len(sheet)),
        judge_threshold(
            HIGHLIGHT_EXCLUDED_PERSON,
            sum(1 for x in flagged if x) if all(x is not None for x in flagged) else None,
            len(sheet),
            note=None if all(x is not None for x in flagged) else 'no judged person has stills the library groups into a person (or --truth was not given to --prepare)',
        ),
    ]  # fmt: skip


def clip_measures(
    ctx: Ctx, set_v: SetV, name: str, item: dict[str, Any], render: Path, folder: Path
) -> dict[str, Any]:
    """SSIM of three frames of a clip against the render, and the speech and mix loudness over its span."""
    clip = item['clip']
    src = set_v.root / next(f.file for f in set_v.files if f.name == name)
    ssims = []
    pairs = zip(
        span_times(clip['start_s'], clip['end_s']),
        span_times(item['start_s'], item['start_s'] + item['duration_s']),
        strict=True,
    )
    for n, (t_src, t_render) in enumerate(pairs):
        a, b, stats = folder / f'src{n}.png', folder / f'ren{n}.png', folder / f'ssim{n}.txt'
        _ffmpeg(ctx, rub.reference_frame_argv(src, t_src, a))
        _ffmpeg(ctx, rub.reference_frame_argv(render, t_render, b))
        _ffmpeg(ctx, rub.ssim_argv(a, b, stats))
        ssims.append(rub.parse_ssim_all(stats.read_text()))
    # a silent source or render is recorded as not measurable (None), never a stop of the row
    speech_curve = _curve_if_audio(
        ctx, src, clip['start_s'], clip['end_s'] - clip['start_s'], folder / 'speech.txt'
    )
    mix_curve = _curve_if_audio(
        ctx, render, item['start_s'], item['duration_s'], folder / 'mix.txt'
    )
    speech = None if speech_curve is None else rub.energy_mean_lufs([v for _, v in speech_curve])
    mix = None if mix_curve is None else rub.energy_mean_lufs([v for _, v in mix_curve])
    return {
        'video': name, 'with_sound': bool(clip.get('with_sound')),
        'ssim': mean_of(ssims), 'speech_lufs': speech, 'mix_lufs': mix,
    }  # fmt: skip


def clip_dates(names: list[str]) -> dict[str, str]:
    """The local capture time (ISO 8601, no zone) of each clip name: contiguous blocks over ``DATED_DAYS`` days."""
    per_day = max(1, math.ceil(len(names) / DATED_DAYS))
    return {
        name: (
            DATED_FIRST_LOCAL
            + timedelta(
                days=DATED_DAY_GAP_DAYS * (n // per_day), minutes=DATED_SLOT_MINUTES * (n % per_day)
            )
        ).isoformat()
        for n, name in enumerate(names)
    }


def date_clips(ctx: Ctx, set_v: SetV, items: dict[str, Item]) -> dict[str, str]:
    """Give the fixed selection its capture times through the product route and keep them in the work dir."""
    names = sorted(f.name for f in set_v.of_kind('clip') if f.name in items)[:DATED_CLIPS]
    if not names:
        refuse('no clip of set V is in the library: nothing to give a capture time')
    dates = clip_dates(names)
    for name, taken in dates.items():
        ctx.api.post(
            ROUTE_CAPTURE_TIME,
            {'selection': {'media_ids': [items[name].image_id]}, 'set_taken_local': taken},
        )
    (ctx.work / DATES_NAME).write_text(json.dumps(dates, indent=2, sort_keys=True))
    return dates


def _job_state(api: Any, job_id: str, status: str, elapsed_s: float) -> str:
    """The last state the product served for a job that ended without completing, and the time the run waited:
    the stop message shows what the job said (``error_code``, ``error_message``, attempt, progress)."""
    job = api.get(f'/jobs/{job_id}')
    return (
        f'job {job_id} ended {status} after {elapsed_s:.0f} s; served '
        f'error_code={job.get("error_code")!r} error_message={job.get("error_message")!r} '
        f'attempt={job.get("attempt")}/{job.get("max_attempts")} progress={job.get("progress")!r}'
    )


def prepare_memories(ctx: Ctx) -> int:
    """Date a fixed selection of clips, build events and memories through the product, then render up to ten
    memories that hold clips and measure every clip: frames against the source span (ssim) and the loudness of
    the speech and of the mix (ebur128); written to ``memories_prepare.json`` (the dates to ``memories_dates.json``)."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
    names = video_names(items)
    date_clips(ctx, set_v, items)
    build_memories(ctx.api, JOB_TIMEOUT_S)
    judged = truth_rows(ctx.truth, ctx.set_v, 'people') if ctx.truth else []
    label = excluded_label(ctx, items, judged) if judged else None
    records: list[dict[str, Any]] = []
    for card in paged(ctx.api, ROUTE_MEMORIES, 'memories'):
        shots = ctx.api.get(ROUTE_MEMORY_TIMELINE.format(card['memory_id']))['timeline']['items']
        clips = [s for s in shots if s.get('clip')]
        if not clips or len(records) >= MEMORY_SAMPLE:
            continue
        began = time.monotonic()
        started = ctx.api.post(ROUTE_RENDERS.format(card['memory_id']), {'preset': RENDER_PRESET})
        status = wait_job(ctx.api, started['job_id'], JOB_TIMEOUT_S)
        if status != 'completed':
            refuse(
                f'the render of memory {card["memory_id"]} did not complete: '
                + _job_state(ctx.api, started['job_id'], status, time.monotonic() - began)
            )
        render = ctx.api.get(ROUTE_RENDER.format(started['render_id']))
        folder = ctx.work / 'memories' / card['memory_id']
        file = ctx.fetch.get_file(render['file_url'], folder / 'render.mp4')
        measured = []
        for n, shot in enumerate(clips):
            name = names[shot['clip']['image_id']]
            sub = folder / f'clip{n}'
            sub.mkdir(parents=True, exist_ok=True)
            row = clip_measures(ctx, set_v, name, shot, file, sub)
            spans = _excluded_spans(set_v, judged, label, name)
            row['in_excluded_span'] = (
                _overlaps(shot['clip']['start_s'], shot['clip']['end_s'], spans) if label else None
            )
            measured.append(row)
        records.append({'memory_id': card['memory_id'], 'clips': measured})
    (ctx.work / MEMORIES_NAME).write_text(json.dumps(records, indent=2))
    print(f'{len(records)} memories with clips rendered and measured: {ctx.work / MEMORIES_NAME}')
    return 0 if len(records) >= MEMORY_SAMPLE else EXIT_TOO_FEW


def row_memories(ctx: Ctx) -> list[dict[str, Any]]:
    """Each clip's frames match its source span, speech is audible and the music sits at least 6 dB below
    it, and no clip is of an excluded person (the worst clip of the 10 memories decides each bar)."""
    records = json.loads((ctx.work / MEMORIES_NAME).read_text())
    dates_path = ctx.work / DATES_NAME
    dated = len(json.loads(dates_path.read_text())) if dates_path.is_file() else None
    clips = [c for r in records for c in r['clips']]
    sound = [
        c
        for c in clips
        if c['with_sound'] and c['speech_lufs'] is not None and c['mix_lufs'] is not None
    ]
    ducks = [rub.music_below_speech_db(c['speech_lufs'], c['mix_lufs']) for c in sound]
    flagged = [c['in_excluded_span'] for c in clips]
    n = len(records)
    return [
        judge_threshold(MEMORY_CLIP_SSIM, min((c['ssim'] for c in clips if c['ssim'] is not None), default=None), n, clips=len(clips), dated_clips=dated),
        judge_threshold(MEMORY_MUSIC_BELOW_SPEECH_DB, min(ducks, default=None), n, clips_with_sound=len(sound)),
        judge_threshold(MEMORY_SPEECH_AUDIBLE, min((c['speech_lufs'] for c in sound), default=None), n),
        judge_threshold(
            MEMORY_EXCLUDED_CLIPS,
            sum(1 for x in flagged if x) if clips and all(x is not None for x in flagged) else None,
            n,
        ),
    ]  # fmt: skip
