"""Video kit rows on the video engine: ``engine`` (speed, cards, host frames), ``objects`` and ``transcript``.

The engine is a separate DeepStream program: its container licence forbids publishing timings. Every number the
``engine`` row measures is therefore *private*: :func:`split_private` removes it from the rows the kit prints and
writes to ``--work``, and the full rows go to ``--out`` (refused when the path is inside the git tree and not
ignored). Counts that are not timings (host frame bytes, GPU 1 processes, decode errors) stay public.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from prometheus_client.parser import text_string_to_metric_families

from scripts.bench._eval_api import post_when_free, refuse
from scripts.bench._video_eval_bars import (
    ENGINE_CLASSES,
    ENGINE_GPU1_PROCESSES,
    ENGINE_HOURS_PER_WALL_HOUR_4K,
    ENGINE_HOURS_PER_WALL_HOUR_1080P,
    ENGINE_IMAGE_PUSHED,
    ENGINE_LICENCE_FILES,
    ENGINE_SHARE_OF_NVDEC_CEILING,
    ENGINE_TWO_CARD_SCALING,
    FORBIDDEN_GPU,
    HOST_FRAME_BYTES,
    INT8_RECALL_DROP,
    INT8_STAGE_SPEEDUP,
    JOB_TIMEOUT_S,
    OBJECTS_PRECISION_AT_10,
    OBJECTS_RECALL_AT_10,
    OBJECTS_SPAN_IN_CHUNK,
    PHONE_CLASSES,
    PRIVATE_BARS,
    TIMING_REPETITIONS,
    TRANSCRIPT_CUE_MISMATCHES,
    TRANSCRIPT_DOWN_WORDS,
    TRANSCRIPT_PURGE_LEFT,
    TRANSCRIPT_WORD_AT_MOMENT,
    UHD_CLASS,
    judge_rate,
    judge_threshold,
    median_of,
    ratio,
    recorded_row,
    video_hours_per_wall_hour,
    void_under_load,
)
from scripts.bench._video_eval_ctx import Ctx, HttpOt, library_items, library_tiles
from scripts.bench._video_eval_names import (
    ENGINE_SERIES,
    ROUTE_ANALYSE,
    ROUTE_CAPTION,
    ROUTE_QUEUES,
    ROUTE_SEARCH,
    ROUTE_SETTINGS,
    ROUTE_TRASH_EMPTY,
    ROUTE_TRASH_PHOTOS,
    ROUTE_VIDEO,
)
from scripts.bench._video_eval_rows_search import (
    CAPTION_TIME_TOLERANCE_S,
    MOMENT_RECALL_K,
    MOMENT_SLACK_S,
    SEARCH_LIMIT,
    compare_cues,
    in_span,
    probe_words,
    ranked_names,
    recall_at_k,
    search_tiles,
    video_names,
    vtt_cues,
)
from scripts.bench._video_set_v_input import object_truth


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._video_set_v_input import VideoFile


ENGINE_POLL_S = 5.0
TRANSCRIPT_WORD_SLACK_S = 2.0  # "the moment within 2 s"
TRANSCRIPT_CLIPS = 3
ENGINE_SERVICES = ('video-engine-0', 'video-engine-1')
OT_NOT_FOUND = 404
OT_TOKEN_ENV = 'OP_EVAL_TRANSCRIBE_TOKEN'  # nosec B105  the name of an environment variable
TERMINAL_ANALYSIS = frozenset({'done', 'refused'})
OT_CAPTIONS = '/api/files/{}/captions?speaker_placeholder=Speaker%20{{number}}'
OT_FILE = '/api/files/{}'


# --- the engine's own series ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Counters:
    """The video engines' counters at one moment, added over every engine and label."""

    decoded: float = 0.0
    inferred: float = 0.0
    stills: float = 0.0
    decode_errors: float = 0.0
    host_bytes: float = 0.0
    media_seconds: float = 0.0
    windows: float = 0.0

    def minus(self, before: Counters) -> Counters:
        return Counters(*(a - b for a, b in zip(self._values(), before._values(), strict=True)))

    def plus(self, other: Counters) -> Counters:
        return Counters(*(a + b for a, b in zip(self._values(), other._values(), strict=True)))

    def _values(self) -> tuple[float, ...]:
        return (
            self.decoded, self.inferred, self.stills, self.decode_errors,
            self.host_bytes, self.media_seconds, self.windows,
        )  # fmt: skip


def read_counters(text: str) -> Counters:
    """The engine series of one metrics page (``ENGINE_SERIES``); a series never counted is 0.

    The engine's exposer serves the Prometheus text format, so the Prometheus parser reads it: the OpenMetrics
    parser refuses a counter typed under its ``_total`` name."""
    totals: dict[str, float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            totals[sample.name] = totals.get(sample.name, 0.0) + sample.value
    s = ENGINE_SERIES
    return Counters(*(totals.get(f'{s[key]}_total', 0.0) for key in Counters.__dataclass_fields__))


def read_all(ctx: Ctx) -> Counters:
    total = Counters()
    for url in ctx.engine_metrics_urls:
        total = total.plus(read_counters(ctx.fetch.get_url_text(url)))
    return total


# --- GPU process lists --------------------------------------------------------------------------------------------


def parse_gpu_processes(gpus_csv: str, apps_csv: str) -> dict[int, list[int]]:
    """Compute process ids per GPU index from two ``nvidia-smi --format=csv,noheader`` answers.

    ``gpus_csv`` is ``--query-gpu=index,gpu_bus_id`` and ``apps_csv`` is ``--query-compute-apps=gpu_bus_id,pid``."""
    index_of = {}
    for line in gpus_csv.strip().splitlines():
        index, _, bus = line.partition(',')
        index_of[bus.strip()] = int(index)
    pids: dict[int, list[int]] = {i: [] for i in index_of.values()}
    for line in apps_csv.strip().splitlines():
        bus, _, pid = line.partition(',')
        if bus.strip() in index_of:
            pids[index_of[bus.strip()]].append(int(pid))
    return pids


def nvidia_smi_processes() -> dict[int, list[int]]:
    """The compute process ids of every GPU, from ``nvidia-smi`` (bounded; the real run's default)."""
    gpus = _smi(['--query-gpu=index,gpu_bus_id', '--format=csv,noheader'])
    apps = _smi(['--query-compute-apps=gpu_bus_id,pid', '--format=csv,noheader'])
    return parse_gpu_processes(gpus, apps)


def engine_pids_of(project: str) -> set[int]:
    """Host pids of the video engine containers of compose project ``project`` (``docker top``; bounded).

    GPU 1 belongs to another stack: only these pids count against the "never on GPU 1" bar."""
    pids: set[int] = set()
    for service in ENGINE_SERVICES:
        ids = _docker(['compose', '-p', project, 'ps', '-q', service]).split()
        for container in ids:
            top = _docker(['top', container, '-eo', 'pid']).split()[1:]
            pids.update(int(p) for p in top if p.isdigit())
    return pids


def _docker(args: list[str]) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell
        ['docker', *args], capture_output=True, text=True, timeout=60, check=False
    )
    if done.returncode:
        refuse(
            f'docker {" ".join(args[:3])} failed ({done.returncode}): the engine processes cannot be listed'
        )
    return done.stdout


def engine_processes_on(ctx: Ctx, gpu: int) -> int:
    """Processes of this stack's video engine on ``gpu`` (a foreign process there is not counted)."""
    if ctx.engine_pids is None and not ctx.compose_project:
        refuse(
            'the engine row needs --compose-project (the stack under test) to tell its processes from foreign ones'
        )
    mine = ctx.engine_pids() if ctx.engine_pids else engine_pids_of(str(ctx.compose_project))
    return len(set((ctx.gpu_processes or nvidia_smi_processes)().get(gpu, [])) & mine)


def _smi(args: list[str]) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell
        ['nvidia-smi', *args], capture_output=True, text=True, timeout=30, check=False
    )
    if done.returncode:
        refuse(f'nvidia-smi failed ({done.returncode}): the GPU process list cannot be read')
    return done.stdout


# --- private output -----------------------------------------------------------------------------------------------


def require_private_out(out: Path | None, repo_root: Path) -> Path:
    """``--out`` for a timing run: required, and not a path git would track (inside the tree unless ignored)."""
    if out is None:
        refuse(
            '--timing on the engine row needs --out (DeepStream timings are written only to a private path)'
        )
    path = out.resolve()
    if path.is_relative_to(repo_root):
        ignored = subprocess.run(  # nosec B603 B607  fixed argv, no shell
            ['git', '-C', str(repo_root), 'check-ignore', '-q', str(path)], check=False, timeout=30
        )
        if ignored.returncode != 0:
            refuse(
                f'--out {out} is inside the git tree and not ignored: timings never go to a tracked path'
            )
    return path


def split_private(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows as the kit may print and store them: the value of a private bar is replaced by ``private``."""
    return [
        {**r, 'value': 'private'} if r['bar'] in PRIVATE_BARS and r.get('value') is not None else r
        for r in rows
    ]


# --- the engine row -----------------------------------------------------------------------------------------------


def clips_of(ctx: Ctx, classes: tuple[str, ...]) -> list[VideoFile]:
    return [f for f in ctx.need_set_v().of_kind('clip') if f.codec_class in classes]


def _backlog_done(ctx: Ctx, ids: list[str]) -> bool:
    """Every ledger row of the videos done: the served backlog is complete, then each video's own state."""
    backlog = ctx.api.get(ROUTE_QUEUES).get('video_backlog')
    if backlog is not None and backlog['videos_done'] < backlog['videos_total']:
        return False
    states = [ctx.api.get(ROUTE_VIDEO.format(i)).get('analysis', {}).get('state') for i in ids]
    if any(s == 'refused' for s in states):
        refuse(
            'a video of the speed set was refused by the engine: the rate of the set cannot be scored'
        )
    return all(s in TERMINAL_ANALYSIS for s in states)


def _wait_analysed(ctx: Ctx, ids: list[str]) -> int:
    """Wait (bounded) until the backlog and every video are done; the most compute processes seen on GPU 1."""
    deadline = ctx.clock() + JOB_TIMEOUT_S
    on_gpu1 = 0
    while True:
        on_gpu1 = max(on_gpu1, engine_processes_on(ctx, FORBIDDEN_GPU))
        if _backlog_done(ctx, ids):
            return on_gpu1
        if ctx.clock() > deadline:
            refuse(f'the analysis of {len(ids)} videos did not finish within {JOB_TIMEOUT_S:.0f} s')
        ctx.sleep(ENGINE_POLL_S)


def _engine_rep(ctx: Ctx, ids: list[str]) -> dict[str, Any]:
    """One re-analysis of ``ids``: wall seconds, load, the counters it moved and GPU 1 processes seen."""
    load = ctx.load_average()
    before = read_all(ctx)
    start = ctx.clock()
    post_when_free(ctx.api, ROUTE_ANALYSE, {'selection': {'image_ids': ids}}, JOB_TIMEOUT_S)
    on_gpu1 = _wait_analysed(ctx, ids)
    wall = ctx.clock() - start
    return {'wall': wall, 'load': load, 'moved': read_all(ctx).minus(before), 'gpu1': on_gpu1}


def nvdec_ceiling(ctx: Ctx, cls: str, gpu: int, fps: float) -> float | None:
    """MS14's parallel-NVDEC ceiling of ``cls`` on ``gpu`` as video seconds per wall second (median over clips)."""
    cards = ctx.measurements.get('decode_parallel', {}).get(cls, {})
    medians = [c[str(gpu)]['median'] for c in cards.values() if c.get(str(gpu), {}).get('median')]
    return median_of(medians) / fps if medians and fps else None


def _measure_classes(ctx: Ctx) -> tuple[dict[str, dict[str, Any]], int]:
    """Per codec class: its video seconds, fps and the repetitions' walls, counters and load."""
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
    reps = TIMING_REPETITIONS if ctx.timing else 1
    out: dict[str, dict[str, Any]] = {}
    gpu1 = 0
    for cls in ENGINE_CLASSES:
        files = [f for f in clips_of(ctx, (cls,)) if f.name in items]
        if not files:
            continue
        ids = [items[f.name].image_id for f in files]
        runs = [_engine_rep(ctx, ids) for _ in range(reps)]
        gpu1 = max(gpu1, *(r['gpu1'] for r in runs))
        out[cls] = {
            'video_s': sum(f.duration_s for f in files), 'fps': median_of([f.fps for f in files]),
            'runs': runs, 'videos': len(files),
        }  # fmt: skip
    return out, gpu1


def _rates(measured: dict[str, dict[str, Any]], classes: tuple[str, ...]) -> list[float]:
    """Video hours per wall hour of ``classes`` taken together, one per repetition."""
    present = [measured[c] for c in classes if c in measured]
    if not present:
        return []
    return [
        video_hours_per_wall_hour(
            sum(m['video_s'] for m in present), sum(m['runs'][i]['wall'] for m in present)
        )
        for i in range(min(len(m['runs']) for m in present))
    ]


def _timing_rows(ctx: Ctx, measured: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    load = max((r['load'] for m in measured.values() for r in m['runs']), default=0.0)
    phone, uhd = _rates(measured, PHONE_CLASSES), _rates(measured, (UHD_CLASS,))
    rows = []
    if len(ctx.gpus) == 1:
        gpu = ctx.gpus[0]
        for bar, rates in (
            (ENGINE_HOURS_PER_WALL_HOUR_1080P, phone),
            (ENGINE_HOURS_PER_WALL_HOUR_4K, uhd),
        ):
            rows.append(
                judge_threshold(
                    bar, median_of(rates) if rates else None, gpu=gpu, repetitions=len(rates)
                )
            )
        for cls, m in measured.items():
            ceiling = nvdec_ceiling(ctx, cls, gpu, m['fps'])
            rate = median_of(
                [video_hours_per_wall_hour(m['video_s'], r['wall']) for r in m['runs']]
            )
            rows.append(
                judge_threshold(ENGINE_SHARE_OF_NVDEC_CEILING, ratio(rate, ceiling) if ceiling else None,
                                codec_class=cls, gpu=gpu, note=None if ceiling else 'no MS14 parallel-NVDEC row')
            )  # fmt: skip
    else:
        rows.append(_scaling_row(ctx, phone, uhd))
    return [void_under_load(r, load) for r in rows]


def _scaling_row(ctx: Ctx, phone: list[float], uhd: list[float]) -> dict[str, Any]:
    """Two cards over one card on the same set: the lower of the 1080p mix and the 4K class."""
    if ctx.one_card is None:
        return judge_threshold(
            ENGINE_TWO_CARD_SCALING, None, note='needs --one-card (the --out of the --gpu run)'
        )
    one = ctx.one_card
    scales = [
        ratio(median_of(two), one[key])
        for key, two in (('phone', phone), ('uhd', uhd))
        if two and one.get(key)
    ]
    scale_values = [s for s in scales if s is not None]
    return judge_threshold(
        ENGINE_TWO_CARD_SCALING, min(scale_values) if scale_values else None, gpus=list(ctx.gpus)
    )


def _photo_rate(ctx: Ctx, ids: list[str]) -> float:
    """Photos per second the library ingests while the videos analyse (recorded, no bar)."""
    from scripts.bench._eval_api import ingest
    from scripts.bench._video_set_v_input import truth_rows

    if ctx.ingest_root is None:
        refuse('--with-photo-ingest needs --ingest-root (the truth folder as the API sees it)')
    frames = [
        {'file': f['file'], 'video': f['video']} for f in truth_rows(ctx.truth, ctx.set_v, 'frames')
    ]
    post_when_free(ctx.api, ROUTE_ANALYSE, {'selection': {'image_ids': ids}}, JOB_TIMEOUT_S)
    start = ctx.clock()
    ingest(ctx.api, frames, ctx.ingest_root, 'video_engine_backlog')
    rate = len(frames) / (ctx.clock() - start)
    _wait_analysed(ctx, ids)
    return rate


def row_licence(ctx: Ctx) -> list[dict[str, Any]]:
    """Until the owner's licence yes: the engine image was never pushed and no LICENSE file is in its folder.

    After it (``--licence-yes``): the LICENSE file and the ATTRIBUTION line are there. ``--measurements`` carries
    ``image_pushed`` (a count from ``docker manifest inspect`` of the public repository; the coordinator writes it)."""
    folder = ctx.repo_root / 'engine' / 'video_engine'
    licences = [p for p in folder.glob('LICENSE*') if p.is_file()] if folder.is_dir() else []
    attributed = 'video engine' in (ctx.repo_root / 'ATTRIBUTION.md').read_text().lower()
    if ctx.licence_yes:
        missing = int(not licences) + int(not attributed)
        return [
            judge_threshold(
                ENGINE_LICENCE_FILES,
                missing,
                phase='after the owner yes',
                licences=len(licences),
                attributed=attributed,
            )
        ]
    pushed = ctx.measurements.get('image_pushed')
    return [
        judge_threshold(ENGINE_IMAGE_PUSHED, pushed, note=None if pushed is not None else 'no image_pushed in --measurements'),
        judge_threshold(ENGINE_LICENCE_FILES, len(licences), phase='before the owner yes'),
    ]  # fmt: skip


def row_int8(ctx: Ctx) -> list[dict[str, Any]]:
    """The INT8 rule as a recorded row (RV6 decides, the gate confirms): ``--measurements`` ``int8``.

    INT8 becomes the default only if its PGIE stage is at least 1.2 times faster and its recall drops at most 0.01.
    The recall bar is scored only once the speed-up bar passed: a slower or unmeasured stage keeps FP16, so the recall
    is kept as a number and not judged."""
    entry = ctx.measurements.get('int8') or {}
    speed = judge_threshold(INT8_STAGE_SPEEDUP, entry.get('stage_speedup'), precision=ctx.precision)
    if speed['verdict'] == 'pass':
        recall = judge_threshold(
            INT8_RECALL_DROP, entry.get('recall_drop'), precision=ctx.precision
        )
    else:
        recall = recorded_row(
            INT8_RECALL_DROP.name,
            entry.get('recall_drop'),
            note='not scored: the PGIE stage is not measured at 1.2 times faster, FP16 stays',
        )
    return [recall, speed]


def row_engine(ctx: Ctx) -> list[dict[str, Any]]:
    """Video hours analysed per wall hour, end to end, with the share of NVDEC's ceiling, the two-card scaling,
    GPU 1 processes, host frame bytes, the image and licence rule and the INT8 rule.

    Speed bars are scored only with ``--timing`` (three repetitions, load recorded, void above the load limit)."""
    if not ctx.gpus or FORBIDDEN_GPU in ctx.gpus:
        refuse(
            f'the engine row needs --gpu 0, --gpu 2 or --gpus 0,2 (GPU {FORBIDDEN_GPU} is never used)'
        )
    if not ctx.engine_metrics_urls:
        refuse('the engine row needs --engine-metrics (one URL per engine)')
    if ctx.timing:
        require_private_out(ctx.out, ctx.repo_root)
    measured, gpu1 = _measure_classes(ctx)
    if not measured:
        refuse('no clip of the speed classes is registered in this library')
    moved = Counters()
    for m in measured.values():
        for r in m['runs']:
            moved = moved.plus(r['moved'])
    rows = [
        judge_threshold(HOST_FRAME_BYTES, moved.host_bytes if moved.windows else None, windows=int(moved.windows),
                        decode_errors=int(moved.decode_errors)),
        judge_threshold(ENGINE_GPU1_PROCESSES, gpu1, gpus=list(ctx.gpus)),
    ]  # fmt: skip
    rows += _timing_rows(ctx, measured) if ctx.timing else []
    if ctx.with_photo_ingest:
        ids = [
            i.image_id
            for f in clips_of(ctx, ENGINE_CLASSES)
            if (i := library_items(ctx.api, library_tiles(ctx.api), ctx.set_v).get(f.name))
        ]
        rows.append(
            recorded_row(
                'photo_ingest_rate_during_backlog',
                _photo_rate(ctx, ids),
                value_unit='photos per s',
            )
        )
    return [*rows, *row_licence(ctx), *row_int8(ctx)]


# --- the objects row ----------------------------------------------------------------------------------------------


def require_class_name(value: object) -> str:
    """A class travels by name: an index (an int or digits) is refused, never mapped."""
    if not isinstance(value, str) or not value.strip() or value.strip().isdigit():
        refuse(f'object truth names a class by index or empty ({value!r}): classes are names only')
    return value


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    top = ranked[:k]
    return len(set(top) & relevant) / len(top) if top else None


def _filter_tiles(api: Any, class_name: str) -> list[dict[str, Any]]:
    tiles: list[dict[str, Any]] = api.get(
        ROUTE_SEARCH, class_name=class_name, media_kind='video', limit=SEARCH_LIMIT
    )['photos']
    return tiles


def row_objects(ctx: Ctx) -> list[dict[str, Any]]:
    """Recall and precision at 10 over videos of DV14b's queries, by two routes (the class as typed words and
    the ``class_name`` filter with ``media_kind = video``); the served object moment inside a judged chunk."""
    truth = object_truth(ctx.truth, ctx.need_set_v())
    names = video_names(library_items(ctx.api, library_tiles(ctx.api), ctx.set_v))
    arms = {
        'words': lambda q: search_tiles(ctx.api, q['class_name']),
        'filter': lambda q: _filter_tiles(ctx.api, q['class_name']),
    }
    rows = []
    for arm, fetch in arms.items():
        recalls, precisions, in_k, in_n = [], [], 0, 0
        for q in truth.queries:
            require_class_name(q['class_name'])
            relevant = {c['video'] for c in q['clips']}
            tiles = fetch(q)
            top = ranked_names(tiles, names)[:MOMENT_RECALL_K]
            recalls.append(recall_at_k(top, relevant, MOMENT_RECALL_K))
            precisions.append(precision_at_k(top, relevant, MOMENT_RECALL_K))
            for tile in tiles:
                video, moment = names.get(tile['image_id']), tile.get('moment')
                if video in relevant and video in top:
                    in_n += 1
                    chunks = [
                        (c['start_s'], c['end_s'])
                        for c in truth.chunks.get(video, [])
                        if q['class_name'] in c['classes']
                    ]
                    in_k += bool(
                        moment
                        and moment.get('why') == 'object'
                        and in_span(moment['t_s'], chunks, MOMENT_SLACK_S)
                    )
        n = sum(r is not None for r in recalls)
        rows += [
            judge_threshold(OBJECTS_RECALL_AT_10, _mean(recalls), n, arm=arm),
            judge_threshold(OBJECTS_PRECISION_AT_10, _mean(precisions), n, arm=arm),
            judge_rate(OBJECTS_SPAN_IN_CHUNK, in_k, in_n, arm=arm),
        ]
    return rows


def _mean(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


# --- the transcript row -------------------------------------------------------------------------------------------


def speech_clips(ctx: Ctx) -> list[VideoFile]:
    clips = [f for f in ctx.need_set_v().of_kind('clip') if f.derive_op == 'speech'][
        :TRANSCRIPT_CLIPS
    ]
    if len(clips) < TRANSCRIPT_CLIPS:
        refuse(f'set V has {len(clips)} speech clips; the transcript row needs {TRANSCRIPT_CLIPS}')
    return clips


def speech_track(detail: dict[str, Any]) -> dict[str, Any] | None:
    return next((t for t in detail.get('captions', []) if t.get('source') == 'speech'), None)


def _wait_transcribed(ctx: Ctx, ids: list[str]) -> None:
    deadline = ctx.clock() + JOB_TIMEOUT_S
    while True:
        states = {ctx.api.get(ROUTE_VIDEO.format(i))['transcript']['state'] for i in ids}
        if states <= {'done'}:
            return
        if states & {'failed', 'not_connected', 'off'} or ctx.clock() > deadline:
            refuse(f'the transcripts did not reach done (states {sorted(states)})')
        ctx.sleep(ENGINE_POLL_S)


def set_transcript_switch(ctx: Ctx, on: bool) -> bool:
    """Set the library switch ``video_transcript``; the value it had."""
    current = ctx.api.get(ROUTE_SETTINGS)
    if current['video_transcript'] != on:
        ctx.api.patch(
            ROUTE_SETTINGS, {'video_transcript': on, 'expected_revision': current['revision']}
        )
    return bool(current['video_transcript'])


def erase_video(ctx: Ctx, image_id: str) -> None:
    """Trash one video and empty the trash (the purge job); waits for the job it starts."""
    from scripts.bench._eval_api import wait_job

    ctx.api.post(ROUTE_TRASH_PHOTOS, {'selection': {'image_ids': [image_id]}})
    count = ctx.api.post(ROUTE_TRASH_EMPTY, {'dry_run': True})['n_items']
    emptied = ctx.api.post(ROUTE_TRASH_EMPTY, {'confirm_count': count})
    if emptied.get('job_id'):
        wait_job(ctx.api, emptied['job_id'], JOB_TIMEOUT_S)


def http_ot(ctx: Ctx) -> HttpOt:
    """OpenTranscribe of the wave stack: ``--transcribe-url`` and the token in ``$OP_EVAL_TRANSCRIBE_TOKEN``."""
    token = os.environ.get(OT_TOKEN_ENV)
    if not ctx.transcribe_url or not token:
        refuse(
            f"the transcript row needs --transcribe-url and ${OT_TOKEN_ENV} (the wave stack's own OpenTranscribe)"
        )
    return HttpOt(ctx.transcribe_url, token)


def one_card_rates(path: Path) -> dict[str, float]:
    """The 1080p-mix and 4K rates of an earlier single-card run, read from its private ``--out`` file."""
    rows = {r['bar']: r['value'] for r in json.loads(path.read_text())['checks']}
    pairs = {
        'phone': ENGINE_HOURS_PER_WALL_HOUR_1080P.name,
        'uhd': ENGINE_HOURS_PER_WALL_HOUR_4K.name,
    }
    return {
        key: float(rows[name])
        for key, name in pairs.items()
        if isinstance(rows.get(name), int | float)
    }


def row_transcript(ctx: Ctx) -> list[dict[str, Any]]:
    """3 speech clips against the live wave stack's own OpenTranscribe: the stored cues equal its ``/captions``
    answer, a spoken word is found at its moment, an erase leaves nothing in OpenTranscribe. With ``--ot-stopped``
    only the last check runs: analysis done and the served state ``not_connected``."""
    ot = ctx.transcribe or http_ot(ctx)
    if not ctx.transcribe_files:
        refuse(
            'the transcript row needs --transcribe-files (clip file name to OpenTranscribe file uuid)'
        )
    clips = speech_clips(ctx)
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
    ids = [items[f.name].image_id for f in clips]
    if ctx.ot_stopped:
        return [_down_row(ctx, ids)]
    was_on = set_transcript_switch(ctx, True)
    try:
        _wait_transcribed(ctx, ids)
        read_vtt = ctx.vtt_cues or vtt_cues
        bad = compared = found = probed = 0
        ot_texts: dict[str, str] = {}
        ot_cues: dict[str, list[Any]] = {}
        for f, image_id in zip(clips, ids, strict=True):
            status, text = ot.get(OT_CAPTIONS.format(ctx.transcribe_files[f.name]))
            if status != 200:
                refuse(f'OpenTranscribe answered {status} for the captions of {f.name}')
            truth = read_vtt(text)
            track = speech_track(ctx.api.get(ROUTE_VIDEO.format(image_id)))
            served = (
                read_vtt(ctx.fetch.get_text(ROUTE_CAPTION.format(image_id, track['caption_id'])))
                if track
                else []
            )
            bad += compare_cues(truth, served, CAPTION_TIME_TOLERANCE_S)
            compared += len(truth)
            ot_cues[f.name], ot_texts[f.name] = truth, ' '.join(t for _, _, t in truth)
        names = video_names(items)
        for video, words in probe_words(ot_texts).items():
            for word in words[:1]:
                probed += 1
                found += _word_found(ctx, names, video, word, ot_cues[video])
        victim = clips[-1]
        erase_video(ctx, ids[-1])
        left, _ = ot.get(OT_FILE.format(ctx.transcribe_files[victim.name]))
        purge_left = int(left != OT_NOT_FOUND)
    finally:
        set_transcript_switch(ctx, was_on)
    return [
        judge_threshold(TRANSCRIPT_CUE_MISMATCHES, bad, compared),
        judge_rate(TRANSCRIPT_WORD_AT_MOMENT, found, probed),
        judge_threshold(TRANSCRIPT_PURGE_LEFT, purge_left, 1, erased=victim.name),
    ]


def _word_found(ctx: Ctx, names: dict[str, str], video: str, word: str, cues: list[Any]) -> bool:
    """The video is in the first 10 for ``word`` and its served moment is within 2 s of a cue that says it."""
    spans = [(s, e) for s, e, text in cues if word in text.lower()]
    tiles = [
        t
        for t in search_tiles(ctx.api, word)[:MOMENT_RECALL_K]
        if names.get(t['image_id']) == video
    ]
    return any(
        t.get('moment') and in_span(t['moment']['t_s'], spans, TRANSCRIPT_WORD_SLACK_S)
        for t in tiles
    )


def _down_row(ctx: Ctx, ids: list[str]) -> dict[str, Any]:
    """With OpenTranscribe stopped: each video's analysis is done and its transcript says it is not connected."""
    wrong = []
    for image_id in ids:
        detail = ctx.api.get(ROUTE_VIDEO.format(image_id))
        ok = (
            detail['analysis']['state'] == 'done'
            and detail['transcript']['state'] == 'not_connected'
            and detail['transcript']['words']
        )
        if not ok:
            wrong.append(detail['file_name'])
    return judge_threshold(TRANSCRIPT_DOWN_WORDS, len(wrong), len(ids), files=wrong)
