#!/usr/bin/env python3
"""OpenProcessor side of the Immich comparison: one timed block through the product's own routes.

    PY=<repo>/.venv/bin/python
    $PY -m scripts.bench.immich_compare.op_cmp run --base-url http://127.0.0.1:<port> --key-file <file> \
        --compose-project <name> --gpu GPU-<uuid> --cpus <cpu list> --engine-metrics http://127.0.0.1:<port>/metrics \
        --engine-container <name> --set s1 --folder <the set's path as the API sees it> --label default \
        --run-tag r1 [--preset photo_library] [--encoder mobileclip] [--concurrency 1 --batch-size 8]
    $PY -m scripts.bench.immich_compare.op_cmp idle --compose-project <name> --gpu GPU-<uuid> --cpus <list> \
        --seconds 300 --run-tag idle1
    $PY -m scripts.bench.immich_compare.op_cmp delete --base-url ... --key-file ... --project cmp-s1-r1

Locations (``--data-root``, ``--report-dir``) fall back to ``OP_CMP_DATA_ROOT`` and ``OP_CMP_REPORT_DIR``.

Routes (``contracts/openapi/curation.json``): ``POST /curation/projects`` (a fresh ``library`` project per
run, so no run reuses another's work), ``GET`` then ``PUT .../processing`` (``--preset`` or ``--stages-on``:
the project's processing choice, set before any photo, and the served stages recorded in the row), ``GET`` then
``PUT .../library/encoder`` (``--encoder``), ``POST .../ingest/bulk`` (``folder`` or ``manifest``;
``concurrency`` and ``batch_size`` only when given, else the server defaults), ``GET .../ingest/bulk/{run_id}``
(the run's progress, 1 s), ``GET .../ingest/status`` (the product's total at the end). Stage counts come from
PostgreSQL through the stack's own ``postgres`` container (``analysis_ledger`` per kind and state, open
``jobs`` of the project, ``near_dup_pending``, photos, faces, text lines, renditions).

T1 "photo in to searchable": the first sample where the run has discovered every file, has none in flight
and has processed N (a photo's vectors are written in the same transaction as the photo, so a stored photo is
searchable). T2 "fully processed": the run is terminal, the project has no open job, no pending ledger row and
no pending near-duplicate mark, for 5 samples; a stage the choice leaves out writes a ``skipped`` row, which
is not pending. The key is read from a file and sent as ``Authorization: Bearer``; it is never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.immich_compare import cmpkit
from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.lib import api_auth
from src.config.projects import PROJECT_SLUG_MAX_LEN, is_valid_slug


SLUG = re.compile(r'[a-z0-9][a-z0-9-]*')
#: The stages of a processing choice (``ProcessingStages`` of ``src/schemas/curation/processing.py``).
PROCESSING_STAGES = (
    'detect', 'region', 'embed_crops', 'embed_frame', 'faces', 'ocr', 'near_duplicates', 'signals',
    'clustering', 'previews',
)  # fmt: skip
#: The engine series a row keeps the deltas of.
ENGINE_SERIES = (
    'op_frame_engine_stage_seconds_total', 'op_frame_engine_stage_observations_total',
    'op_frame_engine_plan_photos_total', 'op_frame_engine_plan_seconds_total',
    'op_frame_engine_images_total', 'op_frame_engine_triton_call_errors_total',
    'op_frame_engine_model_compute_seconds_total', 'op_frame_engine_model_queue_seconds_total',
    'op_frame_engine_model_exec_count_total',
)  # fmt: skip
TERMINAL = {'completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'}
OPEN_JOB = "('queued','running','paused','cancelling','interrupted')"
IDLE_SAMPLES = 5
STUCK_SAMPLES = 30
PROJECT_READY_S = 300


def http_client(base_url: str, key_file: Path) -> httpx.Client:
    key = key_file.read_text().strip()
    if not key:
        raise SystemExit(f'the key file {key_file} is empty')
    headers = api_auth.auth_headers(api_auth.ApiKey(key), base_url)
    return httpx.Client(base_url=base_url, headers=headers, timeout=120)


def project_slug(named: str | None, set_name: str, run_tag: str) -> str:
    """The comparison project's slug: ``named`` as given, or ``cmp-<set>-<run tag>`` made into a valid slug.

    The API refuses a slug over ``PROJECT_SLUG_MAX_LEN`` with 422 (the limit is the API's own constant, read
    from ``src.config.projects``), so a long tag keeps a readable head and ends in a short hash of the whole
    name: two tags never share a project and the same tag always gives the same slug.
    """
    if named is not None:
        if not is_valid_slug(named):
            raise SystemExit(
                f'not a valid project slug: {named!r} (lowercase letters, digits and single hyphens, '
                f'at most {PROJECT_SLUG_MAX_LEN} characters)'
            )
        return named
    name = re.sub(r'[^a-z0-9]+', '-', f'cmp-{set_name}-{run_tag}'.lower()).strip('-')
    if len(name) <= PROJECT_SLUG_MAX_LEN:
        return name
    digest = hashlib.sha256(name.encode()).hexdigest()[:6]
    head = name[: PROJECT_SLUG_MAX_LEN - len(digest) - 1].rstrip('-')
    return f'{head}-{digest}'


def create_project(http: httpx.Client, slug: str) -> dict[str, Any]:
    made = http.post(
        f'{curation_api_prefix()}/projects',
        json={'slug': slug, 'display_name': slug, 'kind': 'library'},
        headers={'Idempotency-Key': f'cmp-{slug}-{uuid.uuid4().hex[:8]}'},
    )
    made.raise_for_status()
    deadline = time.monotonic() + PROJECT_READY_S
    while time.monotonic() < deadline:
        project = cmpkit.json_object(
            http.get(f'{curation_api_prefix()}/projects/{slug}').raise_for_status()
        )
        status = (project.get('project') or project).get('status')
        if status == 'active':
            return project
        if status in ('failed', 'deleting', 'deleted'):
            raise SystemExit(f'project {slug} ended {status}')
        time.sleep(1.0)
    raise SystemExit(f'project {slug} was not active within {PROJECT_READY_S} s')


def stages_body(stages_on: list[str]) -> dict[str, bool]:
    """The ``stages`` of a ``ProcessingUpdate``: every stage named, on for the ones listed. An unknown name
    is refused here, so a typo cannot silently turn a stage off."""
    unknown = sorted(set(stages_on) - set(PROCESSING_STAGES))
    if unknown:
        raise SystemExit(
            f'unknown processing stage(s) {unknown}; the stages are {list(PROCESSING_STAGES)}'
        )
    return {stage: stage in stages_on for stage in PROCESSING_STAGES}


def choose_processing(
    http: httpx.Client, base: str, preset: str | None, stages_on: list[str] | None
) -> dict[str, Any] | None:
    """Set the project's processing choice (``--preset`` or ``--stages-on``) and answer the served view, or
    ``None`` when neither was asked (the project keeps its default, ``full``). The write carries the
    revision of the read before it."""
    if preset and stages_on is not None:
        raise SystemExit('give --preset or --stages-on, not both')
    if not preset and stages_on is None:
        return None
    revision = http.get(f'{base}/processing').raise_for_status().json()['revision']
    body: dict[str, Any] = {'expected_revision': revision}
    body.update({'preset': preset} if preset else {'stages': stages_body(stages_on or [])})
    return cmpkit.json_object(http.put(f'{base}/processing', json=body).raise_for_status())


def choose_encoder(http: httpx.Client, base: str, encoder: str | None) -> dict[str, Any]:
    """Set the library's encoder (``pe`` or ``mobileclip``) when asked, and answer the served view (the
    encoder in use is recorded either way)."""
    view = cmpkit.json_object(http.get(f'{base}/library/encoder').raise_for_status())
    if encoder and encoder != view.get('encoder'):
        view = cmpkit.json_object(
            http.put(
                f'{base}/library/encoder',
                json={'encoder': encoder, 'expected_revision': view['revision']},
            ).raise_for_status()
        )
    return view


def db_counts(db: str, slug: str) -> dict[str, int]:
    if not SLUG.fullmatch(slug):
        raise SystemExit(f'not a project slug: {slug!r}')
    p = f"(select id from projects where slug = '{slug}')"  # nosec B608  the slug is checked above
    sql = f"""
select 'photos', count(*) from photos where project_id = {p};
select 'ledger_' || kind || '_' || state, count(*) from analysis_ledger where project_id = {p} group by kind, state;
select 'jobs_open_' || kind, count(*) from jobs where project_id = {p} and status in {OPEN_JOB} group by kind;
select 'near_dup_pending', count(*) from near_dup_pending where project_id = {p};
select 'faces', count(*) from faces where project_id = {p};
select 'faces_assigned', count(*) from faces where project_id = {p} and person_item_key is not null;
select 'text_lines', count(*) from text_lines where project_id = {p};
select 'renditions', count(*) from photo_derivatives where project_id = {p};
select 'vector_gaps', count(*) from vector_gaps where project_id = {p};
"""  # nosec B608  the slug is checked above
    return {name: int(value) for name, value in cmpkit.psql(db, sql)}


def open_work(counts: dict[str, int]) -> dict[str, int]:
    """What is still open in one count sample, by name: ``ledger:<kind>`` (photos with a ``pending`` ledger row),
    ``job:<kind>`` (open jobs) and ``near_dup_marks``. Empty when the project is idle."""
    found = {
        f'ledger:{k.removeprefix("ledger_").removesuffix("_pending")}': v
        for k, v in counts.items()
        if k.startswith('ledger_') and k.endswith('_pending')
    }
    found |= {
        f'job:{k.removeprefix("jobs_open_")}': v
        for k, v in counts.items()
        if k.startswith('jobs_open_')
    }
    found['near_dup_marks'] = counts.get('near_dup_pending', 0)
    return {k: v for k, v in found.items() if v}


def stalled_sentence(open_: dict[str, int]) -> str:
    """The plain sentence a stalled run is served with: the stage that still holds work and how much, so a stall
    is never silent."""
    parts = []
    for name, n in sorted(open_.items()):
        kind, _, stage = name.partition(':')
        if kind == 'ledger':
            parts.append(f'{n} photos still wait on {stage}')
        elif kind == 'job':
            parts.append(f'{n} {stage} job(s) are open')
        else:
            parts.append(f'{n} near-duplicate marks are pending')
    return 'the run ended but ' + ('; '.join(parts) if parts else 'its counts stopped changing')


def engine_metrics(url: str) -> dict[str, float]:
    """The frame engine's counters that explain a run: stage seconds and calls, plan photos and seconds,
    images by status, call errors by code, model compute and queue seconds, executions."""
    return {k: v for k, v in cmpkit.scrape(url, 'op_frame_engine_').items()
            if cmpkit.parse_series_key(k)[0] in ENGINE_SERIES}  # fmt: skip


def counter_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """The counters that moved between two scrapes. A counter that went down means the engine restarted
    inside the block: the block is not read."""
    restarted = sorted(k for k in before if after.get(k, 0.0) < before[k])
    if restarted:
        raise SystemExit(
            f'the engine restarted during the block (counters went down: {restarted[:3]})'
        )
    return {
        k: round(after[k] - before.get(k, 0.0), 6) for k in after if after[k] != before.get(k, 0.0)
    }


def stage_seconds_per_call(delta: dict[str, float]) -> dict[str, float]:
    """Mean seconds per call of each stage that ran in ``delta``."""
    per_call: dict[str, float] = {}
    for key, seconds in delta.items():
        if key.startswith('op_frame_engine_stage_seconds_total'):
            calls = delta.get(key.replace('stage_seconds_total', 'stage_observations_total'), 0)
            if calls:
                per_call[cmpkit.parse_series_key(key)[1]['stage']] = round(seconds / calls, 4)
    return per_call


def engine_delta(
    before: dict[str, float], after: dict[str, float], container: str, t0: float
) -> dict[str, Any]:
    """Counter deltas over the run, seconds per call by stage, and the engine log lines that mark trouble."""
    delta = counter_delta(before, after)
    per_call = stage_seconds_per_call(delta)
    since = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0 - 1))
    logs = cmpkit.subprocess.run(  # nosec B603
        ['docker', 'logs', '--since', since, container],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    text = logs.stdout + logs.stderr
    return {
        'counter_delta': delta,
        'stage_seconds_per_call': per_call,
        'deadline_exceeded_delta': sum(v for k, v in delta.items() if 'DEADLINE_EXCEEDED' in k),
        'dropped_unit_lines': text.count('dropped while its unit still ran'),
        'warn_lines': sum(1 for line in text.splitlines() if ' WARN ' in line),
        'error_lines': sum(1 for line in text.splitlines() if ' ERROR ' in line),
    }


def run_block(args: argparse.Namespace) -> int:
    code, _row = timed_block(args)
    return code


def timed_block(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """One timed block: the exit code and the row it wrote (``stage_cost.py`` reads the engine counters
    from the row)."""
    report = cmpkit.location(args.report_dir, '--report-dir')
    rows = cmpkit.Jsonl(report / 'runs' / 'rows.jsonl')
    run_dir = report / 'runs' / f'op_{args.run_tag}'
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.manifest_host:
        n = sum(1 for line in args.manifest_host.read_text().splitlines() if line.strip())
    else:
        n = cmpkit.count_photos(
            cmpkit.set_dirs(cmpkit.location(args.data_root, '--data-root'))[args.set]
        )
    slug = project_slug(args.project, args.set, args.run_tag)
    options: dict[str, Any] = {}
    if args.concurrency is not None:
        options['concurrency'] = args.concurrency
    if args.batch_size is not None:
        options['batch_size'] = args.batch_size
    base_row = {
        'app': 'openprocessor', 'version': args.version, 'set': args.set, 'folder': args.folder, 'n': n,
        'label': args.label, 'run_tag': args.run_tag, 'gpu': args.gpu, 'project': slug,
        'bulk_options': options or 'server defaults', 'preset_asked': args.preset,
        'stages_on_asked': args.stages_on, 'encoder_asked': args.encoder, 'engine_pass': args.engine_pass,
    }  # fmt: skip
    before = cmpkit.gate_with_wait(args, args.compose_project)
    if before['gate']['refused']:
        row = {**base_row, 'status': 'refused', 'gate_before': before}
        rows.write(row)
        print(json.dumps({'refused': before['gate']['refused']}))
        return cmpkit.REFUSED_EXIT, row
    deadline = time.monotonic() + args.timeout
    db = args.pg_container or cmpkit.container_of(args.compose_project, 'postgres')
    samples = cmpkit.Jsonl(run_dir / 'samples.jsonl')
    with http_client(args.base_url, args.key_file) as http:
        create_project(http, slug)
        base = f'{curation_api_prefix()}/projects/{slug}'
        processing = choose_processing(http, base, args.preset, args.stages_on)
        encoder = choose_encoder(http, base, args.encoder)
        engine_before = engine_metrics(args.engine_metrics)
        sampler = cmpkit.Sampler(
            run_dir / 'resources.jsonl', args.compose_project, args.gpu
        ).start()
        t0 = time.time()
        started = (
            http.post(
                f'{base}/ingest/bulk',
                json={
                    **({'manifest': args.manifest} if args.manifest else {'folder': args.folder}),
                    **options,
                },
                headers={'Idempotency-Key': f'cmp-{slug}-bulk'},
            )
            .raise_for_status()
            .json()
        )
        run_id = started['run_id']
        first_searchable = searchable = run_done = full = None
        history: list[dict[str, Any]] = []
        idle_streak = stuck = 0
        run: dict[str, Any] = started
        status = 'timeout'
        while time.monotonic() < deadline:
            tick = time.monotonic()
            run = http.get(f'{base}/ingest/bulk/{run_id}').raise_for_status().json()
            prog = run['progress']
            counts = db_counts(db, slug)
            t = time.time()
            samples.write({'t': t, 'status': run['status'], 'progress': prog, 'counts': counts})
            if first_searchable is None and prog['ingested'] > 0:
                first_searchable = t
            if (
                searchable is None and prog['discovery_complete'] and prog['in_flight'] == 0
                and prog['processed'] >= prog['discovered'] and prog['waiting'] == 0
            ):  # fmt: skip
                searchable = t
            if run_done is None and run['status'] in TERMINAL:
                run_done = t
            quiet = run_done is not None and not open_work(counts)
            idle_streak = idle_streak + 1 if quiet else 0
            stuck = (
                stuck + 1
                if run_done is not None and history and counts == history[-1]['counts']
                else 0
            )
            history.append({'t': t, 'counts': counts, 'quiet': quiet})
            if idle_streak >= IDLE_SAMPLES:
                status = 'complete'
                break
            if stuck >= STUCK_SAMPLES:
                status = 'complete_stalled'  # run ended, counts still for good, some job or ledger row open
                break
            time.sleep(max(0.0, args.period - (time.monotonic() - tick)))
        if history and status != 'timeout':
            # T2 after the fact: the first sample of the final stretch where nothing changes any more.
            start = len(history) - 1
            while (
                start > 0
                and history[start - 1]['counts'] == history[-1]['counts']
                and (history[start - 1]['quiet'] == history[-1]['quiet'])
            ):
                start -= 1
            full = history[start]['t']
        last = history[-1]['counts'] if history else None
        sampler.stop()
        t_end = time.time()
        product_status = http.get(f'{base}/ingest/status').raise_for_status().json()
    after = cmpkit.gate_record(args.gpu, args.compose_project, args.cpus, tuple(args.allow_gpu_pid))

    def rel(t: float | None) -> float | None:
        return None if t is None else round(t - t0, 2)

    row = {
        **base_row, 'status': status, 'run_status': run['status'], 'run_id': run_id, 'started_at': t0,
        't_first_searchable_s': rel(first_searchable), 't1_searchable_s': rel(searchable),
        'processing_preset': processing and processing.get('preset'),
        'processing_stages': processing and processing.get('stages'),
        'encoder': encoder.get('encoder'), 'encoder_label': encoder.get('label'),
        'unmatched': [*cmpkit.UNMATCHED, f'CLIP pair not matched: ours runs {encoder.get("encoder")}'],
        'engine': engine_delta(engine_before, engine_metrics(args.engine_metrics), args.engine_container, t0),
        't_run_terminal_s': rel(run_done), 't2_full_s': rel(full),
        'photos_per_s_searchable': None if searchable is None else round(n / (searchable - t0), 2),
        'photos_per_s_full': None if full is None else round(n / (full - t0), 2),
        'progress_final': run['progress'], 'stage_s': run.get('stage_s'), 'decode_routes': run.get('decode_routes'),
        'final_counts': last, 'open_work': open_work(last) if last else {},
        'status_sentence': stalled_sentence(open_work(last)) if status == 'complete_stalled' and last else None,
        'product_status_total': product_status.get('total'),
        'resources': sampler.summary(t0, t_end), 'gate_before': before, 'gate_after': after,
    }  # fmt: skip
    rows.write(row)
    summary = {
        k: row[k] for k in ('status', 'n', 't1_searchable_s', 't2_full_s', 'photos_per_s_full')
    }
    if row['status_sentence']:
        summary['status_sentence'] = row['status_sentence']
    print(json.dumps(summary))
    return (0 if status == 'complete' else 4), row


def idle(args: argparse.Namespace) -> int:
    report = cmpkit.location(args.report_dir, '--report-dir')
    row = cmpkit.idle_sample(
        report / 'runs' / f'op_{args.run_tag}' / 'resources.jsonl', args.compose_project, args.gpu, args.seconds,
        args.cpus, tuple(args.allow_gpu_pid),
    )  # fmt: skip
    row.update(app='openprocessor', run_tag=args.run_tag, gpu_state=cmpkit.gpu_state(args.gpu))
    cmpkit.Jsonl(report / 'runs' / 'rows.jsonl').write(row)
    print(json.dumps(row))
    return 0


def delete(args: argparse.Namespace) -> int:
    with http_client(args.base_url, args.key_file) as http:
        reply = http.delete(
            f'{curation_api_prefix()}/projects/{args.project}', params={'confirm': args.project}
        )
        print(json.dumps({'project': args.project, 'status_code': reply.status_code}))
        return 0 if reply.status_code in (200, 202) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest='step', required=True)
    r = sub.add_parser('run', help='one timed block')
    r.add_argument('--base-url', required=True, help='the API root, e.g. http://127.0.0.1:4603')
    r.add_argument('--key-file', type=Path, required=True)
    r.add_argument('--compose-project', required=True)
    r.add_argument('--pg-container', help='default: the running container of service postgres')
    cmpkit.add_gate_arguments(r)
    cmpkit.add_location_arguments(r)
    r.add_argument('--set', required=True, choices=sorted(cmpkit.SET_NAMES))
    r.add_argument('--folder', help='the set folder as the API sees it (under a source root)')
    r.add_argument(
        '--manifest', help='a manifest file as the API sees it (one absolute image path per line)'
    )
    r.add_argument(
        '--manifest-host', type=Path, help='the same manifest on the host (N is its line count)'
    )
    r.add_argument(
        '--engine-metrics',
        required=True,
        help='the frame engine metrics URL, http://HOST:PORT/metrics',
    )
    r.add_argument(
        '--engine-container', required=True, help='the frame engine container (its log is read)'
    )
    r.add_argument('--label', required=True)
    r.add_argument('--run-tag', required=True)
    r.add_argument(
        '--project',
        help='default: cmp-<set>-<run-tag>, shortened with a hash to fit the API slug limit',
    )
    r.add_argument(
        '--version', default='unrecorded', help='the product version and image tag, for the row'
    )
    r.add_argument(
        '--preset', help='processing preset to set before the ingest (e.g. photo_library, full)'
    )
    r.add_argument('--stages-on', type=lambda v: [x for x in v.split(',') if x], metavar='A,B,C',
                   help='processing stages left on (all others off); instead of --preset')  # fmt: skip
    r.add_argument(
        '--encoder', choices=['pe', 'mobileclip'], help='library encoder to set before the ingest'
    )
    r.add_argument('--engine-pass', default='throughput', choices=['throughput', 'attribution'],
                   help='attribution: the engine runs with OP_FRAME_ENGINE_STAGE_SYNC=1 (the row says so)')  # fmt: skip
    r.add_argument('--concurrency', type=int)
    r.add_argument('--batch-size', type=int)
    r.add_argument('--timeout', type=float, default=3600.0)
    r.add_argument('--period', type=float, default=1.0)
    i = sub.add_parser('idle', help='T11: sample the idle stack')
    i.add_argument('--compose-project', required=True)
    i.add_argument('--gpu', required=True)
    i.add_argument('--cpus', required=True)
    i.add_argument('--allow-gpu-pid', action='append', default=[], metavar='PID')
    cmpkit.add_location_arguments(i)
    i.add_argument('--seconds', type=float, default=300)
    i.add_argument('--run-tag', required=True)
    d = sub.add_parser('delete', help='delete one comparison project')
    d.add_argument('--base-url', required=True)
    d.add_argument('--key-file', type=Path, required=True)
    d.add_argument('--project', required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return {'run': run_block, 'idle': idle, 'delete': delete}[args.step](args)


if __name__ == '__main__':
    sys.exit(main())
