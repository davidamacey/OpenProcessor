#!/usr/bin/env python3
"""Immich with machine learning on one GPU, for the Immich comparison: the stack and one timed block per call.

Reuses ``scripts/bench/immich_stack.py`` (the release compose out of an Immich checkout, the bootstrap, the
private files); this tool adds what that no-ML stack leaves out: the ML service on one card by UUID, the
public sets mounted read-only, cpuset and memory caps, and one timed block per call.

    PY=<repo>/.venv/bin/python
    export OP_CMP_DATA_ROOT=<public sets> OP_CMP_WORK_DIR=<scratch> OP_CMP_REPORT_DIR=<report folder>
    $PY -m scripts.bench.immich_compare.immich_cmp version-check             # before every Immich group
    $PY -m scripts.bench.immich_compare.immich_cmp write --immich-repo <checkout> --gpu GPU-<uuid> --cpuset 0-11,24-35
    $PY -m scripts.bench.immich_compare.immich_cmp run --set s1 --label default --run-tag r1 \
        --gpu GPU-<uuid> --cpus 0-11,24-35 [--rung 8] [--clip-model NAME] [--face-min-score 0.5]
    $PY -m scripts.bench.immich_compare.immich_cmp idle --seconds 300 --run-tag idle1 --gpu GPU-<uuid> --cpus ...
    $PY -m scripts.bench.immich_compare.immich_cmp down

``version-check`` asks GitHub for the latest stable Immich release (``gh api repos/immich-app/immich/releases/latest``,
which never returns a pre-release) and lists the recent releases; it exits 3 when the tag this tool is set to
(``--immich-tag``, default the pin of ``immich_stack.py``) is not that release. ``run`` repeats the check against the
running server (``GET /server/version``) before the timed part, writes ``immich_latest_stable`` and
``immich_running`` into the row, and refuses with exit 3 (a ``refused`` row) when the server is not the latest
stable release. ``--prerelease-cell`` is the one exemption: the cell is informational, the server must be a
pre-release, and the row says "pre-release, not a headline".

``run`` is one timed block: the gate, a fresh empty state (server, database and Valkey removed with their data,
the ML service and its model cache kept so models stay loaded and cached), admin and key, the version check,
the rung's concurrency and the settings asked for, an external library over the set, the scan, 1 s samples of
``GET /queues`` and the database counts until every queue is idle and every stage count equals N for 5 samples,
then one JSONL row in ``<report>/runs/rows.jsonl`` and the samples under ``<report>/runs/``. The stack stays
up for the quality probes. Every wait is bounded (``--timeout``); nothing is pulled (``--pull never``).

Endpoints (Immich OpenAPI of the release, ``open-api/immich-openapi-specs.json``): ``GET /server/version``,
``GET /queues`` (the job queues and their statistics), ``GET`` and ``PUT /system-config`` (concurrency per queue,
``machineLearning``), ``POST /libraries`` and ``POST /libraries/{id}/scan``, ``GET /server/statistics``.
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import immich_stack
from scripts.bench.immich_compare import cmpkit


PROJECT = 'immich-cmp'
PORT = 2383
BASE = f'http://127.0.0.1:{PORT}/api'
IMAGE_REPO = 'ghcr.io/immich-app'
MEM = {'immich-server': '24g', 'immich-machine-learning': '32g', 'database': '32g', 'redis': '4g'}
RESET_SERVICES = ('immich-server', 'database', 'redis')
RUNG_QUEUES = ('thumbnailGeneration', 'metadataExtraction', 'faceDetection', 'smartSearch', 'ocr')
STAGE_COLUMNS = ('metadataExtractedAt', 'facesRecognizedAt', 'duplicatesDetectedAt', 'ocrAt')
IDLE_SAMPLES = 5
STUCK_SAMPLES = 30
SEARCHABLE = ('assets', 'smart_search', 'file_thumbnail', 'file_preview', 'metadataExtractedAt')
GATE_RETRY_S = 30.0
UP_TIMEOUT_S = 600
PRERELEASE_LABEL = 'pre-release, not a headline'


@dataclass(frozen=True)
class Layout:
    """Where the stack's files live: all under the work folder; the sets under the data root."""

    work: Path
    report: Path
    sets: dict[str, Path]
    tag: str
    immich_repo: Path | None = None

    @property
    def stack(self) -> Path:
        return self.work / 'stack'

    @property
    def state(self) -> Path:
        return self.work / 'state'

    @property
    def model_cache(self) -> Path:
        return self.work / 'model-cache'

    @property
    def server_image(self) -> str:
        return f'{IMAGE_REPO}/immich-server:{self.tag}'

    @property
    def ml_image(self) -> str:
        return f'{IMAGE_REPO}/immich-machine-learning:{self.tag}-cuda'


def layout(args: argparse.Namespace) -> Layout:
    work = cmpkit.location(args.work_dir, '--work-dir')
    data = cmpkit.location(args.data_root, '--data-root') if args.data_root else None
    sets = cmpkit.set_dirs(data, work) if data else {}
    repo = getattr(args, 'immich_repo', None)
    return Layout(
        work=work, report=cmpkit.location(args.report_dir, '--report-dir'), sets=sets, tag=args.immich_tag,
        immich_repo=Path(repo).resolve() if repo else None,
    )  # fmt: skip


def compose(lay: Layout, *args: str, timeout: float = UP_TIMEOUT_S) -> str:
    return cmpkit.run(
        ['docker', 'compose', '-p', PROJECT, '--project-directory', str(lay.stack),
         '-f', str(lay.stack / 'compose.yml'), *args],
        timeout=timeout,
    )  # fmt: skip


def upstream_compose(lay: Layout) -> str:
    """The release's compose file out of the tag of a checkout of the Immich repository."""
    if lay.immich_repo is None:
        raise SystemExit('--immich-repo is required')
    return cmpkit.run(
        ['git', '-C', str(lay.immich_repo), 'show', f'{lay.tag}:docker/docker-compose.yml']
    )


def render(lay: Layout, gpu: str, cpuset: str) -> str:
    spec: dict[str, Any] = yaml.safe_load(upstream_compose(lay))
    spec.pop('name', None)
    services: dict[str, dict[str, Any]] = spec['services']
    for name, service in services.items():
        service.pop('container_name', None)
        service['restart'] = 'no'
        service['cpuset'] = cpuset
        service['mem_limit'] = MEM[name]
        service['labels'] = {'com.centurylinklabs.watchtower.enable': 'false'}
    server = services['immich-server']
    # The release relies on `restart: always` for the server's first start racing a database that is still
    # initialising its empty data folder (ECONNREFUSED, exit 1); a bounded retry keeps that behaviour.
    server['restart'] = 'on-failure:5'
    server['image'] = lay.server_image
    server['ports'] = [f'127.0.0.1:{PORT}:{immich_stack.INTERNAL_PORT}']
    server['volumes'] += [
        f'{path}:/mnt/bench/{name}:ro' for name, path in lay.sets.items() if path.is_dir()
    ]
    ml = services['immich-machine-learning']
    ml['image'] = lay.ml_image
    ml['volumes'] = [f'{lay.model_cache}:/cache']
    ml['environment'] = {
        **ml.get('environment', {}),
        'MACHINE_LEARNING_MODEL_TTL': '0',  # no idle unload inside a block
    }
    ml['deploy'] = {
        'resources': {
            'reservations': {
                'devices': [{'driver': 'nvidia', 'device_ids': [gpu], 'capabilities': ['gpu']}]
            }
        }
    }
    spec.pop('volumes', None)  # the model cache is a bind on disk, not a named volume
    return yaml.safe_dump(spec, sort_keys=False)


def write(lay: Layout, args: argparse.Namespace) -> dict[str, Any]:
    lay.stack.mkdir(parents=True, exist_ok=True)
    lay.model_cache.mkdir(parents=True, exist_ok=True)
    (lay.stack / 'compose.yml').write_text(render(lay, args.gpu, args.cpuset))
    env = lay.stack / '.env'
    if not env.is_file():
        text = immich_stack.render_env(lay.state, secrets.token_hex(16))
        text = text.replace(
            f'UPLOAD_LOCATION={lay.state / "library"}', f'UPLOAD_LOCATION={lay.state / "upload"}'
        )
        text = re.sub(r'^IMMICH_VERSION=.*$', f'IMMICH_VERSION={lay.tag}', text, flags=re.MULTILINE)
        text = '\n'.join(
            line
            for line in text.splitlines()
            if not line.startswith('IMMICH_MACHINE_LEARNING_ENABLED')
        )
        immich_stack.write_private(env, text + '\n')
    mounted = {name: str(path) for name, path in lay.sets.items() if path.is_dir()}
    return {'compose': str(lay.stack / 'compose.yml'), 'gpu': args.gpu, 'cpuset': args.cpuset, 'sets': mounted,
            'immich_tag': lay.tag}  # fmt: skip


def wipe_state(lay: Layout) -> None:
    """Remove the server's and database's files (owned by container users) with a throwaway container of the
    stack's own Valkey image (already pulled for the stack), then make the empty folders again."""
    lay.state.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load((lay.stack / 'compose.yml').read_text())
    cmpkit.run(
        ['docker', 'run', '--rm', '--pull', 'never', '--entrypoint', 'sh', '-v', f'{lay.state}:/state',
         spec['services']['redis']['image'], '-c', 'rm -rf /state/upload /state/postgres'],
        timeout=600,
    )  # fmt: skip
    for sub in ('upload', 'postgres'):
        (lay.state / sub).mkdir(parents=True, exist_ok=True)


def fresh_state(lay: Layout) -> None:
    compose(lay, 'rm', '--stop', '--force', '--volumes', *RESET_SERVICES)
    wipe_state(lay)
    for name in ('key', 'admin.json'):
        (lay.stack / name).unlink(missing_ok=True)
    compose(lay, 'up', '-d', '--pull', 'never', 'database', 'redis')
    wait_database()
    compose(lay, 'up', '-d', '--wait', '--wait-timeout', str(UP_TIMEOUT_S), '--pull', 'never')


def wait_database(seconds: float = 180.0) -> None:
    """Until the new database answers over TCP. An empty data folder is initialised by a temporary server
    on the Unix socket only, then restarted; a server started before that ends gets ECONNREFUSED and exits,
    which `up --wait` reports as a failure. A TCP answer means the real server is up."""
    db = cmpkit.container_of(PROJECT, 'database')
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        done = cmpkit.subprocess.run(  # nosec B603
            ['docker', 'exec', db, 'sh', '-c',
             'PGPASSWORD="$POSTGRES_PASSWORD" psql -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "select 1"'],
            capture_output=True, text=True, timeout=30, check=False,
        )  # fmt: skip
        if done.returncode == 0:
            return
        time.sleep(1.0)
    raise SystemExit(f'the Immich database did not answer over TCP within {seconds:.0f} s')


def client(lay: Layout) -> httpx.Client:
    key = (lay.stack / 'key').read_text().strip()
    return httpx.Client(base_url=BASE, headers={'x-api-key': key}, timeout=60)


def apply_config(
    http: httpx.Client, rung: str, clip_model: str | None, face_min_score: float | None
) -> dict[str, Any]:
    """The system config with the rung's queue concurrency and the matched ML settings asked for
    (``machineLearning.clip.modelName``, ``machineLearning.facialRecognition.minScore``); written back only
    when something changed. The answer is the config the run uses, kept beside the row."""
    config = cmpkit.json_object(http.get('/system-config').raise_for_status())
    changed = False
    if rung != 'default':
        for queue in RUNG_QUEUES:
            config['job'][queue]['concurrency'] = int(rung)
        changed = True
    if clip_model:
        config['machineLearning']['clip']['modelName'] = clip_model
        changed = True
    if face_min_score is not None:
        config['machineLearning']['facialRecognition']['minScore'] = face_min_score
        changed = True
    if changed:
        config = cmpkit.json_object(http.put('/system-config', json=config).raise_for_status())
    return config


def db_counts(db: str) -> dict[str, int]:
    stage_counts = ''.join(
        f'select \'{c}\', count(*) from asset_job_status where "{c}" is not null;'  # nosec B608  own column names
        for c in STAGE_COLUMNS
    )
    sql = f"""
select 'assets', count(*) from asset where "deletedAt" is null;
select 'smart_search', count(*) from smart_search;
{stage_counts}
select 'faces', count(*) from asset_face where "deletedAt" is null;
select 'faces_assigned', count(*) from asset_face where "deletedAt" is null and "personGroupId" is not null;
select 'person_groups', count(*) from person_group;
select 'persons', count(*) from person;
select 'ocr_lines', count(*) from asset_ocr;
select 'file_' || type, count(*) from asset_file group by type;
"""  # nosec B608  built from the module's own column names
    return {name: int(value) for name, value in cmpkit.psql(db, sql)}


def queue_busy(queues: list[dict[str, Any]]) -> dict[str, int]:
    return {
        q['name']: q['statistics']['active']
        + q['statistics']['waiting']
        + q['statistics']['delayed']
        for q in queues
    }


def stage_spans(db: str) -> dict[str, Any]:
    parts = [
        f"""select '{c}', extract(epoch from min("{c}")), extract(epoch from max("{c}"))
            from asset_job_status where "{c}" is not null;"""  # nosec B608  column names of the module's own constant
        for c in STAGE_COLUMNS
    ]
    parts.append(
        """select 'file_' || type, extract(epoch from min("createdAt")), extract(epoch from max("createdAt"))
           from asset_file group by type;"""
    )
    parts.append(
        """select 'smart_search_none', null, null;"""  # smart_search has no timestamp: the samples give it
    )
    out = {}
    for name, lo, hi in cmpkit.psql(db, '\n'.join(parts)):
        if lo and hi:
            out[name] = {'start': float(lo), 'end': float(hi)}
    return out


def file_bytes(server: str) -> dict[str, Any]:
    out = cmpkit.run(
        ['docker', 'exec', server, 'sh', '-c',
         'find /data/thumbs -type f -printf "%f %s\\n" 2>/dev/null'],
        timeout=300,
    )  # fmt: skip
    sizes: dict[str, list[int]] = {}
    for line in out.splitlines():
        name, size = line.rsplit(' ', 1)
        kind = name.rsplit('_', 1)[-1].split('.')[0] if '_' in name else 'other'
        sizes.setdefault(kind, []).append(int(size))
    return {
        kind: {'files': len(v), 'bytes': sum(v), 'bytes_per_file': round(sum(v) / len(v))}
        for kind, v in sizes.items()
    }


def ml_log_facts(ml: str) -> dict[str, Any]:
    done = cmpkit.subprocess.run(  # nosec B603
        ['docker', 'logs', ml], capture_output=True, text=True, timeout=60, check=False
    )
    lines = re.sub(r'\x1b\[[0-9;]*m', '', done.stdout + done.stderr).splitlines()
    keep = [
        line.strip()[-300:]
        for line in lines
        if any(
            k in line for k in ('provider', 'Provider', 'Loading', 'loading', 'TensorRT', 'CUDA')
        )
    ]
    return {'ml_log_lines': keep[-60:]}


def image_digests(lay: Layout) -> dict[str, str]:
    out = {}
    for image in (lay.server_image, lay.ml_image):
        out[image] = cmpkit.run(
            ['docker', 'image', 'inspect', '--format', '{{index .RepoDigests 0}}', image]
        ).strip()
    return out


def timings(history: list[dict[str, Any]], n: int, t0: float) -> dict[str, Any]:
    """T1 and T2 from the samples, after the fact. T1: the first sample from which every searchable count
    (assets, CLIP vectors, thumbnails, previews, metadata) holds its final value; T2: the first sample of the
    final stretch where every queue is idle and no count changes. ``missing``: N minus each final count
    short of N (assets the app never finished, e.g. a failed ML request)."""
    if not history:
        return {'t_first_searchable_s': None, 't1_searchable_s': None, 't2_full_s': None, 'missing': None,
                'photos_per_s_searchable': None, 'photos_per_s_full': None}  # fmt: skip
    final = history[-1]['counts']

    def reached(key: str) -> float:
        return float(next(s['t'] for s in history if s['counts'].get(key, 0) >= final.get(key, 0)))

    t1 = max(reached(k) for k in SEARCHABLE)
    first = next((s['t'] for s in history if s['counts'].get('smart_search', 0) > 0), None)
    start = len(history) - 1
    while (
        start > 0
        and not any(history[start - 1]['busy'].values())
        and history[start - 1]['counts'] == final
    ):
        start -= 1
    t2 = history[start]['t']
    missing = {k: n - final.get(k, 0) for k in (*SEARCHABLE, *STAGE_COLUMNS) if final.get(k, 0) < n}
    return {
        't_first_searchable_s': None if first is None else round(first - t0, 2),
        't1_searchable_s': round(t1 - t0, 2), 't2_full_s': round(t2 - t0, 2), 'missing': missing,
        'photos_per_s_searchable': round(final.get('smart_search', 0) / (t1 - t0), 2),
        'photos_per_s_full': round(final.get('assets', 0) / (t2 - t0), 2),
    }  # fmt: skip


def version_refusal(facts: dict[str, Any], prerelease_cell: bool) -> str | None:
    """Why a block is refused for its Immich version, or ``None``. A headline cell needs the running server
    to be the latest stable release. The informational pre-release cell is the exemption: its server must
    be a pre-release (a stable server under that label would be mislabelled)."""
    running = facts['immich_running_raw']
    if prerelease_cell:
        if running.get('prerelease') is None:
            return f'a pre-release cell needs a pre-release server, the server is {facts["immich_running"]}'
        return None
    if not facts['immich_is_latest_stable']:
        return (
            f'the running Immich is {facts["immich_running"]}, the latest stable release is '
            f'{facts["immich_latest_stable"]}'
        )
    return None


def version_check(args: argparse.Namespace) -> int:
    """The runbook step before every Immich group: the latest stable tag and the recent releases from
    GitHub, and the tag this tool is set to (exit 3 when it is not the latest stable)."""
    latest = cmpkit.immich_latest_stable()
    facts = {'immich_latest_stable': latest, 'immich_tag': args.immich_tag,
             'recent_releases': cmpkit.immich_recent_releases().splitlines()}  # fmt: skip
    print(json.dumps(facts, indent=1))
    if args.prerelease_cell:
        return 0
    return 0 if latest == args.immich_tag else cmpkit.REFUSED_EXIT


def run_block(lay: Layout, args: argparse.Namespace) -> int:
    rows = cmpkit.Jsonl(lay.report / 'runs' / 'rows.jsonl')
    run_dir = lay.report / 'runs' / f'immich_{args.run_tag}'
    run_dir.mkdir(parents=True, exist_ok=True)
    folder = lay.sets[args.set]
    n = cmpkit.count_photos(folder)
    label = f'{args.label} ({PRERELEASE_LABEL})' if args.prerelease_cell else args.label
    base_row = {
        'app': 'immich', 'version': lay.tag, 'set': args.set, 'folder': str(folder), 'n': n,
        'label': label, 'rung': args.rung, 'run_tag': args.run_tag, 'gpu': args.gpu,
        'clip_model_asked': args.clip_model, 'face_min_score_asked': args.face_min_score,
        'prerelease_cell': args.prerelease_cell,
    }  # fmt: skip
    before = cmpkit.gate_with_wait(args, PROJECT)
    if before['gate']['refused']:
        rows.write({**base_row, 'status': 'refused', 'gate_before': before})
        print(json.dumps({'refused': before['gate']['refused']}))
        return cmpkit.REFUSED_EXIT
    deadline = time.monotonic() + args.timeout
    fresh_state(lay)
    with httpx.Client(base_url=BASE, timeout=60) as anon:
        immich_stack.wait_ready(anon)
        immich_stack.bootstrap(anon, lay.stack)
    try:
        facts = cmpkit.version_facts(BASE)
    except (RuntimeError, OSError, ValueError) as exc:
        rows.write(
            {
                **base_row,
                'status': 'refused',
                'refused': [f'the Immich version could not be read: {exc}'],
            }
        )
        print(json.dumps({'refused': 'the Immich version could not be read'}))
        return cmpkit.REFUSED_EXIT
    base_row.update(facts)
    why = version_refusal(facts, args.prerelease_cell)
    if why:
        rows.write({**base_row, 'status': 'refused', 'refused': [why], 'gate_before': before})
        print(json.dumps({'refused': why}))
        compose(lay, 'stop', *RESET_SERVICES, timeout=300)
        return cmpkit.REFUSED_EXIT
    db = cmpkit.container_of(PROJECT, 'database')
    server = cmpkit.container_of(PROJECT, 'immich-server')
    ml = cmpkit.container_of(PROJECT, 'immich-machine-learning')
    samples = cmpkit.Jsonl(run_dir / 'samples.jsonl')
    with client(lay) as http:
        config = apply_config(http, args.rung, args.clip_model, args.face_min_score)
        (run_dir / 'system_config.json').write_text(json.dumps(config, indent=1))
        user_id = http.get('/users/me').raise_for_status().json()['id']
        library = http.post(
            '/libraries',
            json={'ownerId': user_id, 'name': args.set, 'importPaths': [f'/mnt/bench/{args.set}'],
                  'exclusionPatterns': []},
        ).raise_for_status().json()  # fmt: skip
        sampler = cmpkit.Sampler(run_dir / 'resources.jsonl', PROJECT, args.gpu).start()
        t0 = time.time()
        http.post(f'/libraries/{library["id"]}/scan').raise_for_status()
        history: list[dict[str, Any]] = []
        idle_streak = stuck = 0
        status = 'timeout'
        while time.monotonic() < deadline:
            tick = time.monotonic()
            queues = http.get('/queues').raise_for_status().json()
            busy = queue_busy(queues)
            failed = {
                q['name']: q['statistics']['failed'] for q in queues if q['statistics']['failed']
            }
            counts = db_counts(db)
            sample = {'t': time.time(), 'busy': busy, 'failed': failed, 'counts': counts}
            samples.write(sample)
            idle = not any(busy.values())
            all_stages = all(counts.get(k, 0) == n for k in (*SEARCHABLE, *STAGE_COLUMNS))
            idle_streak = idle_streak + 1 if idle and all_stages else 0
            stuck = stuck + 1 if idle and history and counts == history[-1]['counts'] else 0
            history.append(sample)
            if idle_streak >= IDLE_SAMPLES:
                status = 'complete'
                break
            if stuck >= STUCK_SAMPLES:
                status = 'complete_missing'  # every queue idle, some stage short of N for good
                break
            time.sleep(max(0.0, args.period - (time.monotonic() - tick)))
        sampler.stop()
        t_end = time.time()
        stats = http.get('/server/statistics').raise_for_status().json()
    after = cmpkit.gate_record(args.gpu, PROJECT, args.cpus, tuple(args.allow_gpu_pid))
    spans = stage_spans(db)
    times = timings(history, n, t0)
    final = history[-1] if history else {'counts': None, 'failed': None}
    clip = config['machineLearning']['clip'].get('modelName')
    clip_note = f'CLIP pair not matched: Immich runs {clip}, whose model list has no MobileCLIP'
    row = {
        **base_row, 'status': status, 'started_at': t0, **times,
        'stages_s': {k: {'start_s': round(v['start'] - t0, 2), 'end_s': round(v['end'] - t0, 2),
                         'span_s': round(v['end'] - v['start'], 2)} for k, v in spans.items()},
        'final_counts': final['counts'], 'server_statistics': stats, 'queue_failed_final': final['failed'],
        't3_thumbs': file_bytes(server), 'resources': sampler.summary(t0, t_end),
        'concurrency': {q: config['job'][q]['concurrency'] for q in RUNG_QUEUES},
        'ml_models': {k: config['machineLearning'][k].get('modelName') for k in ('clip', 'facialRecognition', 'ocr')},
        'ml_settings': {
            'face_min_score': config['machineLearning']['facialRecognition'].get('minScore'),
            'face_max_distance': config['machineLearning']['facialRecognition'].get('maxDistance'),
            'face_min_faces': config['machineLearning']['facialRecognition'].get('minFaces'),
        },
        'image_settings': {k: config['image'][k] for k in ('thumbnail', 'preview')},
        'unmatched': [*cmpkit.UNMATCHED, clip_note],
        'images': image_digests(lay), 'gate_before': before, 'gate_after': after, **ml_log_facts(ml),
    }  # fmt: skip
    rows.write(row)
    summary = {
        k: row[k]
        for k in ('status', 'n', 't1_searchable_s', 't2_full_s', 'photos_per_s_full', 'missing')
    }
    print(json.dumps(summary))
    if not args.keep_up:
        # The app's state stops; the ML service stays up with its models loaded (TTL 0), so the next block
        # starts warm: a restarted ML service reloads and rebuilds on the first requests and drops some.
        compose(lay, 'stop', *RESET_SERVICES, timeout=300)
    return 0 if status == 'complete' else 4


def idle(lay: Layout, args: argparse.Namespace) -> int:
    row = cmpkit.idle_sample(
        lay.report / 'runs' / f'immich_{args.run_tag}' / 'resources.jsonl', PROJECT, args.gpu, args.seconds,
        args.cpus, tuple(args.allow_gpu_pid),
    )  # fmt: skip
    row.update(app='immich', run_tag=args.run_tag, gpu_state=cmpkit.gpu_state(args.gpu))
    cmpkit.Jsonl(lay.report / 'runs' / 'rows.jsonl').write(row)
    print(json.dumps(row))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--immich-tag', default=immich_stack.RELEASE,
                        help='the Immich release to run (default: the pin of immich_stack.py)')  # fmt: skip
    parser.add_argument('--prerelease-cell', action='store_true',
                        help='the informational pre-release cell: exempt from the latest-stable rule, labeled')  # fmt: skip
    sub = parser.add_subparsers(dest='step', required=True)
    sub.add_parser(
        'version-check',
        help='latest stable Immich release against --immich-tag (exit 3 on a mismatch)',
    )
    w = sub.add_parser('write', help='render compose.yml (and .env once) for one GPU')
    w.add_argument('--gpu', required=True, help='GPU UUID (nvidia-smi -L)')
    w.add_argument('--cpuset', required=True)
    w.add_argument(
        '--immich-repo', type=Path, required=True, help='a checkout of the Immich repository'
    )
    sub.add_parser('up', help='start the whole stack (ML loads models on first use)')
    sub.add_parser('down', help='remove containers and the app state (model cache kept)')
    r = sub.add_parser('run', help='one timed block')
    r.add_argument('--set', required=True, choices=sorted(cmpkit.SET_NAMES))
    r.add_argument('--label', required=True, help='free text: default, matched-8, warmup, ...')
    r.add_argument('--run-tag', required=True)
    r.add_argument(
        '--rung', default='default', help="'default' or a concurrency for the GPU queues"
    )
    r.add_argument('--clip-model', help='machineLearning.clip.modelName for a model-matched cell')
    r.add_argument(
        '--face-min-score', type=float, help='machineLearning.facialRecognition.minScore'
    )
    cmpkit.add_gate_arguments(r)
    r.add_argument('--timeout', type=float, default=3600.0, help='the block deadline in seconds')
    r.add_argument('--period', type=float, default=1.0)
    r.add_argument(
        '--keep-up', action='store_true', help='leave the stack running (quality probes)'
    )
    i = sub.add_parser('idle', help='T11: sample the idle stack')
    i.add_argument('--seconds', type=float, default=300)
    i.add_argument('--run-tag', required=True)
    i.add_argument('--gpu', required=True)
    i.add_argument('--cpus', required=True)
    i.add_argument('--allow-gpu-pid', action='append', default=[], metavar='PID')
    for step in (w, r, i, sub.choices['up'], sub.choices['down']):
        cmpkit.add_location_arguments(step, work=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.step == 'version-check':
        return version_check(args)
    lay = layout(args)
    if args.step == 'write':
        print(json.dumps(write(lay, args)))
        return 0
    if args.step == 'up':
        lay.state.joinpath('upload').mkdir(parents=True, exist_ok=True)
        lay.state.joinpath('postgres').mkdir(parents=True, exist_ok=True)
        compose(lay, 'up', '-d', '--wait', '--wait-timeout', str(UP_TIMEOUT_S), '--pull', 'never')
        return 0
    if args.step == 'down':
        compose(lay, 'down', '--volumes', timeout=300)
        wipe_state(lay)
        for name in ('key', 'admin.json'):
            (lay.stack / name).unlink(missing_ok=True)
        return 0
    if args.step == 'run':
        if not lay.sets:
            raise SystemExit('--data-root is required for run')
        return run_block(lay, args)
    return idle(lay, args)


if __name__ == '__main__':
    sys.exit(main())
