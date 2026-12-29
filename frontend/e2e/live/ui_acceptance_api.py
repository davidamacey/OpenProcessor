"""The plain HTTP calls and run settings of the UI acceptance run (`test_ui_label_train.py`).

Everything the screens are not asked to do goes through here: making the throwaway project,
ingesting the sample, waiting for clusters, and, after the clicks, the holdout, export, training,
promotion, one inference and the clean-up. The routes and bodies are those of
`scripts/release/acceptance_phases.sh` read against `contracts/openapi/curation.json`.

The calls use Playwright's `APIRequestContext` (https://playwright.dev/python/docs/api-testing),
as `test_writes.py` does. A backend job has no screen to wait on, so `poll` is a bounded loop
with a step, the same shape as the one in `test_writes.py`.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from fixtures.busy_reads import known_total, read_response, urlopen_waiting


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


API_PREFIX = '/curation'
DEFAULT_MANIFEST_NAME = 'manifests/setp200.txt'
UPLOAD_CHUNK = 10
UPLOAD_TIMEOUT_S = 300.0
MAX_CLUSTERS = 20
CROPS_PAGE = 500
PHASE_TIMEOUT_S = 900.0
# A promote builds the model's TensorRT engines; EXPORT_TIMEOUT of scripts/release/acceptance_run.sh.
PROMOTE_TIMEOUT_S = 2400.0
MAX_SHOT_HEIGHT_PX = 8000
# The periodic cluster refresh: `OP_CLUSTER_REFRESH_INTERVAL_S` of the backend (default 120 s, the
# tick in `src/config/cluster_profile.py`). A project never clustered starts a run on the first
# tick that sees the pool still and no photo stored within one tick (the settle window), so a run
# can start two ticks after ingest ends; it then takes up to `CLUSTER_RUN_S`.
CLUSTER_TICK_ENV = 'OP_CLUSTER_REFRESH_INTERVAL_S'
DEFAULT_CLUSTER_TICK_S = 120.0
CLUSTER_RUN_S = 240.0
_RUN_NAME = re.compile(r'^[a-z0-9][a-z0-9_-]{2,40}$')
_TRAIN_DONE = ('finished', 'failed', 'cancelled', 'skipped')


class ConfigError(ValueError):
    """The environment does not describe a runnable stage."""


@dataclass(frozen=True)
class RunConfig:
    stage: str
    run: str
    run_dir: Path
    data_root: Path | None
    manifest: Path | None
    base_url: str
    train_gpu: str | None
    train_epochs: int
    train_timeout_s: float
    keep_on_fail: bool
    level: str | None
    subject: str | None


def _required_dir(environ: Any, key: str) -> Path:
    value = environ.get(key, '')
    if not value:
        raise ConfigError(f'{key} must name the private folder that holds the run folders')
    return Path(value)


def run_config(environ: Any) -> RunConfig | None:
    """The settings of the stage `OP_UI_ACCEPTANCE_STAGE` names, None when it names none.

    None (unset, empty or any other value) makes the test skip. A stage needs
    `OP_UI_ACCEPTANCE_RUN`, the name of the run folder both stages share, and
    `OP_UI_ACCEPTANCE_DIR`, the private folder that holds run folders (no path is built in). The
    prepare stage also needs `OP_UI_ACCEPTANCE_DATA_ROOT`, the folder of the sample photos; its
    manifest is `OP_UI_ACCEPTANCE_MANIFEST` or `manifests/setp200.txt` under it.

    `OP_UI_ACCEPTANCE_TRAIN_GPU` is optional: unset, the apply stage trains on the GPU the
    trainer serves (`choose_train_gpu`). `OP_UI_ACCEPTANCE_KEEP_ON_FAIL=1` keeps the project when
    a stage fails. `OP_UI_ACCEPTANCE_LEVEL` and `OP_UI_ACCEPTANCE_SUBJECT` word the judge prompt
    (unset: the sheet module's neutral defaults).
    """
    stage = environ.get('OP_UI_ACCEPTANCE_STAGE', '')
    if stage not in ('prepare', 'apply'):
        return None
    run = environ.get('OP_UI_ACCEPTANCE_RUN', '')
    if not _RUN_NAME.fullmatch(run):
        raise ConfigError(
            'OP_UI_ACCEPTANCE_RUN must name the run folder: 3 to 41 characters of a-z, 0-9, _ or -'
        )
    gpu = environ.get('OP_UI_ACCEPTANCE_TRAIN_GPU') or None
    if gpu is not None and '1' in gpu.split(','):
        raise ConfigError('GPU 1 belongs to other projects; train on 0 and/or 2')
    root = _required_dir(environ, 'OP_UI_ACCEPTANCE_DIR')
    data_root = environ.get('OP_UI_ACCEPTANCE_DATA_ROOT')
    if stage == 'prepare' and not data_root:
        raise ConfigError('OP_UI_ACCEPTANCE_DATA_ROOT must name the folder of the sample photos')
    manifest = environ.get('OP_UI_ACCEPTANCE_MANIFEST') or (
        f'{data_root}/{DEFAULT_MANIFEST_NAME}' if data_root else None
    )
    return RunConfig(
        stage=stage,
        run=run,
        run_dir=root / run,
        data_root=Path(data_root) if data_root else None,
        manifest=Path(manifest) if manifest else None,
        base_url=environ.get('OP_BASE_URL', 'http://127.0.0.1:4603').rstrip('/'),
        train_gpu=gpu,
        train_epochs=int(environ.get('OP_UI_ACCEPTANCE_TRAIN_EPOCHS', '2')),
        train_timeout_s=float(environ.get('OP_UI_ACCEPTANCE_TRAIN_TIMEOUT_S', '3600')),
        keep_on_fail=environ.get('OP_UI_ACCEPTANCE_KEEP_ON_FAIL', '') == '1',
        level=environ.get('OP_UI_ACCEPTANCE_LEVEL') or None,
        subject=environ.get('OP_UI_ACCEPTANCE_SUBJECT') or None,
    )


_MAIN_OVERFLOW_JS = (
    "() => { const m = document.querySelector('main'); "
    'return m ? Math.max(0, m.scrollHeight - m.clientHeight) : 0; }'
)


def shoot_whole_page(page: Any, path: str) -> None:
    """Screenshot the whole page. A project page scrolls inside the shell's `main`, so Playwright's
    `full_page` alone stops at the first screen and leaves the rest blank; the viewport is made as
    tall as the content (up to `MAX_SHOT_HEIGHT_PX`) for the shot and put back."""
    size = dict(page.viewport_size)
    extra = int(page.evaluate(_MAIN_OVERFLOW_JS))
    height = min(size['height'] + extra, MAX_SHOT_HEIGHT_PX)
    if height == size['height']:
        page.screenshot(path=path, full_page=True)
        return
    page.set_viewport_size({'width': size['width'], 'height': height})
    try:
        page.screenshot(path=path, full_page=True)
    finally:
        page.set_viewport_size(size)


def poll(
    what: str,
    probe: Callable[[], Any],
    *,
    timeout_s: float = PHASE_TIMEOUT_S,
    step_s: float = 2.0,
    or_none: bool = False,
) -> Any:
    """The first truthy `probe()` result.

    Once the bound passes: None when `or_none`, else an AssertionError naming `what`.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        found = probe()
        if found:
            return found
        if time.monotonic() >= deadline:
            if or_none:
                return None
            raise AssertionError(f'timed out after {timeout_s:.0f}s waiting for {what}')
        time.sleep(step_s)


def _json(resp: Any, what: str, *ok: int) -> Any:
    if resp.status not in ok:
        raise AssertionError(f'{what}: HTTP {resp.status}: {resp.text()[:600]}')
    return resp.json()


def _read(api: Any, url: str, what: str) -> Any:
    """The JSON of a GET that must answer 200, asked again while the server is busy and while a list's
    total is unknown."""
    return known_total(lambda: _json(read_response(api.get, url), what, 200))


def multipart_body(files: Sequence[tuple[str, bytes]], fields: dict[str, str]) -> tuple[bytes, str]:
    """A multipart/form-data body that repeats `images` (Playwright's `multipart=` cannot)."""
    boundary = f'----opacc{uuid.uuid4().hex}'
    parts: list[bytes] = []
    for name, data in files:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="images"; '
            f'filename="{name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
            + data
            + b'\r\n'
        )
    for key, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        )
    parts.append(f'--{boundary}--\r\n'.encode())
    return b''.join(parts), f'multipart/form-data; boundary={boundary}'


# -- state shared by the two stages ------------------------------------------------------


def save_state(run_dir: Path, state: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'state.json').write_text(json.dumps(state, indent=1) + '\n')


def load_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / 'state.json'
    if not path.is_file():
        raise AssertionError(f'{path} is missing: run the prepare stage of this run first')
    return json.loads(path.read_text())


def sample_files(cfg: RunConfig) -> list[Path]:
    """The photos the manifest lists (paths relative to the data root); each one must exist."""
    if cfg.manifest is None or cfg.data_root is None:
        raise AssertionError('the sample needs OP_UI_ACCEPTANCE_DATA_ROOT')
    names = [ln.strip() for ln in cfg.manifest.read_text().splitlines() if ln.strip()]
    files = [cfg.data_root / n for n in names]
    missing = [str(f) for f in files if not f.is_file()]
    if not names or missing:
        raise AssertionError(
            f'sample {cfg.manifest}: {len(missing)} of {len(names)} photos missing'
        )
    return files


# -- step 1: project, ingest, clusters ---------------------------------------------------


def create_project(api: Any, slug: str) -> str:
    """Create the project, wait until it is active, return its served prefix."""
    created = _json(
        api.post(
            f'{API_PREFIX}/projects',
            data={
                'slug': slug,
                'display_name': f'UI acceptance {slug}',
                'description': 'throwaway',
            },
        ),
        'create project',
        200,
        202,
    )
    prefix: str = created['project']['prefix']

    def active() -> bool:
        doc = api.get(f'{API_PREFIX}/projects/{slug}').json()
        if doc.get('status') == 'failed':
            raise AssertionError(f'project {slug} failed to build: {doc.get("error")}')
        return doc.get('status') == 'active'

    poll(f'project {slug} to be active', active)
    return prefix


def upload_photos(
    base_url: str, headers: dict[str, str], prefix: str, files: Sequence[Path]
) -> dict[str, int]:
    """Upload ten photos a call to the ingest front; the summed batch summaries.

    Sent with `urllib`, not the `APIRequestContext`: Playwright 1.64's request body path grows
    quadratically with size (8 MB 4.6 s, 32 MB 90 s, measured 27 Nov 2026), so a ten-photo
    chunk of about 70 MB took seven minutes against 2.5 s on the server.
    """
    total = {'successful': 0, 'duplicates': 0, 'failed': 0, 'crops_indexed': 0}
    for i in range(0, len(files), UPLOAD_CHUNK):
        chunk = [(f.name, f.read_bytes()) for f in files[i : i + UPLOAD_CHUNK]]
        body, content_type = multipart_body(chunk, {'source': 'ui-acceptance'})
        request = urllib.request.Request(
            f'{base_url}{prefix}/ingest/upload',
            data=body,
            headers={**headers, 'Content-Type': content_type},
            method='POST',
        )
        with urlopen_waiting(request, timeout=UPLOAD_TIMEOUT_S) as resp:
            if resp.status != 200:
                raise AssertionError(f'ingest upload: HTTP {resp.status}')
            summary = json.loads(resp.read())['summary']
        for key in total:
            total[key] += int(summary[key])
    return total


def wait_ingested(api: Any, prefix: str, expected: int) -> int:
    """Wait until the ingest status counts `expected` photos and every crop is embedded."""

    def drained() -> bool:
        status = _read(api, f'{prefix}/ingest/status', 'ingest status')
        return int(status['total']) >= expected

    poll(f'ingest status to reach {expected} photos', drained)

    def embedded() -> int:
        page = _read(api, f'{prefix}/crops?limit=1', 'crops')
        return int(page['total']) if int(page.get('n_unembedded') or 0) == 0 else 0

    return int(poll('every crop to be embedded', embedded))


def seed_and_auto_label(api: Any, prefix: str) -> None:
    """Seed the class registry from the detector, then one auto-label run without the VLM."""
    _json(
        api.post(f'{prefix}/classes/seed_from_detector', data={'dry_run': False}),
        'seed classes from the detector',
        200,
    )
    _json(api.post(f'{prefix}/pipeline/auto_label?run_vlm=false'), 'auto label', 200)

    def settled() -> bool:
        state = _read(api, f'{prefix}/pipeline/auto_label/status', 'auto label status')
        if state['status'] in ('error', 'failed'):
            raise AssertionError(f'auto label ended {state["status"]}: {state.get("error")}')
        return state['status'] not in ('running', 'queued', 'started', 'pending')

    poll('auto label to finish', settled)


def _clusters(api: Any, prefix: str) -> dict[str, Any]:
    return _read(api, f'{prefix}/clusters?max_clusters=1000&per_cluster=0', 'clusters')


def wait_job(api: Any, prefix: str, job_id: str) -> dict[str, Any]:
    """Follow a job (`GET /jobs/{id}`) to a clean end and return it; a failed, cancelled or
    interrupted one fails."""

    def ended() -> dict[str, Any] | None:
        doc: dict[str, Any] = _read(api, f'{prefix}/jobs/{job_id}', f'job {job_id}')
        if doc['status'] in ('failed', 'cancelled', 'interrupted'):
            raise AssertionError(f'job {job_id} ended {doc["status"]}: {doc["error_message"]}')
        return doc if doc['status'] in ('completed', 'completed_with_errors') else None

    return dict(poll(f'job {job_id} to end', ended))


def _with_items(listed: dict[str, Any]) -> dict[str, Any] | None:
    return listed if listed['items'] else None


def cluster_refresh_wait_s(environ: Any = None) -> float:
    """How long the periodic refresh may take to serve a first partition after ingest: the settle
    window (one tick) plus one tick to see the pool still, plus the run (`CLUSTER_RUN_S`). The
    tick is the backend's, read from the same environment variable, else its default."""
    source = os.environ if environ is None else environ
    tick = float(source.get(CLUSTER_TICK_ENV, DEFAULT_CLUSTER_TICK_S))
    return 2 * tick + CLUSTER_RUN_S


def ensure_clusters(
    api: Any,
    prefix: str,
    *,
    refresh_wait_s: float | None = None,
    say: Callable[[str], None] = print,
) -> tuple[dict[str, Any], str]:
    """The served cluster list once it has clusters, and who served it: `product` or `harness`.

    The product serves a project's first partition by itself (a key with nothing serving takes
    the first completed one whatever the profile's activation mode), so the run waits for that
    first, `refresh_wait_s` (default :func:`cluster_refresh_wait_s`). Only when nothing serves
    after the wait does the harness queue its own run (`POST /clusters/runs`), follow it and,
    when a person's activation is still due, activate its partition (`PUT /clusters/activation`);
    it says so and returns `harness`, so a report never credits the product for it.
    """
    with_clusters = poll(
        'the periodic refresh to serve clusters',
        lambda: _with_items(_clusters(api, prefix)),
        timeout_s=cluster_refresh_wait_s() if refresh_wait_s is None else refresh_wait_s,
        or_none=True,
    )
    if with_clusters is not None:
        return with_clusters, 'product'
    say(
        'ensure_clusters: no served partition after the wait; the harness queues its own cluster '
        'run (served_by: harness)'
    )
    queued = _json(api.post(f'{prefix}/clusters/runs', data={'target': 'item'}), 'cluster run', 202)
    result = wait_job(api, prefix, queued['job_id'])['result']
    if not result['serving']:
        accepted = _json(
            api.put(
                f'{prefix}/clusters/activation',
                data={'target': 'item', 'level': 'class', 'partition_id': result['partition_id']},
            ),
            'cluster activation',
            202,
        )
        wait_job(api, prefix, accepted['job_id'])
    served = poll(
        'the served partition to have clusters', lambda: _with_items(_clusters(api, prefix))
    )
    return served, 'harness'


def largest_clusters(listed: dict[str, Any], limit: int = MAX_CLUSTERS) -> list[dict[str, Any]]:
    return sorted(listed['items'], key=lambda c: (-int(c['size']), c['cluster_uid']))[:limit]


def cluster_crops(api: Any, prefix: str, uid: str) -> list[dict[str, Any]]:
    """Every crop of a cluster: labelling the cluster labels them all, so the judge sees them all."""
    crops: list[dict[str, Any]] = []
    after = ''
    while True:
        url = f'{prefix}/crops?cluster_uid={uid}&limit={CROPS_PAGE}{after}'
        page = _read(api, url, 'cluster crops')
        crops.extend(page['crops'])
        if not page['next_cursor']:
            return crops
        after = f'&cursor={quote(page["next_cursor"], safe="")}'


def crop_image(api: Any, prefix: str, crop_id: str, min_side: int, max_side: int) -> bytes:
    """The crop itself (`pad=0`: never the photo around it), cut from the source by the server: its own
    size when its long side is between the two, else enlarged or reduced to the nearer one."""
    resp = read_response(
        api.get, f'{prefix}/crops/{crop_id}/preview?pad=0&min_side={min_side}&max_side={max_side}'
    )
    if resp.status != 200:
        raise AssertionError(f'crop picture {crop_id}: HTTP {resp.status}')
    return bytes(resp.body())


def registry(api: Any, prefix: str) -> dict[str, dict[str, Any]]:
    """The active classes by name (class identity is the name)."""
    listed = _read(api, f'{prefix}/classes', 'classes')
    return {c['class_name']: c for c in listed['classes'] if not c.get('deprecated')}


def class_photo_spread(api: Any, prefix: str) -> tuple[dict[str, dict[str, Any]], int]:
    """The served per-class coverage by class name and the fewest photos a class needs
    (`GET /quality/readiness`: `coverage[].photos`, `min_photos_per_class`)."""
    doc = _read(api, f'{prefix}/quality/readiness', 'quality readiness')
    return {c['class_name']: c for c in doc['coverage']}, int(doc['min_photos_per_class'])


def trainable_classes(
    classes: dict[str, dict[str, Any]],
    names: set[str],
    coverage: dict[str, dict[str, Any]],
    min_photos: int,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    """Of the named classes, those the trainer will take: adequacy is not `block` and the checked
    objects sit on at least `min_photos` photos, the most spread class first (an export cuts its
    splits by photo, so 22 crops of one photo can never be both trained and validated on).

    Returns the trained classes, the validated count of each named class the registry holds, and
    the too-concentrated classes with their photo counts. Classes are matched by name.
    """
    counts = {n: int(classes[n]['validated_count']) for n in names if n in classes}
    photos = {n: int(coverage[n]['photos']) if n in coverage else 0 for n in counts}
    concentrated = {
        n: photos[n] for n in counts if classes[n]['adequacy'] != 'block' and photos[n] < min_photos
    }
    kept = [n for n in counts if classes[n]['adequacy'] != 'block' and n not in concentrated]
    kept.sort(key=lambda n: (-photos[n], -counts[n], n))
    return [classes[n] for n in kept], counts, concentrated


def validated_in_cluster(api: Any, prefix: str, uid: str) -> int:
    page = _read(api, f'{prefix}/crops?cluster_uid={uid}&label_validated=true&limit=1', 'crops')
    return int(page['total'])


def _queue_near_duplicates(api: Any, prefix: str, level: str) -> str:
    """Queue a run of one level; a 409 `job_busy` waits for the job it names, then queues again."""
    for _ in range(10):
        resp = api.post(f'{prefix}/near_duplicates/runs', data={'level': level})
        busy = resp.status == 409 and resp.json().get('detail', {}).get('error') == 'job_busy'
        if not busy:
            return str(_json(resp, f'near-duplicate {level} run', 202)['job_id'])
        wait_job(api, prefix, resp.json()['detail']['active_job_id'])
    raise AssertionError(f'near-duplicate {level} run: still busy after ten waits')


def refresh_near_duplicates(api: Any, prefix: str) -> None:
    """Run both levels and wait until no level is stale: the holdout freeze and the export refuse
    (409 `near_dup_stale`) before that, and confirmed labels make the groups stale."""

    def levels() -> list[dict[str, Any]]:
        return list(_read(api, f'{prefix}/near_duplicates/status', 'near-dup status')['levels'])

    def current(level: dict[str, Any]) -> bool:
        return not level['stale_reasons'] and level['current_run'] is not None

    wait_job(api, prefix, _queue_near_duplicates(api, prefix, 'image'))
    poll(
        'the image-level groups to be current',
        lambda: any(lv['level'] == 'image' and current(lv) for lv in levels()),
    )
    _queue_near_duplicates(api, prefix, 'item')
    poll(
        'no near-duplicate level to be stale',
        lambda: (lv := levels()) and all(current(x) for x in lv),
    )


# -- step 2: holdout, export, train, promote, infer, clean-up --------------------------


def freeze_holdout(api: Any, prefix: str) -> dict[str, Any]:
    """Freeze the holdout, then wait until the near-duplicate levels are current again: the freeze
    makes them stale (`near_dup_stale`), and the export refuses until they are not."""
    frozen: dict[str, Any] = _json(
        api.post(f'{prefix}/test_holdout/freeze?force=true', data={'percent': 10}),
        'freeze holdout',
        200,
    )
    refresh_near_duplicates(api, prefix)
    return frozen


def export_yolo(api: Any, prefix: str) -> None:
    _json(api.post(f'{prefix}/export/yolo', data={'version_tag': 'ui-acceptance'}), 'export', 200)


def choose_train_gpu(requested: str | None, served: dict[str, Any]) -> str:
    """The GPU value the run trains on.

    An asked-for value wins. Otherwise the default option of the served `GET /train/gpus`
    answer, else its first option; GPU 1 belongs to other projects and is never chosen.
    """
    if requested:
        return requested
    options = [o for o in served.get('options', []) if 1 not in o.get('gpu_ids', [])]
    if not options:
        raise ConfigError(
            'the trainer serves no GPU this run may use (GET /train/gpus has no option '
            'without GPU 1); set OP_UI_ACCEPTANCE_TRAIN_GPU or attach a GPU to the trainer'
        )
    chosen = next((o for o in options if o.get('default')), options[0])
    return str(chosen['value'])


def served_train_gpu(api: Any, prefix: str, cfg: RunConfig) -> str:
    if cfg.train_gpu:
        return cfg.train_gpu
    return choose_train_gpu(None, _read(api, f'{prefix}/train/gpus', 'train gpus'))


def train_spec(cfg: RunConfig, class_ids: list[int], gpu: str) -> dict[str, Any]:
    spec: dict[str, Any] = {
        'profile': 'probe',
        'model_size': 'n',
        'cuda_visible_devices': gpu,
        'hyperparameters': {'epochs': cfg.train_epochs},
        'submitted_by': 'ui-acceptance',
        'include_classes': class_ids,
    }
    if len(class_ids) == 1:
        spec['single_cls'] = True
    return spec


def drop_uncovered_classes(
    spec: dict[str, Any], report: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """The spec without the classes the split-coverage check blocks, those classes, its message.

    Class identity here is the registry id the check names; nothing is matched by position.
    """
    check = next(
        (
            c
            for c in report['checks']
            if c['name'] == 'export_class_split_coverage' and c['severity'] == 'block'
        ),
        None,
    )
    if check is None:
        return spec, [], ''
    gaps = [
        {'class_id': g['class_id'], 'class_name': g['class_name']}
        for g in (check.get('detail') or {}).get('classes', [])
    ]
    dropped_ids = {g['class_id'] for g in gaps}
    kept = [i for i in spec['include_classes'] if i not in dropped_ids]
    if not kept:
        raise AssertionError(
            f'no class is left to train after the split-coverage block: {check["message"]}'
        )
    return {**spec, 'include_classes': kept, 'single_cls': len(kept) == 1}, gaps, check['message']


def check_model_class_names(served: Sequence[str], expected: Sequence[str]) -> int:
    """Assert the served model's classes are the trained classes, by name; the count."""
    missing, extra = sorted(set(expected) - set(served)), sorted(set(served) - set(expected))
    if missing or extra:
        raise AssertionError(
            f'the promoted model serves classes {sorted(served)}; the run trained on '
            f'{sorted(expected)} (not served: {missing}; not trained: {extra})'
        )
    return len(served)


def served_class_names(api: Any, prefix: str, model: str) -> list[str]:
    """The class names the served model reports (`GET /models/{model}/class_mapping`)."""
    doc = _read(api, f'{prefix}/models/{model}/class_mapping', 'model class mapping')
    return [str(e['model_name']) for e in doc['entries']]


def preflight_spec(
    api: Any, prefix: str, spec: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Preflight the spec; a split-coverage block removes the classes it names, once."""
    report = _json(api.post(f'{prefix}/train/preflight', data=spec), 'train preflight', 200)
    return drop_uncovered_classes(spec, report) if report['blocked'] else (spec, [], '')


def train(api: Any, prefix: str, spec: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """Preflight, start and follow a training run to `finished`; the final status document."""
    report = _json(api.post(f'{prefix}/train/preflight', data=spec), 'train preflight', 200)
    if report['blocked']:
        blocks = [c for c in report['checks'] if c.get('severity') == 'block']
        raise AssertionError(f'preflight blocked the run: {json.dumps(blocks)[:600]}')
    job = _json(api.post(f'{prefix}/train/start', data=spec), 'train start', 201)['job_id']

    def done() -> dict[str, Any] | None:
        doc = _read(api, f'{prefix}/train/status/{job}', 'train status')
        return doc if doc['state'] in _TRAIN_DONE else None

    final = poll(f'training {job} to end', done, timeout_s=timeout_s, step_s=10.0)
    if final['state'] != 'finished':
        raise AssertionError(f'training {job} ended {final["state"]}: {final.get("error")}')
    return dict(final)


def promote(api: Any, prefix: str, job: str, name: str) -> str:
    """Promote without force; on a gate refusal (a 422 or a failed promote job) once more with force, as the walk does.

    Returns the served name.
    """
    for force in (False, True):
        resp = api.post(
            f'{prefix}/train/promote/{job}?force={str(force).lower()}',
            data={'served_name': name, 'force': force, 'overwrite': True},
        )
        if not force and resp.status == 422:
            # the promote gate refuses a weak model synchronously (422 "promote gate failed")
            refused = _json(resp, 'promote', 422)
            if 'promote gate failed' not in json.dumps(refused):
                raise AssertionError(f'promote: HTTP 422 that is not a gate refusal: {refused}')
            continue
        accepted = _json(resp, 'promote', 202)
        pid = accepted['promote_id']

        def ended(pid: str = pid) -> dict[str, Any] | None:
            doc = _read(api, f'{prefix}/train/promote/{job}/jobs/{pid}', 'promote status')
            return doc if doc['status'] in ('done', 'failed') else None

        final = poll(f'promote {pid} to end', ended, timeout_s=PROMOTE_TIMEOUT_S)
        if final['status'] == 'done':
            return str(final['result']['served_name'])
    raise AssertionError(f'forced promote failed: {final.get("error")}')


def detections_on(api: Any, base_url: str, model: str, photos: Sequence[bytes]) -> int:
    """The detections the promoted model finds on the photos, through the API front."""
    found = 0
    for data in photos:

        def once(data: bytes = data) -> dict[str, Any] | None:
            resp = api.post(
                f'{base_url}/detect?model_name={model}',
                multipart={'image': {'name': 'p.jpg', 'mimeType': 'image/jpeg', 'buffer': data}},
            )
            return resp.json() if resp.status == 200 else None

        doc = poll(f'/detect on model {model}', once, timeout_s=300.0, step_s=5.0)
        found += len(doc.get('detections') or [])
    return found


def holdout_photos(api: Any, prefix: str, limit: int = 20) -> list[bytes]:
    """Original files of photos the frozen holdout hides, the slice the trained model is read on."""
    page = _read(api, f'{prefix}/crops?include_test=true&limit=500', 'holdout crops')
    image_ids = list(dict.fromkeys(c['image_id'] for c in page['crops'] if c['test_holdout']))
    out: list[bytes] = []
    for image_id in image_ids[:limit]:
        resp = read_response(api.get, f'{prefix}/images/{image_id}/file')
        if resp.status == 200:
            out.append(bytes(resp.body()))
    return out


def delete_model(api: Any, prefix: str, name: str) -> None:
    _json(api.delete(f'{prefix}/models/{name}?force=true'), 'delete model', 200)


def delete_project(api: Any, slug: str) -> None:
    resp = api.delete(f'{API_PREFIX}/projects/{slug}?confirm={slug}&force=true')
    _json(resp, 'delete project', 200, 202)
    poll(
        f'project {slug} to be gone', lambda: api.get(f'{API_PREFIX}/projects/{slug}').status == 404
    )
