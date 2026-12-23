#!/usr/bin/env python3
"""The wheel example, end to end, against a LIVE stack: label, export, train, promote, compare, infer.

A small public COCO subset of cars (CC BY) is labelled by the region stage (the segmenter,
prompt "wheel", the teacher), exported as a single-class dataset, trained for a few epochs, promoted,
compared with the teacher's boxes on held-out photos and called through ``POST /detect``. It proves
that the chain runs and gives sane non-zero numbers. It is an example, not a benchmark: there is no
accuracy target and no long run.

Steps, in this order (``STEPS``):

1. ``fetch``    the two pinned COCO sets (200 train photos, 50 held-out photos), SHA-256 verified
2. ``teacher``  create the project, activate the region profile and prompt pack, ingest the train
                photos, wait for the region stage to drain
3. ``export``   ``POST export/single_class`` (class ``wheel``, boxes from the region stage)
4. ``train``    ``train/preflight``, ``train/start`` (YOLO26n, the ``probe`` profile), follow the job
5. ``promote``  ``train/promote/{job_id}``, follow its job, the model listed ready by ``GET /models/``
6. ``compare``  label the held-out photos in a second project (the export has no filter by source,
                so one project would mix the train photos into the evaluation), export them, run
                ``bakeoff/run`` with the promoted model, read mAP50, mAP50-95 and recall
7. ``infer``    ``POST /detect`` with the promoted model on each held-out photo, timed
8. ``results``  one results JSON: counts, times, metrics, model name, manifest hashes

The offline twin that runs every step against a fake API is
``tests/scripts/test_wheel_example_dry_run.py``. Needs the stack up with the ``curation``,
``segmenter`` and ``trainer`` tiers, the evaluator service, and the two sets fetched
(``make sample-coco-cars-train``) and mounted into the API container.

Usage::

    .venv/bin/python scripts/examples/wheel_example_live.py \\
        --api http://localhost:4603 --container-dir /data/source/coco_car_wheel

Nothing here is run by CI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry


if TYPE_CHECKING:
    from collections.abc import Callable


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.curation import CURATION_PREFIX


EXAMPLES = REPO_ROOT / 'examples'
MANIFESTS = REPO_ROOT / 'scripts' / 'datasets' / 'manifests'

CLASS_NAME = 'wheel'
PARENT_CLASS = 'car'
STEPS = ('fetch', 'teacher', 'export', 'train', 'promote', 'compare', 'infer', 'results')
TIMEOUT = 60
#: Times a request the API refuses for now is sent again; an ingest that meets the models loading is
#: told 5 s each time, after waiting up to 30 s for them.
BUSY_RETRIES = 10
POLL_SECONDS = 5.0
BATCH = 16
# The seeds are part of the pins: the same seed picks the same ids.
SETS: dict[str, dict[str, Any]] = {
    'train': {
        'manifest': 'coco_car_train_200.json',
        'dir': 'train',
        'count': 200,
        'seed': 20261215,
        'scope': '--train-only',
        'source': 'coco_car_train',
    },
    'heldout': {
        'manifest': 'coco_car_heldout_50.json',
        'dir': 'heldout',
        'count': 50,
        'seed': 20261216,
        'scope': '--val-only',
        'source': 'coco_car_heldout',
    },
}
TRAIN_DONE = ('finished', 'failed', 'cancelled', 'skipped')


class WheelError(Exception):
    """A step failed; the message says which route answered what."""


@dataclass
class Config:
    api: str
    project: str
    prefix: str
    data_dir: Path
    container_dir: str
    results: Path
    gpu: str
    epochs: int
    drain_timeout: float
    train_timeout: float
    job_timeout: float
    model_name: str
    manifests_dir: Path = MANIFESTS

    @property
    def heldout_project(self) -> str:
        return f'{self.project}-heldout'


@dataclass
class Runtime:
    """The outside world of the walk: HTTP, the fetcher, the clock; the dry run replaces all three."""

    session: Any
    fetch: Callable[[Config], None]
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    ran: list[str] = field(default_factory=list)

    def call(self, method: str, url: str, **kwargs: Any) -> Any:
        response = self.session.request(method, url, timeout=TIMEOUT, **kwargs)
        if response.status_code >= 400:
            raise WheelError(f'{method} {url} -> {response.status_code}: {response.text[:500]}')
        return response.json() if response.content else None

    def poll(self, what: str, timeout: float, probe: Callable[[], Any]) -> Any:
        """Call ``probe`` until it returns something other than None; bounded by ``timeout``."""
        deadline = self.clock() + timeout
        while True:
            value = probe()
            if value is not None:
                return value
            if self.clock() >= deadline:
                raise WheelError(f'{what} did not finish in {timeout:.0f} s')
            self.sleep(POLL_SECONDS)


def api_session() -> requests.Session:
    """A session that sends a request again when the API refuses it for now: 503 with ``Retry-After``
    (an ingest while a model loads, a busy database), where nothing was stored. urllib3 waits as long
    as the header says (https://urllib3.readthedocs.io/en/stable/reference/urllib3.util.html)."""
    retry = Retry(
        total=BUSY_RETRIES,
        connect=0,
        read=0,
        status_forcelist=(503,),
        allowed_methods=None,
        backoff_factor=1,
        backoff_max=10,
        raise_on_status=False,
    )
    session = requests.Session()
    for scheme in ('http://', 'https://'):
        session.mount(scheme, HTTPAdapter(max_retries=retry))
    return session


def example_body(kind: str) -> dict[str, Any]:
    raw = json.loads((EXAMPLES / kind / 'vehicle_wheel.json').read_text())
    return {k: v for k, v in raw.items() if k not in ('_comment', 'name')}


# --- step 1: fetch and pin ---------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin_set(manifest: Path, images_dir: Path) -> dict[str, Any]:
    """Verify a pinned set. Rows without a ``sha256`` get one on the first run (the pin is then
    written back); later runs compare every file's SHA-256 with the pin and refuse a mismatch.

    Returns the set's summary for the results file: ids count and the manifest's own SHA-256.
    """
    rows = json.loads(manifest.read_text(encoding='utf-8'))
    changed = False
    for row in rows:
        path = images_dir / row['file_name']
        if not path.is_file():
            raise WheelError(f'{path}: missing; run `make sample-coco-cars-train`')
        digest = sha256_of(path)
        if 'sha256' not in row:
            row['sha256'] = digest
            changed = True
        elif row['sha256'] != digest:
            raise WheelError(f'{path}: sha256 differs from the pin in {manifest.name}')
    if changed:
        manifest.write_text(json.dumps(rows, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return {
        'images': len(rows),
        'image_ids': [r['image_id'] for r in rows],
        'manifest_sha256': sha256_of(manifest),
    }


def fetch_with_script(cfg: Config) -> None:
    """Run the pinned COCO fetcher for both sets (it verifies the selected ids against the pin)."""
    from scripts.datasets import fetch_coco_subset

    for spec in SETS.values():
        status = fetch_coco_subset.main(
            [
                '--out',
                str(cfg.data_dir / spec['dir']),
                '--classes',
                PARENT_CLASS,
                '--per-class',
                str(spec['count']),
                '--licenses',
                'by',
                '--seed',
                str(spec['seed']),
                spec['scope'],
                '--manifest',
                str(cfg.manifests_dir / spec['manifest']),
            ]
        )
        if status != 0:
            raise WheelError(f'the COCO fetcher failed for {spec["dir"]} (exit {status})')


def step_fetch(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    rt.fetch(cfg)
    sets = {
        name: pin_set(cfg.manifests_dir / spec['manifest'], cfg.data_dir / spec['dir'] / 'images')
        for name, spec in SETS.items()
    }
    overlap = set(sets['train']['image_ids']) & set(sets['heldout']['image_ids'])
    if overlap:
        raise WheelError(
            f'train and held-out sets share {len(overlap)} photos: {sorted(overlap)[:5]}'
        )
    for name, spec in SETS.items():
        if sets[name]['images'] != spec['count']:
            raise WheelError(
                f'{name}: {sets[name]["images"]} photos pinned, expected {spec["count"]}'
            )
    out['manifests'] = {
        name: {'images': s['images'], 'manifest_sha256': s['manifest_sha256']}
        for name, s in sets.items()
    }


# --- step 2: the teacher -----------------------------------------------------------------------


def create_project(cfg: Config, rt: Runtime, slug: str) -> None:
    """Create the project (or keep the one a previous run made) and wait until it is ``active``.

    A create is a background job: ``POST /projects`` answers 202 with the project ``building``, every
    route under it answers 409 ``project_building`` until the job ends, and ``GET /projects/{slug}``
    shows the status (docs/CURATION.md, docs/design/curation_api_contract.md "Status")."""
    base = f'{cfg.api}{cfg.prefix}'
    created = rt.session.post(
        f'{base}/projects', json={'slug': slug, 'display_name': slug.title()}, timeout=TIMEOUT
    )
    taken = created.status_code == 409 and created.json()['detail']['error'] == 'slug_taken'
    if created.status_code not in (200, 202) and not taken:  # slug_taken: a previous run made it
        raise WheelError(f'POST {base}/projects -> {created.status_code}: {created.text[:500]}')

    def active() -> Any:
        project = rt.call('GET', f'{base}/projects/{slug}')
        if project['status'] == 'failed':
            raise WheelError(f'project {slug} failed: {project.get("error")}')
        return project if project['status'] == 'active' else None

    rt.poll(f'the create of project {slug}', cfg.job_timeout, active)


def prepare_project(cfg: Config, rt: Runtime, slug: str) -> str:
    """Create the project, its classes, and activate the example profile and pack. Idempotent."""
    scoped = f'{cfg.api}{cfg.prefix}/projects/{slug}'
    create_project(cfg, rt, slug)
    for name in (PARENT_CLASS, CLASS_NAME):
        rt.session.post(f'{scoped}/classes', json={'name': name}, timeout=TIMEOUT)  # 409 = exists
    for kind in ('region_profiles', 'prompt_packs'):
        created = rt.session.post(
            f'{scoped}/{kind}',
            json={'name': 'wheel_example', 'body': example_body(kind)},
            timeout=TIMEOUT,
        )
        if created.status_code not in (201, 409):  # 409: a previous run saved it
            raise WheelError(f'POST {scoped}/{kind} -> {created.status_code}: {created.text[:500]}')
        current = rt.call('GET', f'{scoped}/{kind}/active')
        stored = current['source'] == 'stored'
        if not (stored and current['active']['name'] == 'wheel_example'):
            # The compare-and-set names what the store holds: `env` (the deployment default, which
            # `active` still names) and `off` both mean nothing is activated, sent as null.
            held = current['active']
            expected = {'name': held['name'], 'revision': held['revision']} if stored else None
            rt.call(
                'POST',
                f'{scoped}/{kind}/wheel_example/activate',
                json={'expected_active': expected},
            )
    return scoped


def ingest_and_drain(cfg: Config, rt: Runtime, scoped: str, which: str) -> float:
    """Ingest one set into the project and wait for the region stage; returns the seconds taken."""
    spec = SETS[which]
    names = sorted(
        r['file_name']
        for r in json.loads((cfg.manifests_dir / spec['manifest']).read_text(encoding='utf-8'))
    )
    started = rt.clock()
    for start in range(0, len(names), BATCH):
        items = [
            {'path': f'{cfg.container_dir}/{spec["dir"]}/images/{name}', 'source': spec['source']}
            for name in names[start : start + BATCH]
        ]
        rt.call('POST', f'{scoped}/ingest/batch', json={'items': items})

    def drained() -> Any:
        return True if rt.call('GET', f'{scoped}/ingest/region_drain')['drained'] else None

    rt.poll(f'the region queue of {scoped}', cfg.drain_timeout, drained)
    return rt.clock() - started


def step_teacher(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    scoped = prepare_project(cfg, rt, cfg.project)
    out['teacher_seconds'] = ingest_and_drain(cfg, rt, scoped, 'train')
    out['teacher_photos'] = SETS['train']['count']


# --- step 3: export ----------------------------------------------------------------------------


def export_wheels(rt: Runtime, scoped: str, profile_name: str) -> dict[str, Any]:
    body = {
        'profile_name': profile_name,
        'box_source': 'region',
        'region_class_name': CLASS_NAME,
        'image_mode': 'item_crop',
        # The profile's parent_classes already kept the region stage to items proposed as "car".
        'class_ids': [],
    }
    result = rt.call('POST', f'{scoped}/export/single_class', json=body)
    if result['class_count'] != 1 or result['positive_images'] < 1:
        raise WheelError(
            f'export has {result["class_count"]} class(es), {result["positive_images"]} positives'
        )
    return dict(result)


def step_export(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    scoped = f'{cfg.api}{cfg.prefix}/projects/{cfg.project}'
    result = export_wheels(rt, scoped, 'wheels')
    out['export'] = {
        k: result[k] for k in ('export_name', 'profile_name', 'positive_images', 'split_counts')
    }


# --- step 4: train -----------------------------------------------------------------------------


def step_train(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    scoped = f'{cfg.api}{cfg.prefix}/projects/{cfg.project}'
    spec = {
        'profile': 'probe',
        'model_size': 'n',
        'cuda_visible_devices': cfg.gpu,
        'hyperparameters': {'epochs': cfg.epochs},
        'single_cls': True,
        'dataset_export': {
            'export_name': out['export']['export_name'],
            'profile_name': out['export']['profile_name'],
        },
        'submitted_by': 'wheel_example',
    }
    report = rt.call('POST', f'{scoped}/train/preflight', json=spec)
    if report['blocked']:
        raise WheelError(f'preflight blocked the run: {report.get("summary", "")}')
    job_id = rt.call('POST', f'{scoped}/train/start', json=spec)['job_id']
    started = rt.clock()

    def finished() -> Any:
        status = rt.call('GET', f'{scoped}/train/status/{job_id}')
        return status if status['state'] in TRAIN_DONE else None

    status = rt.poll(f'training {job_id}', cfg.train_timeout, finished)
    if status['state'] != 'finished':
        raise WheelError(f'training ended {status["state"]}: {status.get("error")}')
    out['train'] = {
        'job_id': job_id,
        'seconds': rt.clock() - started,
        'epochs': cfg.epochs,
        'eval': status.get('eval'),
    }


# --- step 5: promote ---------------------------------------------------------------------------


def step_promote(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    scoped = f'{cfg.api}{cfg.prefix}/projects/{cfg.project}'
    job_id = out['train']['job_id']
    # force: the promote gate has an accuracy bar (mAP50 >= 0.65) and this example has none.
    accepted = rt.call(
        'POST',
        f'{scoped}/train/promote/{job_id}',
        params={'wait': 'false'},
        json={'served_name': cfg.model_name, 'force': True, 'overwrite': True},
    )
    promote_id = accepted['promote_id']

    def promoted() -> Any:
        status = rt.call('GET', f'{scoped}/train/promote/{job_id}/jobs/{promote_id}')
        return status if status['status'] in ('done', 'failed') else None

    status = rt.poll(f'promote {promote_id}', cfg.job_timeout, promoted)
    if status['status'] != 'done':
        raise WheelError(f'promote ended {status["status"]}: {status.get("error")}')
    # The served name carries the project's prefix (`<slug>__<name>` outside `default`): the job says it.
    served = status['served_name']
    models = rt.call('GET', f'{cfg.api}/models/')['models']
    entry = next((m for m in models if m['name'] == served), None)
    if entry is None or str(entry['status']).upper() != 'READY':
        raise WheelError(f'{served} is not listed ready by GET /models/')
    if entry.get('num_classes') != 1:
        raise WheelError(f'{served} has {entry.get("num_classes")} classes, expected 1')
    out['promote'] = {'model': served, 'status': entry['status'], 'forced': True}


# --- step 6: compare ---------------------------------------------------------------------------


def eval_dataset_id(rt: Runtime, scoped: str, export_name: str) -> str:
    datasets = rt.call('GET', f'{scoped}/bakeoff/eval_datasets')['datasets']
    for entry in datasets:
        if export_name in entry['id']:
            return str(entry['id'])
    raise WheelError(f'no eval dataset names the export {export_name}')


def step_compare(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    scoped = prepare_project(cfg, rt, cfg.heldout_project)
    out['heldout_teacher_seconds'] = ingest_and_drain(cfg, rt, scoped, 'heldout')
    export = export_wheels(rt, scoped, 'wheels_heldout')
    dataset_id = eval_dataset_id(rt, scoped, export['export_name'])
    model = out['promote']['model']
    accepted = rt.call(
        'POST',
        f'{scoped}/bakeoff/run',
        json={
            'models': [
                {
                    'source': 'custom',
                    'name': model,
                    'backend': 'frame_engine',
                    'served_model': model,
                }
            ],
            'datasets': [{'id': dataset_id}],
        },
    )
    job_id = accepted['job_id']

    def done() -> Any:
        status = rt.call('GET', f'{scoped}/bakeoff/status/{job_id}')
        return status if status['state'] in ('done', 'error') else None

    status = rt.poll(f'bake-off {job_id}', cfg.job_timeout, done)
    if status['state'] != 'done' or status['failed']:
        raise WheelError(
            f'bake-off ended {status["state"]}: {status.get("error")} {status["failed"]}'
        )
    comparison = rt.call('GET', f'{scoped}/bakeoff/results/{job_id}')
    names = [c['name'] for c in comparison['eval_classes']]
    if names != [CLASS_NAME]:
        raise WheelError(f'the held-out classes are {names}, expected [{CLASS_NAME!r}]')
    row = comparison['models'][0]
    if [c['eval_class_id'] for c in row['per_class']] != [
        c['eval_class_id'] for c in comparison['eval_classes']
    ]:
        raise WheelError('the model rows do not cover the held-out class')
    overall = row['overall']
    out['compare'] = {
        'job_id': job_id,
        'dataset': dataset_id,
        'map_50': overall['map_50'],
        'map_50_95': overall['map_50_95'],
        'recall': overall['recall'],
    }


# --- step 7: infer -----------------------------------------------------------------------------


def step_infer(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    names = sorted(
        r['file_name']
        for r in json.loads(
            (cfg.manifests_dir / SETS['heldout']['manifest']).read_text(encoding='utf-8')
        )
    )
    with_wheel = 0
    started = rt.clock()
    for name in names:
        image = (cfg.data_dir / SETS['heldout']['dir'] / 'images' / name).read_bytes()
        result = rt.call(
            'POST',
            f'{cfg.api}/detect',
            params={'model_name': out['promote']['model']},
            files={'image': (name, image, 'image/jpeg')},
        )
        with_wheel += 1 if result['num_detections'] > 0 else 0
    seconds = rt.clock() - started
    out['infer'] = {
        'photos': len(names),
        'photos_with_wheel': with_wheel,
        'seconds': seconds,
        'images_per_second': len(names) / seconds if seconds > 0 else None,
    }


# --- step 8: the results -----------------------------------------------------------------------


def check_pass(out: dict[str, Any]) -> None:
    """The pass bar: the chain finished, a wheel box came back, the metrics are above zero."""
    if out['infer']['photos_with_wheel'] < 1:
        raise WheelError('no held-out photo got a wheel box from the promoted model')
    zero = [k for k in ('map_50', 'map_50_95', 'recall') if not (out['compare'][k] or 0) > 0]
    if zero:
        raise WheelError(f'metrics at zero or missing: {zero} (a wrong export or class mapping)')


def step_results(cfg: Config, rt: Runtime, out: dict[str, Any]) -> None:
    check_pass(out)
    out['class_name'] = CLASS_NAME
    out['steps'] = list(rt.ran)
    cfg.results.parent.mkdir(parents=True, exist_ok=True)
    cfg.results.write_text(json.dumps(out, indent=2, sort_keys=True) + '\n', encoding='utf-8')


STEP_FUNCTIONS: dict[str, Callable[[Config, Runtime, dict[str, Any]], None]] = {
    'fetch': step_fetch,
    'teacher': step_teacher,
    'export': step_export,
    'train': step_train,
    'promote': step_promote,
    'compare': step_compare,
    'infer': step_infer,
    'results': step_results,
}


def run(cfg: Config, rt: Runtime) -> dict[str, Any]:
    """Run every step in order; the first failure stops the walk with the step named."""
    out: dict[str, Any] = {}
    for name in STEPS:
        rt.ran.append(name)
        try:
            STEP_FUNCTIONS[name](cfg, rt, out)
        except WheelError as exc:
            raise WheelError(f'step {name}: {exc}') from exc
        print(f'{name}: ok', flush=True)
    return out


def main() -> int:
    from scripts.lib import api_auth

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--project', default='wheels')
    ap.add_argument('--api-prefix', default=CURATION_PREFIX)
    ap.add_argument(
        '--data-dir',
        type=Path,
        default=Path('data/samples/coco_car_wheel'),
        help='host folder that holds train/ and heldout/ (what `make sample-coco-cars-train` wrote)',
    )
    ap.add_argument(
        '--container-dir', required=True, help='the same folder as the API container sees it'
    )
    ap.add_argument(
        '--results', type=Path, default=Path('data/samples/coco_car_wheel/results.json')
    )
    ap.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES for the training job')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--model-name', default='wheel_example')
    ap.add_argument(
        '--fetch-only',
        action='store_true',
        help='step 1 only: fetch both sets and write or verify their pins (no stack needed)',
    )
    ap.add_argument('--drain-timeout', type=float, default=900.0)
    ap.add_argument('--train-timeout', type=float, default=900.0)
    ap.add_argument('--job-timeout', type=float, default=600.0)
    args = ap.parse_args()
    cfg = Config(
        api=args.api,
        project=args.project,
        prefix=args.api_prefix,
        data_dir=args.data_dir,
        container_dir=args.container_dir.rstrip('/'),
        results=args.results,
        gpu=args.gpu,
        epochs=args.epochs,
        drain_timeout=args.drain_timeout,
        train_timeout=args.train_timeout,
        job_timeout=args.job_timeout,
        model_name=args.model_name,
    )
    if args.fetch_only:
        try:
            step_fetch(cfg, Runtime(session=None, fetch=fetch_with_script), {})
        except WheelError as exc:
            print(f'FAILED {exc}', file=sys.stderr)
            return 1
        return 0
    session = api_session()
    session.headers.update(api_auth.headers_for(args.api, args))
    try:
        run(cfg, Runtime(session=session, fetch=fetch_with_script))
    except WheelError as exc:
        print(f'FAILED {exc}', file=sys.stderr)
        return 1
    print(f'results: {cfg.results}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
