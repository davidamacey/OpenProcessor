"""The wheel example, offline, inside a REAL project on the record.

create project -> import the fixture (the import job's own steps) -> the primary detector's
proposals -> the ``vehicle_wheel`` region profile and prompt pack through the config routes ->
the region worker finds wheels -> a person adds a wheel through the route -> export. The database
is a real migrated PostgreSQL; the fakes sit only at the boundary (the frame engine, the
segmenter and the VLM). Everything between is production code.

Two invariants are asserted at every hop:

* a sibling project (``default``) is never touched: its rows (counts, the folded items) are what
  they were before the example began;
* class identity is the NAME: no hop carries a raw class index across a boundary, so a box keeps
  its name through import, detection, region processing and export. The fixture's YAML numbering,
  the project registry's ids and the export's dense ids are all different on purpose.

The fixture is built by ``scripts/datasets/build_import_fixture.py`` from a tiny synthetic
COCO-shaped dataset (no network, no COCO pixels).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from curation.config_test_stack import SEGMENTER_URL, Upstream
from curation.open_vocab_fixtures import install_cutting_engine
from fastapi.testclient import TestClient
from fixtures.job_rows import sql
from PIL import Image
from projects.combine.world import RecordWorld

from integration.wheel_worker import run_region_worker
from scripts.datasets import build_import_fixture as fx
from src.db.repos.analysers import config_sha256
from src.schemas.curation.exports import ExportRef
from src.services.curation.dataset_import.mapping import ClassMappingEntry
from src.services.curation.export_support import resolve_export
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.config.projects import ProjectRecord

pytestmark = [pytest.mark.integration, pytest.mark.db]

SLUG = 'cars'
API = f'/curation/projects/{SLUG}'
EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'
# Created in this order on purpose: no registry id equals the id the fixture's
# data.yaml gives the same name (truck 0, Car 1, automobile 2, bus 3).
CLASS_ORDER = ('bus', 'wheel', 'truck', 'car')
# data.yaml name -> registry class name (``Car`` and ``automobile`` merge).
DATASET_TO_NAME = {'Car': 'car', 'automobile': 'car', 'truck': 'truck', 'bus': 'bus'}
# The primary detector's one box on every photo the import reads (fractions of the detector canvas).
DETECTOR_BOX = (0.1, 0.1, 0.5, 0.5)


class Stack:
    """The record world, the curation routes mounted on a bare app, and the folder of the test."""

    def __init__(self, world: RecordWorld, client: TestClient) -> None:
        self.world = world
        self.client = client
        self.tmp = world.tmp

    def harness(self) -> Any:
        return self.world.bound(SLUG)


@pytest.fixture
def stack(pg_registry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Stack]:
    from _curation_app import shared_curation_app

    from src.services.config_store.store import reset_config_stores

    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path / 'projects_data'))
    # the export asks the engine for each crop; the fake cuts the real fixture files into a store
    install_cutting_engine(tmp_path, monkeypatch)
    # preflight asks the broker which workers consume gpu_train (a read-only inspect, 5A-4); there is
    # no broker and no trainer here, so nobody answers
    monkeypatch.setattr('src.services.training.trainer_reachability._inspect_active_queues', dict)
    # the profile's validation and the VLM endpoint's check ask the segmenter and the VLM over HTTP
    upstream = Upstream()

    async def serve(_transport: Any, request: httpx.Request) -> httpx.Response:
        return await upstream.handle(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', serve)
    monkeypatch.setenv('OP_SEGMENTER_URL', SEGMENTER_URL)
    world = RecordWorld(tmp_path, monkeypatch, pg_registry)
    reset_config_stores()
    with TestClient(shared_curation_app()) as client:
        yield Stack(world, client)
    reset_config_stores()


# ----------------------------------------------------------------- the fixture


def synthetic_coco() -> tuple[dict[str, Any], dict[str, Any]]:
    """Faked COCO annotations of the shape ``fetch_coco_subset.py`` writes:
    cars, trucks and buses, a crowd box, and two frames with no vehicle."""
    images, anns = [], []
    for i in range(1, 11):
        images.append({'id': i, 'file_name': f'{i:012d}.jpg', 'width': 320, 'height': 240})
        cat, box = {0: (8, [20, 40, 200, 150]), 1: (6, [30, 30, 240, 160])}.get(
            i % 4, (3, [40 + i, 60, 180, 130])
        )
        anns.append({'id': i, 'image_id': i, 'category_id': cat, 'bbox': box, 'iscrowd': 0})
    anns.append({'id': 99, 'image_id': 2, 'category_id': 3, 'bbox': [0, 0, 30, 30], 'iscrowd': 1})
    images.extend(
        {'id': j, 'file_name': f'{j:012d}.jpg', 'width': 320, 'height': 240} for j in (101, 102)
    )
    categories = [{'id': 3, 'name': 'car'}, {'id': 6, 'name': 'bus'}, {'id': 8, 'name': 'truck'}]
    return {'images': images, 'annotations': anns, 'categories': categories}, {
        'negative_image_ids': [101, 102],
        'seed': 1,
    }


def write_jpeg(name: str, dest: Path, width: int, height: int) -> None:
    """A decodable JPEG whose bytes differ per image (identical bytes would be
    deduplicated into one image by the importer)."""
    n = int(name.split('.', maxsplit=1)[0])
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (width, height), (n * 37 % 256, n * 91 % 256, n * 13 % 256)).save(
        dest, format='JPEG'
    )


def build_fixture(tmp: Path) -> dict[str, Any]:
    annotations, meta = synthetic_coco()
    return fx.build_variants(annotations, meta, tmp / 'fixture', write_jpeg)


def dataset_boxes(root: Path, names: dict[str, str]) -> list[tuple[str, str, tuple[float, ...]]]:
    """``(image file, dataset class name, xyxy)`` for every valid label row,
    read straight from the label files, independent of the importer."""
    rows: list[tuple[str, str, tuple[float, ...]]] = []
    for txt in sorted((root / 'labels').rglob('*.txt')):
        image = next((root / 'images').rglob(f'{txt.stem}.jpg'), None)
        if image is None:
            continue
        for line in txt.read_text().splitlines():
            parts = line.split()
            if parts[0] not in names:
                continue
            coords = [float(v) for v in parts[1:]]
            if len(parts) == 5:
                cx, cy, w, h = coords
                box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            elif len(parts) >= 7 and len(parts) % 2 == 1:  # a polygon row is its bounding box
                box = (min(coords[0::2]), min(coords[1::2]), max(coords[0::2]), max(coords[1::2]))
            else:
                continue
            if min(box) < 0 or max(box) > 1:
                continue
            rows.append((image.name, names[parts[0]], box))
    return rows


# --------------------------------------------------------- segmenter + VLM fakes

# One car crop's segmenter candidates, in the item-crop frame: two wheels, a
# roof (no wheel: the VLM stand-in rejects it), a third wheel and a weak
# bumper that ``max_regions_per_item`` (4) must cut.
WHEEL_L = (0.10, 0.60, 0.30, 0.95)
WHEEL_R = (0.65, 0.60, 0.90, 0.95)
ROOF = (0.30, 0.05, 0.70, 0.25)
WHEEL_3 = (0.40, 0.70, 0.50, 0.90)
BUMPER = (0.45, 0.55, 0.55, 0.65)
SCORED = [(WHEEL_L, 0.9), (WHEEL_R, 0.85), (ROOF, 0.6), (WHEEL_3, 0.5), (BUMPER, 0.2)]


def candidates() -> list[RegionCandidate]:
    return [RegionCandidate(bbox_norm=b, score=sc, source='sam3') for b, sc in SCORED]


def to_frame(parent: list[float], crop_box: tuple[float, ...]) -> tuple[float, float, float, float]:
    """A crop-frame box mapped into the source frame (independent of the worker)."""
    px1, py1, px2, py2 = parent
    w, h = px2 - px1, py2 - py1
    return (
        px1 + crop_box[0] * w,
        py1 + crop_box[1] * h,
        px1 + crop_box[2] * w,
        py1 + crop_box[3] * h,
    )


def example_body(kind: str) -> dict[str, Any]:
    raw = json.loads((EXAMPLES / kind / 'vehicle_wheel.json').read_text())
    return {k: v for k, v in raw.items() if k not in ('_comment', 'name')}


def close_to(a: Any, b: Any) -> bool:
    return all(abs(x - y) < 1e-4 for x, y in zip(a, b, strict=True))


def mapping_of(ids: dict[str, int]) -> list[ClassMappingEntry]:
    return [
        ClassMappingEntry(dataset_class=d, action='map', class_id=ids[n])
        for d, n in DATASET_TO_NAME.items()
    ]


def in_the_store(world: RecordWorld, slug: str) -> ProjectRecord:
    """The project with its export folder where a stored project has it (the store, under its
    key: ``resources_from_stored``), which the preflight's project check reads; the world's record
    has a folder of its own under the projects data root."""
    record = world.records[slug]
    folder = world.tmp / 'store' / 'projects' / str(record.lock_key) / 'derived' / 'exports'
    stored = dataclasses.replace(
        record, resources=dataclasses.replace(record.resources, export_root=folder)
    )
    world.records[slug] = stored
    return stored


def run_import(stack: Stack, root: Path, mapping: list[ClassMappingEntry], **options: Any) -> Any:
    """Run the import as the job does, in the project; the store of its job state and ledger."""
    with stack.harness() as h:
        store, _ctx = asyncio.run(h.run(h.request(root, mapping, **options)))
        return store


def project_items(stack: Stack) -> dict[str, dict[str, Any]]:
    return stack.world.items(SLUG)


def pending_region_crops(stack: Stack) -> set[str]:
    """The wire ids of the items the region worker will pick up: a pending ``item_region_results`` row."""
    return {
        crop
        for (crop,) in sql(
            stack.world.pg,
            "SELECT replace(i.crop_id::text, '-', '') FROM item_region_results r "
            "JOIN items i ON i.item_key = r.item_key WHERE r.status LIKE 'pending%%' "
            'AND r.project_id = %s',
            stack.world.records[SLUG].id,
        )
    }


def proposal_names(stack: Stack, crops: set[str]) -> dict[str, str]:
    """The detector's own label of each item, from its detection rows."""
    return dict(
        sql(
            stack.world.pg,
            "SELECT replace(i.crop_id::text, '-', ''), d.proposal_name FROM detections d "
            'JOIN items i ON i.item_key = d.item_key '
            "WHERE replace(i.crop_id::text, '-', '') = ANY(%s) AND d.proposal_name IS NOT NULL",
            sorted(crops),
        )
    )


def region_results(stack: Stack, crop: str) -> dict[str, Any]:
    """The item's ``item_region_results`` row and the analyser that wrote it."""
    ((status, verifier, version, chain, name, analyser_version, digest),) = sql(
        stack.world.pg,
        'SELECT r.status, r.verifier, r.verifier_version, r.detector_chain, a.name, a.version, '
        'a.config_sha256 '
        'FROM item_region_results r JOIN analysers a ON a.analyser_id = r.analyser_id '
        'JOIN items i ON i.item_key = r.item_key '
        "WHERE replace(i.crop_id::text, '-', '') = %s",
        crop,
    )
    return {
        'status': status,
        'verifier': verifier,
        'verifier_version': version,
        'chain': list(chain),
        'analyser': (name, analyser_version),
        'digest': digest,
    }


def region_texts(stack: Stack, crop: str) -> int:
    """How many ``box_texts`` rows the item's boxes carry."""
    return sql(
        stack.world.pg,
        'SELECT count(*) FROM box_texts t JOIN region_boxes b ON b.box_key = t.box_key '
        'JOIN items i ON i.item_key = b.item_key '
        "WHERE replace(i.crop_id::text, '-', '') = %s",
        crop,
    )[0][0]


def region_result_count(stack: Stack, crops: set[str]) -> int:
    """How many of the items have a region result row."""
    return sql(
        stack.world.pg,
        'SELECT count(*) FROM item_region_results r JOIN items i ON i.item_key = r.item_key '
        "WHERE replace(i.crop_id::text, '-', '') = ANY(%s)",
        sorted(crops),
    )[0][0]


def region_revision(stack: Stack, crop: str) -> int:
    return sql(
        stack.world.pg,
        'SELECT s.region_revision FROM item_state s JOIN items i ON i.item_key = s.item_key '
        "WHERE replace(i.crop_id::text, '-', '') = %s",
        crop,
    )[0][0]


# ------------------------------------------------------------------- the tests


def test_wheel_example_end_to_end(
    stack: Stack, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world, client = stack.world, stack.client

    # -- hop 1: a project with its classes, beside a sibling it must never touch ---
    asyncio.run(world.project('default', ['car']))
    _sentinel_image, (sentinel,) = asyncio.run(
        world.add_image('default', items=[{'cls': 'car', 'bbox': [0.1, 0.1, 0.5, 0.5]}])
    )
    sibling = world.snapshot('default')
    sibling_items = world.items('default')
    asyncio.run(world.project(SLUG, list(CLASS_ORDER)))
    record = in_the_store(world, SLUG)
    ids = world.registry_ids(SLUG)
    assert set(ids) == set(CLASS_ORDER)
    assert world.snapshot('default') == sibling

    # -- hop 2: import the fixture; labels resolve by NAME -------------------
    fixture = build_fixture(tmp_path)
    spec = fixture['variants']['yolo']
    yaml_names = dict(spec['names'])
    for dataset_name, name in DATASET_TO_NAME.items():
        yaml_index = next(i for i, n in yaml_names.items() if n == dataset_name)
        assert int(yaml_index) != ids[name], 'the fixture must not number classes like the project'
    root = tmp_path / 'fixture' / 'yolo'
    with stack.harness() as h:
        h.engine.boxes = [DETECTOR_BOX]
    store = run_import(stack, root, mapping_of(ids), processing='propose')
    job = store.job.read()
    assert job['status'] == 'completed', job
    report = job['report']
    expected = spec['expected_report']
    assert report['negatives'] == expected['label_states']['negative']
    assert report['unlabeled'] == expected['label_states']['unlabeled']
    assert report['items_created'] == sum(expected['boxes_per_class'].values())

    items = project_items(stack)
    imported = [d for d in items.values() if d['class_source'] == 'external_label']
    truth = dataset_boxes(root, yaml_names)
    assert len(truth) == len(imported)
    for image, dataset_name, xyxy in truth:
        # the record keeps a box as single-precision numbers, so a box is found within 1e-4
        (item,) = (
            d
            for d in imported
            if f'{d["import_source_stem"]}.jpg' == image and close_to(d['bbox_norm'], xyxy)
        )
        name = DATASET_TO_NAME[dataset_name]
        assert (item['class_name'], item['class_id']) == (name, ids[name]), (image, dataset_name)
        assert item['class_validated'] is True
    per_name = {
        n: sum(1 for d in imported if d['class_name'] == n) for n in ('car', 'truck', 'bus')
    }
    assert (
        per_name['car']
        == expected['boxes_per_class']['Car'] + expected['boxes_per_class']['automobile']
    )

    # -- hop 3: the primary detector's proposals are machine items: no class (the detector's
    # own label is the detection's proposal name), never validated, never a project class --
    proposals = [d for d in items.values() if d['proposed_by_import']]
    assert len(proposals) == report['proposals_created'] == 12
    assert {d['class_source'] for d in proposals} == {'item_proposal'}
    assert {d['class_validated'] for d in proposals} == {False}
    assert {d['class_id'] for d in proposals} == {None}
    named = proposal_names(stack, {d['crop_id'] for d in proposals})
    assert len(named) == len(proposals)
    assert not {normalize_class_name(n) for n in named.values()} & set(ids)

    # -- hop 4: the example profile and pack, through the config routes ------
    for kind in ('region_profiles', 'prompt_packs'):
        body = {'name': 'wheel_example', 'body': example_body(kind)}
        made = client.post(f'{API}/{kind}', json=body)
        assert made.status_code == 201, made.text
        act = client.post(f'{API}/{kind}/wheel_example/activate', json={'expected_active': None})
        assert act.status_code == 200, act.text
        assert act.json()['active'] == {
            'name': 'wheel_example',
            'revision': 1,
            'display_name': 'Wheel example',
        }
    # a project calls no VLM until it activates one: opt in to the deployment's
    monkeypatch.setenv('OP_VLM_URL', 'http://vlm.invalid:8000')
    on = client.post(f'{API}/vlm/endpoints/env/activate', json={'expected_active': None})
    assert on.status_code == 200, on.text

    # -- hop 5: the worker finds wheels, on car items only (by name) ---------
    cars = {k: d for k, d in items.items() if d['class_name'] == 'car'}
    assert len(cars) == per_name['car']
    dry = client.post(
        f'{API}/reprocess',
        json={
            'targets': {'filter': {'missing_status': True}},
            'scopes': ['region'],
            'dry_run': True,
        },
    )
    assert dry.status_code == 200, dry.text
    assert dry.json()['scopes'][0]['queued'] == 0
    assert pending_region_crops(stack) == set()
    go = client.post(
        f'{API}/reprocess',
        json={
            'targets': {'filter': {'missing_status': True}},
            'scopes': ['region'],
            'dry_run': False,
        },
    )
    assert go.status_code == 200, go.text
    # Only the profile's parent class (car) is queued; truck and bus items are not.
    assert pending_region_crops(stack) == set(cars)

    def done() -> bool:
        (pending,) = sql(
            world.pg,
            "SELECT count(*) FROM item_region_results WHERE status LIKE 'pending%%' "
            'AND project_id = %s',
            record.id,
        )
        return pending[0] == 0

    mocks = asyncio.run(
        run_region_worker(
            tmp_path,
            monkeypatch,
            records=[record, world.records['default']],
            segmenter=candidates,
            done=done,
        )
    )
    after = project_items(stack)
    assert len(mocks.segment_calls) == len(cars)
    assert sorted(c for batch in mocks.vlm_batches for c in batch) == sorted(cars)
    for crop, before in cars.items():
        item = after[crop]
        assert item['class_name'] == 'car'  # the region stage never rewrites the class
        assert item['region_status'] == 'detected'
        assert item['region_verifier'] == 'fake-vlm'
        boxes = item['region_boxes']
        assert [b['state'] for b in boxes] == ['accepted', 'accepted', 'rejected', 'accepted']
        assert [b['score'] for b in boxes] == [0.9, 0.85, 0.6, 0.5]  # the 0.2 bumper was cut
        for box, (crop_box, _score) in zip(boxes, SCORED, strict=False):
            assert close_to(box['bbox_norm'], to_frame(before['bbox_norm'], crop_box))
        # three accepted wheels and the roof the VLM rejected
        assert Counter(b['state'] for b in boxes) == {'accepted': 3, 'rejected': 1}
        # provenance: the profile and pack that produced it, the endpoint that verified it
        results = region_results(stack, crop)
        assert results['analyser'] == ('wheel_example', '1')
        assert results['digest'] == config_sha256(
            {'profile': 'wheel_example', 'revision': 1, 'pack': 'wheel_example@1'}
        )
        assert (results['verifier'], results['verifier_version']) == ('fake-vlm', '1')
        assert results['chain'] == ['vlm_visible:yes', 'sam3:hit', 'sam3:combined_verify_ok']
        for box in boxes:
            assert (box['detector'], box['source']) == ('sam3', 'segmenter')
        assert region_texts(stack, crop) == 0  # a text-free profile: no box carries a text
    untouched = {k: d for k, d in after.items() if k not in cars}
    assert untouched
    for d in untouched.values():
        assert not d.get('region_boxes')
        assert d['region_status'] is None
    assert (
        region_result_count(stack, set(untouched)) == 0
    )  # no item outside the parent class was queued
    assert world.snapshot('default') == sibling

    # -- hop 5b: a person adds a missed wheel to one car through the route ---
    edited_id = sorted(cars)[0]
    edited = after[edited_id]
    missed = (0.02, 0.70, 0.08, 0.90)
    put = client.put(
        f'{API}/crops/{edited_id}/regions',
        json={
            'boxes': [{'box_id': b['box_id']} for b in edited['region_boxes']]
            + [{'box_id': None, 'bbox_norm': list(to_frame(edited['bbox_norm'], missed))}],
            'frame': 'source',
            'expected_region_revision': region_revision(stack, edited_id),
        },
    )
    assert put.status_code == 200, put.text
    edited = project_items(stack)[edited_id]
    assert [b['state'] for b in edited['region_boxes']] == ['accepted'] * 2 + ['rejected'] + [
        'accepted'
    ] * 2
    assert Counter(b['state'] for b in edited['region_boxes']) == {'accepted': 4, 'rejected': 1}
    assert edited['region_validated'] is True
    assert edited['region_boxes'][-1]['source'] == 'human'
    assert edited['region_boxes'][2]['rejection_reason'] == 'region_visible_elsewhere'
    assert world.snapshot('default') == sibling

    # -- hop 6: export wheels from the car crops -----------------------------
    exp = client.post(
        f'{API}/export/single_class',
        json={
            'profile_name': 'wheels',
            'class_ids': [ids['car']],
            'box_source': 'region',
            'region_class_name': 'wheel',
            'image_mode': 'item_crop',
            'seed': 7,
            'empty_bg_ratio': 0.0,
        },
    )
    assert exp.status_code == 200, exp.text
    ref = {'profile_name': exp.json()['profile_name'], 'export_name': exp.json()['export_name']}
    assert ref['profile_name'] == 'wheels'
    assert not {'export_dir', 'manifest_path', 'data_yaml_path', 'current_symlink'} & set(
        exp.json()
    )
    # an export lives in the store, under the project's own folder (lane FS-b); the server
    # resolves the name to it
    out = resolve_export(ExportRef(**ref), project_key=record.lock_key)
    assert out.is_relative_to(record.resources.export_root)
    assert exp.json()['positive_images'] == len(cars)
    assert '  0: wheel\n' in (out / 'data.yaml').read_text()
    registry_doc = json.loads((out / 'class_registry.json').read_text())
    assert registry_doc['names'] == ['wheel']
    # the parent filter is named by the project's own registry, never by position
    assert registry_doc['classes'] == [{'class_id': ids['car'], 'class_name': 'car'}]
    wheel_rows = sorted(
        tuple(round(float(v), 4) for v in line.split()[1:])
        for crop_box in (WHEEL_L, WHEEL_R, WHEEL_3)
        for line in [
            '0 '
            + ' '.join(
                f'{v:.6f}'
                for v in (
                    (crop_box[0] + crop_box[2]) / 2,
                    (crop_box[1] + crop_box[3]) / 2,
                    crop_box[2] - crop_box[0],
                    crop_box[3] - crop_box[1],
                )
            )
        ]
    )
    label_files = sorted((out / 'labels').rglob('*.txt'))
    assert len(label_files) == len(cars)
    missed_row = (
        round((missed[0] + missed[2]) / 2, 4),
        round((missed[1] + missed[3]) / 2, 4),
        round(missed[2] - missed[0], 4),
        round(missed[3] - missed[1], 4),
    )
    edited_labels = [p for p in label_files if edited_id in p.stem]
    assert len(edited_labels) == 1, 'the human-edited car is exported under its own crop id'
    for path in label_files:
        rows = [ln.split() for ln in path.read_text().splitlines()]
        assert {r[0] for r in rows} == {'0'}  # the one dense id: wheel
        got = sorted(tuple(round(float(v), 4) for v in r[1:]) for r in rows)
        # three machine wheels per car, plus the one the person added to the edited car
        assert got == (sorted([*wheel_rows, missed_row]) if path in edited_labels else wheel_rows)
    by_split = {s: len(list((out / 'labels' / s).glob('*.txt'))) for s in ('train', 'val')}
    for split in ('train', 'val'):
        assert by_split[split] == sum(1 for d in cars.values() if d['dataset_split'] == split)

    # no trainer volume here, whichever disk the test's folder is on: the check compares it with the root's
    monkeypatch.setattr(
        'src.services.training.preflight_run.training_volume_mount_sane', lambda _path: False
    )
    pre = client.post(f'{API}/train/preflight', json={'dataset_export': ref})
    assert pre.status_code == 200, pre.text
    checks = {c['name']: c['severity'] for c in pre.json()['checks']}
    # The export itself is sound for a single-class run: pairing, emptiness and
    # splits all pass. What blocks is only the environment (no trainer worker and no trainer
    # volume in this process) and the 5-frame size of the toy dataset.
    for name in (
        'region_pairing',
        'empty_labels',
        'export_not_empty',
        'export_splits_nonempty',
        'export_class_map',
    ):
        assert checks[name] == 'ok', (name, pre.json())
    assert {n for n, sev in checks.items() if sev == 'block'} == {
        'free_disk',
        'trainer_reachable',
        'class_balance',
        'test_holdout',
    }

    # -- the sibling project, end to end --------------------------------------
    assert world.snapshot('default') == sibling
    assert world.items('default') == sibling_items
    assert set(sibling_items) == {sentinel}


def test_the_sibling_check_notices_a_change(stack: Stack) -> None:
    """The ``default``-untouched assertions of the example are only worth something if the
    snapshot would notice a change: a person's relabel of the sibling's item moves it."""
    world = stack.world
    asyncio.run(world.project('default', ['car', 'truck']))
    _image, (crop,) = asyncio.run(
        world.add_image('default', items=[{'cls': 'car', 'bbox': [0.1, 0.1, 0.5, 0.5]}])
    )
    before = world.snapshot('default')
    assert world.snapshot('default') == before
    with world.bound('default') as h:
        asyncio.run(h.person_label([crop], 'truck'))
    assert world.snapshot('default') != before


def test_coco_variant_is_detected_and_imports(stack: Stack, tmp_path: Path) -> None:
    """The ``coco/`` layout of the same fixture (``images/`` next to
    ``annotations/``) is detected as COCO without naming the format."""
    world, client = stack.world, stack.client
    asyncio.run(world.project('default', ['car']))
    asyncio.run(world.project(SLUG, list(CLASS_ORDER)))
    ids = world.registry_ids(SLUG)
    sibling = world.snapshot('default')
    fixture = build_fixture(tmp_path)
    spec = fixture['variants']['coco']
    root = tmp_path / 'fixture' / 'coco'
    body = {'source': {'path': str(root)}}
    pre = client.post(f'{API}/datasets/preview', json=body)
    assert pre.status_code == 200, pre.text
    assert pre.json()['format'] == 'coco'
    issues = {i['code']: i['count'] for i in pre.json()['issues']}
    assert issues.get('coco_crowd_skipped', 0) == spec['expected_issues']['coco_crowd_skipped']
    mapping = [
        ClassMappingEntry(dataset_class=n, action='map', class_id=ids[n])
        for n in ('car', 'truck', 'bus')
    ]
    store = run_import(stack, root, mapping)
    job = store.job.read()
    assert job['status'] == 'completed', job
    items = project_items(stack)
    got = {n: sum(1 for d in items.values() if d['class_name'] == n) for n in ids}
    assert got['car'] == spec['expected_report']['boxes_per_class']['car']
    assert got['truck'] == spec['expected_report']['boxes_per_class']['truck']
    assert got['bus'] == spec['expected_report']['boxes_per_class']['bus']
    assert job['report']['negatives'] == spec['expected_report']['label_states']['negative']
    assert world.snapshot('default') == sibling
