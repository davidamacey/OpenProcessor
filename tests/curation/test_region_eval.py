"""Tests for the region-cascade-vs-ground-truth evaluator
(:mod:`src.services.curation.region_eval` and
``scripts/curation/eval_regions_vs_gt.py``).

The record reads go through :class:`FakeRegionSource`, a reader that resolves a frame by
its id or its path and serves the item records the way the database source does: the cohort ->
image_id -> items join is exercised, the records go through :func:`region_records`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import uuid
from dataclasses import fields
from typing import TYPE_CHECKING, Any

import pytest

from src.config import RegionStatus
from src.db.repos.item_records import BoxRecord, ItemRecord, ItemStateRecord
from src.domain.wire_ids import to_wire
from src.services.curation.region_eval import evaluate, run_eval
from src.services.curation.region_eval_data import (
    NO_DETECTOR,
    CohortImage,
    RegionRecord,
    region_records,
)
from src.services.curation.region_eval_geometry import (
    greedy_match,
    iou,
    parse_yolo_labels,
    yolo_to_xyxy,
)


if TYPE_CHECKING:
    from pathlib import Path


DET = RegionStatus.DETECTED.value


def _crop(name: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_OID, name)


def _wire(name: str) -> str:
    return to_wire(_crop(name))


def _state(**over: Any) -> ItemStateRecord:
    base: dict[str, Any] = {f.name: None for f in fields(ItemStateRecord)} | {
        'crop_id': _crop('x'),
        'bbox': [0.0, 0.0, 1.0, 1.0],
    }
    return ItemStateRecord(**(base | over))


def _box(bbox: Any, state: str = 'accepted', **over: Any) -> BoxRecord:
    base: dict[str, Any] = {f.name: None for f in fields(BoxRecord)} | {
        'box_id': 'b1',
        'bbox': list(bbox),
        'state': state,
        'ordinal': 0,
        'texts': (),
    }
    return BoxRecord(**(base | over))


def _record(crop: str, status: str | None, boxes: tuple[BoxRecord, ...] = ()) -> ItemRecord:
    state = _state(crop_id=_crop(crop), region_status=status)
    return ItemRecord(
        item_key=1,
        crop_id=_crop(crop),
        photo_key=1,
        image_id=_crop('frame'),
        cache_key='aaaaaaaaaaaa',
        photo_source=None,
        class_name=None,
        state=state,
        boxes=boxes,
    )


# =============================================================================
# Geometry / parsing
# =============================================================================


def test_yolo_to_xyxy_and_clamp() -> None:
    assert yolo_to_xyxy(0.5, 0.5, 0.2, 0.4) == pytest.approx((0.4, 0.3, 0.6, 0.7))
    assert yolo_to_xyxy(0.05, 0.5, 0.2, 0.2) == pytest.approx((0.0, 0.4, 0.15, 0.6))


def test_parse_yolo_labels_rows_segments_and_class_filter() -> None:
    text = (
        '# comment\n'
        '0 0.5 0.5 0.2 0.2\n'
        '\n'
        '1 0.1 0.1 0.1 0.1\n'
        '0 0.1 0.2 0.3 0.2 0.3 0.4 0.1 0.4\n'  # polygon -> its bounding box
        'garbage row\n'
        '0 0.5 0.5\n'
    )
    boxes = parse_yolo_labels(text)
    assert len(boxes) == 3
    assert boxes[2] == pytest.approx((0.1, 0.2, 0.3, 0.4))
    assert parse_yolo_labels(text, [1]) == [pytest.approx((0.05, 0.05, 0.15, 0.15))]
    assert parse_yolo_labels('') == []


def test_iou_basic() -> None:
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == pytest.approx(1.0)
    assert iou((0, 0, 0.5, 1), (0.5, 0, 1, 1)) == 0.0
    assert iou((0, 0, 0.5, 0.5), (0.25, 0.25, 0.75, 0.75)) == pytest.approx(1 / 7)


def test_greedy_match_is_one_to_one_highest_iou_first() -> None:
    gt = [(0.0, 0.0, 0.4, 0.4), (0.05, 0.05, 0.45, 0.45)]
    pred = [(0.05, 0.05, 0.45, 0.45)]  # overlaps both GT boxes, exactly equals the 2nd
    matches = greedy_match(gt, pred, 0.5)
    assert [(g, p) for g, p, _ in matches] == [(1, 0)]
    assert matches[0][2] == pytest.approx(1.0)
    assert greedy_match(gt, pred, 0.5) == greedy_match(gt, pred, 0.5)
    two = greedy_match(gt, [pred[0], gt[0]], 0.5)
    assert sorted((g, p) for g, p, _ in two) == [(0, 1), (1, 0)]
    assert greedy_match(gt, [(0.9, 0.9, 1.0, 1.0)], 0.5) == []


def test_region_records_pending_item_falls_back_to_the_item_region_status() -> None:
    """A box-less item (still pending, or a terminal box-less status) has
    no box to read at all -- the one case where ``region_records`` reads
    the item-level ``region_status``."""
    recs = region_records(_record('c', RegionStatus.PENDING_DETECTION.value))
    assert len(recs) == 1
    assert (recs[0].status, recs[0].detector, recs[0].box) == (
        RegionStatus.PENDING_DETECTION.value,
        NO_DETECTOR,
        None,
    )


@pytest.mark.parametrize(
    ('reason', 'expected'),
    [
        ('sanity_reject:degenerate_zero_size', RegionStatus.DETECTION_FAILED.value),
        ('verifier_rejected', RegionStatus.VERIFY_REJECTED.value),
        (None, RegionStatus.VERIFY_REJECTED.value),
    ],
)
def test_a_sanity_rejected_box_is_scored_as_detection_failed(
    reason: str | None, expected: str
) -> None:
    """A box a sanity gate rejected is an item-level `detection_failed`,
    not a verifier `verify_rejected` -- the two failures are different."""
    (rec,) = region_records(
        _record('c', None, (_box((0.1, 0.1, 0.2, 0.2), 'rejected', rejection_reason=reason),))
    )
    assert rec.status == expected


def test_region_records_reads_the_boxes_detector_score_and_status() -> None:
    recs = region_records(
        _record('c', None, (_box((0.1, 0.1, 0.2, 0.2), detector='d', score=0.7),))
    )
    assert len(recs) == 1
    assert (recs[0].status, recs[0].detector, recs[0].score) == (
        RegionStatus.DETECTED.value,
        'd',
        0.7,
    )
    assert recs[0].box == pytest.approx((0.1, 0.1, 0.2, 0.2))


def test_region_records_maps_every_box_state_to_its_status() -> None:
    boxes = (
        _box((0, 0, 0.1, 0.1), 'accepted'),
        _box((0.1, 0.1, 0.2, 0.2), 'rejected'),
        _box((0.2, 0.2, 0.3, 0.3), 'false_positive'),
        _box((0.3, 0.3, 0.4, 0.4), 'proposed'),
    )
    recs = region_records(_record('c', None, boxes))
    assert [r.status for r in recs] == [
        RegionStatus.DETECTED.value,
        RegionStatus.VERIFY_REJECTED.value,
        RegionStatus.FALSE_POSITIVE.value,
        RegionStatus.PENDING_VERIFICATION.value,
    ]


# =============================================================================
# End-to-end scoring over the fake index
# =============================================================================

GT_A1 = (0.10, 0.10, 0.20, 0.20)
GT_A2 = (0.60, 0.60, 0.70, 0.70)
GT_B = (0.40, 0.40, 0.50, 0.50)
GT_E = (0.30, 0.30, 0.40, 0.40)
GT_F = (0.20, 0.20, 0.30, 0.30)
GT_H = (0.50, 0.50, 0.75, 0.75)


# Item-level human/machine status -> the box `state` a box-list write would
# leave for that status (mirrors `RegionStatus.DETECTED` -> `accepted`,
# `VERIFY_REJECTED` -> `rejected` in the real worker; FALSE_POSITIVE shares
# its literal string with its box state already).
_STATUS_TO_BOX_STATE: dict[str, str] = {
    RegionStatus.DETECTED.value: 'accepted',
    RegionStatus.VERIFY_REJECTED.value: 'rejected',
    RegionStatus.FALSE_POSITIVE.value: RegionStatus.FALSE_POSITIVE.value,
}


def _item(
    crop_id: str, image_id: str, status: str | None, box: Any = None, **extra: Any
) -> tuple[str, ItemRecord]:
    """One item on frame ``image_id``; the box is source-frame, as every writer stores it."""
    detector = extra.pop('detector', 'det_a')
    score = extra.pop('score', 0.9)
    boxes: tuple[BoxRecord, ...] = ()
    if box is not None:
        state = _STATUS_TO_BOX_STATE.get(status, 'accepted') if status else 'accepted'
        boxes = (_box(box, state, detector=detector, score=score),)
    return image_id, _record(crop_id, status, boxes)


class FakeRegionSource:
    """The reader of the evaluator: frames by id or by path, their items served as the database
    source serves them (every item of a frame, in the order they were added)."""

    def __init__(self, paths: dict[str, str], items: list[tuple[str, ItemRecord]]) -> None:
        self.paths = paths
        self.items = items

    async def regions_for(self, cohort: list[CohortImage]) -> dict[str, list[RegionRecord]]:
        by_path = {path: name for name, path in self.paths.items()}
        for c in cohort:
            if not c.image_id:
                c.image_id = by_path.get(c.server_path)
        out: dict[str, list[RegionRecord]] = {}
        for image, record in self.items:
            out.setdefault(image, []).extend(region_records(record))
        return out

    def set_status(self, crop_id: str, status: str) -> None:
        self.items = [
            (img, dataclasses.replace(r, state=dataclasses.replace(r.state, region_status=status)))
            if r.crop_id == _crop(crop_id)
            else (img, r)
            for img, r in self.items
        ]


def _fake() -> FakeRegionSource:
    paths = {iid: f'/srv/{iid}.jpg' for iid in ('A', 'B', 'C', 'D', 'E', 'F', 'H', 'I', 'orig')}
    return FakeRegionSource(
        paths,
        [
            _item('a1', 'A', DET, (0.11, 0.10, 0.21, 0.20)),
            _item('a2', 'A', RegionStatus.VERIFY_REJECTED.value, GT_A2),
            _item('a3', 'A', None),  # never queued for region detection
            _item('b1', 'B', DET, (0.44, 0.44, 0.54, 0.54), detector='det_b'),
            _item('c1', 'C', DET, (0.1, 0.1, 0.2, 0.2), score=0.8),
            _item('c2', 'C', DET, (0.1, 0.1, 0.2, 0.205), score=0.6),  # same region, 2nd item
            _item('d1', 'D', RegionStatus.NO_REGION_VISIBLE.value),
            _item('f1', 'F', RegionStatus.PENDING_DETECTION.value),
            _item('f2', 'F', DET, GT_F),
            _item('h1', 'H', DET, GT_H),
            _item('i1', 'I', RegionStatus.PENDING_DETECTION.value),
            _item('o1', 'orig', DET, (0.7, 0.7, 0.8, 0.8)),
        ],
    )


def _cohort() -> list[CohortImage]:
    def c(name: str, gt: list, split: str = 'test', image_id: str | None = None) -> CohortImage:
        return CohortImage(
            key=f'/local/{name}.jpg',
            server_path=f'/srv/{name}.jpg',
            gt=list(gt),
            split=split,
            image_id=image_id,
        )

    return [
        c('A', [GT_A1, GT_A2]),
        c('B', [GT_B]),
        c('C', []),  # background, with a false positive (two items, one region)
        c('D', []),  # clean background
        c('E', [GT_E]),  # ingested, but no items on it
        c('F', [GT_F]),  # still pending
        c('G', [GT_E]),  # never ingested
        c('H', [GT_H], split='val'),
        c('I', []),
        # A content duplicate ingested under another path: joined by image_id.
        c('dup', [(0.7, 0.7, 0.8, 0.8)], split='val', image_id='orig'),
    ]


async def _run(fake: FakeRegionSource | None = None, **kw: Any):
    return await run_eval(fake or _fake(), _cohort(), **kw)


@pytest.mark.asyncio
async def test_metrics_backgrounds_pending_and_frames() -> None:
    res = await _run()
    t = res.summary['total']

    assert (t['images'], t['positives'], t['backgrounds']) == (10, 7, 3)
    assert t['not_ingested'] == 1  # G
    assert (t['pending_images'], t['pending_gt_boxes']) == (2, 1)  # F + I
    assert (t['no_item_images'], t['no_item_gt_boxes']) == (1, 1)  # E
    # Evaluated: A(2) B(1) C(0) D(0) E(1) H(1) dup(1)
    assert (t['evaluated_images'], t['evaluated_gt_boxes']) == (7, 6)
    # a1, b1, c1 (c2 merged), h1, o1
    assert (t['predictions'], t['duplicates_merged']) == (5, 1)
    assert t['tp'] == 3  # a1, h1, o1 via image_id
    assert t['recall'] == pytest.approx(0.5)
    assert t['precision'] == pytest.approx(0.6)
    assert t['f1'] == pytest.approx(round(2 * 0.5 * 0.6 / 1.1, 4))
    assert t['recall_at_0.5'] == t['recall']
    assert t['false_positives'] == 2  # b1 (IoU too low), c1 (background)
    assert (t['evaluated_backgrounds'], t['backgrounds_with_detection']) == (2, 1)
    assert t['background_fp_regions'] == 1
    assert t['by_detector']['det_b'] == {'predictions': 1, 'tp': 0, 'fp': 1, 'precision': 0.0}
    assert t['by_detector']['det_a']['tp'] == 3

    assert res.summary['splits']['val']['tp'] == 2
    assert res.summary['splits']['test']['not_ingested'] == 1

    by_status = res.summary['by_status']
    assert by_status['(none)']['items'] == 1
    assert by_status[RegionStatus.PENDING_DETECTION.value]['items'] == 2
    assert by_status[DET] == {'items': 7, 'with_box': 7}
    assert res.summary['missed_but_boxed_by_status'] == {RegionStatus.VERIFY_REJECTED.value: 1}
    assert res.summary['miss_reasons'] == {
        'low_iou': 1,
        'no_items': 1,
        f'status:{RegionStatus.VERIFY_REJECTED.value}': 1,
    }
    assert res.summary['wait_timed_out'] is False

    # Worst first; the pending frame's GT box is not listed as a miss.
    assert [m['best_iou'] for m in res.misses] == sorted(m['best_iou'] for m in res.misses)
    assert res.misses[-1]['reason'] == 'low_iou'
    assert '/local/F.jpg' not in {m['image'] for m in res.misses}
    low = next(m for m in res.misses if m['reason'] == 'low_iou')
    assert low['best_iou'] == pytest.approx(iou(GT_B, (0.44, 0.44, 0.54, 0.54)), abs=1e-4)
    assert {fp['crop_id'] for fp in res.false_positives} == {_wire('b1'), _wire('c1')}
    assert next(fp for fp in res.false_positives if fp['crop_id'] == _wire('c1'))['background']


@pytest.mark.asyncio
async def test_iou_threshold_and_accepted_statuses_are_configurable() -> None:
    loose = await _run(iou_threshold=0.1)
    assert loose.summary['total']['tp'] == 4  # b1 now matches
    assert loose.summary['total']['recall_at_0.5'] == pytest.approx(0.5)

    wide = await _run(accepted=[DET, RegionStatus.VERIFY_REJECTED.value])
    assert wide.summary['total']['tp'] == 4  # a2's rejected box now counts
    assert wide.summary['missed_but_boxed_by_status'] == {}


@pytest.mark.asyncio
async def test_dedup_can_be_disabled() -> None:
    res = await _run(dedup_iou=0.0)
    t = res.summary['total']
    assert (t['duplicates_merged'], t['background_fp_regions']) == (0, 2)


@pytest.mark.asyncio
async def test_wait_pending_polls_until_drained() -> None:
    fake = _fake()
    sleeps: list[float] = []

    async def _sleep(s: float) -> None:
        sleeps.append(s)
        fake.set_status('f1', RegionStatus.NO_REGION_BOX.value)
        fake.set_status('i1', RegionStatus.NO_REGION_VISIBLE.value)

    res = await _run(fake, wait_pending_s=100, poll_interval_s=5, sleep=_sleep)
    assert sleeps == [5]
    t = res.summary['total']
    assert t['pending_images'] == 0
    assert t['tp'] == 4  # F's detected region now scored
    assert res.summary['wait_timed_out'] is False


@pytest.mark.asyncio
async def test_wait_pending_times_out_with_pending_reported() -> None:
    now = [0.0]

    async def _sleep(s: float) -> None:
        now[0] += s

    res = await _run(wait_pending_s=12, poll_interval_s=5, sleep=_sleep, clock=lambda: now[0])
    assert now[0] == pytest.approx(12)
    assert res.summary['total']['pending_images'] == 2
    assert res.summary['wait_timed_out'] is True


def test_evaluate_all_backgrounds_has_no_recall() -> None:
    res = evaluate([CohortImage(key='k', server_path='k', gt=[], image_id='x')], {})
    t = res.summary['total']
    assert (t['recall'], t['precision'], t['f1']) == (None, None, None)
    assert t['no_item_images'] == 1


# =============================================================================
# CLI
# =============================================================================


@pytest.fixture
def database_default_project(pg_registry: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``default`` project row the CLI binds through the real registry (the suite-wide stub
    holds an env-derived record with no database id, which the record reader needs). The tests
    that use it are ``unbound``: the CLI binds the project itself."""
    import asyncio

    from src.services.projects import script_binding
    from src.services.projects.bootstrap import bootstrap_default_project
    from src.services.projects.registry import ProjectRegistry

    asyncio.run(bootstrap_default_project())

    async def load() -> ProjectRegistry:
        registry = ProjectRegistry()
        await registry.refresh_strict()
        return registry

    monkeypatch.setattr(script_binding, 'load_registry', load)


def _cli():
    from scripts.curation import eval_regions_vs_gt

    return eval_regions_vs_gt


def _dataset(root: Path) -> Path:
    def _w(name: str, label: str | None) -> None:
        img = root / 'images' / 'test' / f'{name}.jpg'
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b'x')
        if label is not None:
            lbl = root / 'labels' / 'test' / f'{name}.txt'
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text(label)

    _w('hit', '0 0.15 0.15 0.1 0.1\n')
    _w('bg', '')
    _w('nolabel', None)
    data = root / 'data.yaml'
    data.write_text('test: images/test\nnc: 1\nnames: {0: region}\n')
    return data


def _cli_fake(root: Path) -> FakeRegionSource:
    srv = '/server/ds/images/test'
    return FakeRegionSource(
        {'h': f'{srv}/hit.jpg', 'b': f'{srv}/bg.jpg'},
        [
            _item('x1', 'h', DET, (0.1, 0.1, 0.2, 0.2)),
            _item('x2', 'b', DET, (0.5, 0.5, 0.6, 0.6)),
        ],
    )


def _run_cli(monkeypatch, fake: FakeRegionSource, argv: list[str]) -> int:
    mod = _cli()
    monkeypatch.setenv('OP_API_KEY', 'op_abcdefgh_' + 'c3' * 32)
    monkeypatch.setattr(mod, 'DbRegionSource', lambda _session, _project: fake)
    return mod.main(argv)


def _dataset_with_duplicated_split_dir(root: Path) -> Path:
    """A data.yaml where train: and val: both point at images/validation --
    the bug shape (originally produced by
    scripts/datasets/fetch_openimages_plates.py)."""
    img = root / 'images' / 'validation' / 'a.jpg'
    img.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(b'x')
    lbl = root / 'labels' / 'validation' / 'a.txt'
    lbl.parent.mkdir(parents=True, exist_ok=True)
    lbl.write_text('0 0.15 0.15 0.1 0.1\n')
    data = root / 'data.yaml'
    data.write_text('train: images/validation\nval: images/validation\nnc: 1\nnames: {0: region}\n')
    return data


def test_build_cohort_deduplicates_when_a_yaml_lists_the_same_dir_twice(
    tmp_path: Path,
) -> None:
    """``train:`` and ``val:`` both resolving to images/validation must not
    make build_cohort() count and score the same image twice."""
    mod = _cli()
    data = _dataset_with_duplicated_split_dir(tmp_path / 'ds')
    args = argparse.Namespace(
        state_dir=None,
        image_list=None,
        dataset=data,
        splits=None,
        path_map=None,
        gt_class=None,
    )
    cohort = mod.build_cohort(args)
    assert len(cohort) == 1
    assert {c.split for c in cohort} == {'train'}  # first occurrence wins


@pytest.mark.db
@pytest.mark.unbound
@pytest.mark.usefixtures('database_default_project')
def test_cli_dataset_cohort_with_path_map(monkeypatch, tmp_path: Path, capsys) -> None:
    data = _dataset(tmp_path / 'ds')
    out = tmp_path / 'out'
    argv = [
        '--dataset',
        str(data),
        '--path-map',
        f'{tmp_path / "ds"}=/server/ds',
        '--out-dir',
        str(out),
    ]
    assert _run_cli(monkeypatch, _cli_fake(tmp_path), argv) == 0
    summary = json.loads((out / 'summary.json').read_text())
    t = summary['total']
    assert (t['images'], t['not_ingested'], t['tp'], t['background_fp_regions']) == (3, 1, 1, 1)
    assert t['recall'] == 1.0
    fps = [json.loads(ln) for ln in (out / 'false_positives.jsonl').read_text().splitlines()]
    assert [fp['crop_id'] for fp in fps] == [_wire('x2')]
    assert (out / 'misses.jsonl').read_text() == ''
    printed = capsys.readouterr().out
    assert 'R@0.5' in printed
    assert 'det_a' in printed


@pytest.mark.db
@pytest.mark.unbound
@pytest.mark.usefixtures('database_default_project')
def test_cli_state_dir_cohort_uses_recorded_ids(monkeypatch, tmp_path: Path) -> None:
    data = _dataset(tmp_path / 'ds')
    state = tmp_path / 'state'
    (state / 'ingested').mkdir(parents=True)
    img = tmp_path / 'ds' / 'images' / 'test' / 'hit.jpg'
    (state / 'ingested' / 'test.jsonl').write_text(
        json.dumps({'image': str(img), 'server_path': '/elsewhere/hit.jpg', 'image_id': 'h'}) + '\n'
    )
    out = tmp_path / 'out'
    argv = ['--dataset', str(data), '--state-dir', str(state), '--out-dir', str(out)]
    assert _run_cli(monkeypatch, _cli_fake(tmp_path), argv) == 0
    t = json.loads((out / 'summary.json').read_text())['total']
    assert (t['images'], t['tp'], t['predictions']) == (1, 1, 1)

    assert _run_cli(monkeypatch, _cli_fake(tmp_path), [*argv, '--splits', 'train']) == 1


# =============================================================================
# --import-id cohort
# =============================================================================

SERVER = '/server/ds/images/test'


def _entries() -> list[dict[str, Any]]:
    ok = {'status': 'ok', 'split': 'test'}
    return [
        {
            **ok,
            'rel_path': 'images/test/hit.jpg',
            'image_id': 'h',
            'image_path': f'{SERVER}/hit.jpg',
        },
        {**ok, 'rel_path': 'images/test/bg.jpg', 'image_id': 'b', 'image_path': f'{SERVER}/bg.jpg'},
        # an entry the import failed on, and one that never got an image: neither is scored
        {
            'status': 'failed',
            'split': 'test',
            'rel_path': 'images/test/nolabel.jpg',
            'image_id': None,
        },
        {**ok, 'rel_path': 'images/test/gone.jpg', 'image_id': None},
    ]


@pytest.mark.db
@pytest.mark.unbound
@pytest.mark.usefixtures('database_default_project')
def test_import_cohort_scores_exactly_the_imported_frames(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    mod = _cli()
    data = _dataset(tmp_path / 'ds')
    seen: dict[str, Any] = {}

    def fake_fetch(api, project, import_id, splits, headers):
        seen.update(api=api, project=project, import_id=import_id, splits=splits, headers=headers)
        return _entries()

    monkeypatch.setattr(mod, 'fetch_import_entries', fake_fetch)
    out = tmp_path / 'out'
    argv = [
        '--dataset', str(data), '--import-id', 'imp_1', '--splits', 'test',
        '--api', 'http://api.test', '--allow-insecure-http', '--out-dir', str(out),
    ]  # fmt: skip
    assert _run_cli(monkeypatch, _cli_fake(tmp_path), argv) == 0
    assert seen == {
        'api': 'http://api.test',
        'project': 'default',
        'import_id': 'imp_1',
        'splits': ['test'],
        'headers': {'Authorization': 'Bearer op_abcdefgh_' + 'c3' * 32},
    }
    t = json.loads((out / 'summary.json').read_text())['total']
    # 2 written frames (the failed and the image-less entries are not frames)
    assert (t['images'], t['not_ingested'], t['tp'], t['background_fp_regions']) == (2, 0, 1, 1)
    assert t['recall'] == 1.0


@pytest.mark.parametrize('rel_path', ['../outside/frame.jpg', '/etc/passwd'])
def test_an_import_entry_outside_the_dataset_root_is_refused(tmp_path: Path, rel_path: str) -> None:
    mod = _cli()
    data = _dataset(tmp_path / 'ds')
    entry = {'status': 'written', 'split': 'test', 'image_id': 'x', 'rel_path': rel_path}
    with pytest.raises(mod.DatasetError, match='outside the dataset'):
        mod.cohort_from_import(
            [entry], data.parent if data.is_file() else data, path_map=None, class_ids=None
        )


@pytest.mark.db
@pytest.mark.unbound
@pytest.mark.usefixtures('database_default_project')
def test_import_cohort_with_nothing_written_is_a_clear_error(monkeypatch, tmp_path: Path) -> None:
    mod = _cli()
    data = _dataset(tmp_path / 'ds')
    monkeypatch.setattr(mod, 'fetch_import_entries', lambda *_a, **_k: [{'status': 'failed'}])
    argv = ['--dataset', str(data), '--import-id', 'imp_1', '--out-dir', str(tmp_path / 'o')]
    assert _run_cli(monkeypatch, _cli_fake(tmp_path), argv) == 1


def test_fetch_import_entries_pages_and_filters_by_split(monkeypatch) -> None:
    mod = _cli()
    calls: list[dict[str, Any]] = []

    class _Resp:
        status_code = 200

        def __init__(self, body: dict[str, Any]) -> None:
            self._body = body

        def json(self) -> dict[str, Any]:
            return self._body

    def fake_get(url, params, headers, timeout):
        calls.append({'url': url, **params, 'headers': headers})
        page = 2 if 'cursor' in params else 1
        more = params['split'] == 'train' and page == 1
        return _Resp(
            {
                'items': [{'rel_path': f'{params["split"]}{page}'}],
                'total': 501 if params['split'] == 'train' else 1,
                'next_cursor': 'c2' if more else None,
            }
        )

    import requests

    monkeypatch.setattr(requests, 'get', fake_get)
    rows = mod.fetch_import_entries(
        'http://api.test/', 'p', 'imp_1', ['train', 'test'], {'Authorization': 'Bearer k'}
    )
    assert [r['rel_path'] for r in rows] == ['train1', 'train2', 'test1']
    assert calls[0]['url'] == 'http://api.test/curation/projects/p/datasets/imports/imp_1/entries'
    assert ['cursor' in c for c in calls] == [False, True, False]
    assert {c['headers']['Authorization'] for c in calls} == {'Bearer k'}


def test_the_cohort_discovery_reads_a_dataset_through_the_importer(tmp_path: Path) -> None:
    mod = _cli()
    data = _dataset(tmp_path / 'ds')
    found = mod.discover(data)
    assert {split: sorted(p.name for p in images) for split, images in found.items()} == {
        'test': ['bg.jpg', 'hit.jpg', 'nolabel.jpg']
    }
    assert mod.label_path_for(found['test'][0]).parent.name == 'test'
    assert mod.label_path_for(found['test'][0]).parent.parent.name == 'labels'


def test_a_dataset_without_class_names_is_refused_by_the_cohort_discovery(tmp_path: Path) -> None:
    mod = _cli()
    (tmp_path / 'ds' / 'images' / 'test').mkdir(parents=True)
    with pytest.raises(mod.DatasetError):
        mod.discover(tmp_path / 'ds')
