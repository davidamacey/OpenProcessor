"""``GET /quality/readiness``: each check on seeded facts, the coverage count over a fake that
evaluates the queries, the links, and that Train's preflight and the checklist share their rows."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.db.repos.dataset_exports import ExportRecord
from src.db.repos.export_counts import ClassCoverageCounts
from src.schemas.curation.quality import ClassCoverage
from src.services.curation import dataset_readiness as dr
from src.services.curation.dataset_readiness import ReadinessFacts, build_readiness
from src.services.curation.dataset_thresholds import (
    HARD_MIN_CROPS_PER_CLASS,
    MIN_PHOTOS_PER_CLASS,
    MIN_TEST_CROPS_PER_CLASS,
    WARN_MIN_CROPS_PER_CLASS,
)
from src.services.curation.review_tabs import QUEUES


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


GOOD_AUDIT = {
    'audited': 300,
    'pending': 0,
    'detector': [
        {
            'name': 'car',
            'n': 200,
            'correct': 190,
            'precision': 0.95,
            'ci_low': 0.91,
            'ci_high': 0.97,
            'insufficient_sample': False,
        }
    ],
}


def _row(
    name: str,
    validated: int,
    test: int,
    machine: int = 0,
    detector: int = 0,
    photos: int | None = None,
) -> ClassCoverage:
    """``photos`` defaults to one photo per checked object."""
    return ClassCoverage(
        class_name=name,
        validated=validated,
        machine_only=machine,
        detector_only=detector,
        test=test,
        photos=validated if photos is None else photos,
    )


def _facts(**over: Any) -> ReadinessFacts:
    coverage = [
        _row('car', WARN_MIN_CROPS_PER_CLASS, MIN_TEST_CROPS_PER_CLASS),
        _row('person', WARN_MIN_CROPS_PER_CLASS + 7, MIN_TEST_CROPS_PER_CLASS + 3),
    ]
    base: dict[str, Any] = {
        'coverage': coverage,
        'class_ids': {'car': 1, 'person': 2},
        'holdout_items': 20,
        'audit': GOOD_AUDIT,
        'near_dup_stale': [],
        'unlabeled_on_exportable': 0,
        'unlabeled_capped': False,
        'export': ('ok', 'export was built from the current items index'),
    }
    merged = {**base, **over}
    if 'exportable' not in over:
        merged['exportable'] = {
            merged['class_ids'][c.class_name]: c.validated for c in merged['coverage']
        }
    return ReadinessFacts(**merged)


def _check(readiness: Any, check_id: str) -> Any:
    return next(c for c in readiness.checks if c.id == check_id)


def test_a_dataset_with_nothing_to_do_is_ready() -> None:
    readiness = build_readiness(_facts())
    assert readiness.verdict == 'ready'
    assert [c.severity for c in readiness.checks] == ['ok'] * 8
    assert [c.id for c in readiness.checks] == [
        'class_balance',
        'export_class_split_coverage',
        'test_holdout',
        'machine_labels',
        'accuracy_audit',
        'near_duplicates',
        'unlabeled_objects',
        'export_current',
    ]
    assert all(c.link is None for c in readiness.checks)
    assert all(c.label for c in readiness.checks)


def test_a_project_with_no_classes_is_not_told_its_classes_are_fine() -> None:
    readiness = build_readiness(_facts(coverage=[], class_ids={}))
    for check_id in ('class_balance', 'test_holdout'):
        check = _check(readiness, check_id)
        assert check.severity != 'ok', check_id
    balance = _check(readiness, 'class_balance')
    assert balance.severity == 'warn'
    assert 'No classes yet' in balance.message
    assert 'All 0' not in balance.message
    assert balance.link is not None
    assert balance.link.section == 'classes'


def test_a_class_on_one_photo_cannot_be_split_into_training_and_validation() -> None:
    """21 checked crops that sit on 1 photo (the way a class ended with train 4, val 0): the count
    of crops says enough, the photos say the export cannot give it both splits."""
    coverage = [_row('signal_light', 21, 0, photos=1), _row('car', 600, 9, photos=300)]
    readiness = build_readiness(_facts(coverage=coverage, class_ids={'signal_light': 1, 'car': 2}))
    check = _check(readiness, 'export_class_split_coverage')
    assert check.severity == 'block'
    assert readiness.verdict == 'blocked'
    assert [(r.class_name, r.count) for r in check.classes] == [('signal_light', 1)]
    assert check.count == 1
    assert 'signal light' in check.message.lower()
    assert str(MIN_PHOTOS_PER_CLASS) in check.message
    assert check.link is not None
    assert (check.link.section, check.link.label) == ('workspace', 'Label more objects')
    assert readiness.min_photos_per_class == MIN_PHOTOS_PER_CLASS
    assert _check(readiness, 'class_balance').severity != 'block'  # the crop count alone passes


def test_the_split_coverage_names_the_worst_classes_first_and_skips_classes_with_no_objects() -> (
    None
):
    coverage = [
        _row('car', 30, 0, photos=1),
        _row('bus', 30, 0, photos=0),
        _row('truck', 0, 0, photos=0),
        _row('van', 30, 0, photos=MIN_PHOTOS_PER_CLASS),
    ]
    ids = {'car': 1, 'bus': 2, 'truck': 3, 'van': 4}
    check = _check(
        build_readiness(_facts(coverage=coverage, class_ids=ids)), 'export_class_split_coverage'
    )
    assert [(r.class_name, r.count) for r in check.classes] == [('bus', 0), ('car', 1)]


def test_a_project_with_no_classes_is_not_told_its_split_coverage_is_fine() -> None:
    check = _check(
        build_readiness(_facts(coverage=[], class_ids={})), 'export_class_split_coverage'
    )
    assert check.severity == 'warn'
    assert 'No classes yet' in check.message


def test_a_project_with_no_checked_object_is_not_told_its_split_coverage_is_fine() -> None:
    coverage = [_row('car', 0, 0, machine=4)]
    check = _check(
        build_readiness(_facts(coverage=coverage, class_ids={'car': 1})),
        'export_class_split_coverage',
    )
    assert check.severity == 'warn'


def test_every_link_names_the_act_it_leads_to() -> None:
    facts = _facts(
        coverage=[_row('car', 3, 0, machine=2)],
        class_ids={'car': 1},
        holdout_items=0,
        near_dup_stale=['image:no_run'],
        unlabeled_on_exportable=4,
        export=None,
        audit={'audited': 0, 'pending': 0, 'detector': []},
    )
    readiness = build_readiness(facts)
    acts = {c.id: c.link.label for c in readiness.checks if c.link is not None}
    assert acts == {
        'class_balance': 'Label more objects',
        'test_holdout': 'Freeze the test set',
        'machine_labels': 'Check machine labels',
        'accuracy_audit': 'Draw an audit sample',
        'near_duplicates': 'Build duplicate groups',
        'unlabeled_objects': 'Label the objects',
        'export_current': 'Export the dataset',
    }
    assert all(label and not label.startswith('Open') for label in acts.values())


def test_a_class_under_the_hard_floor_blocks_and_is_named() -> None:
    coverage = [_row('car', HARD_MIN_CROPS_PER_CLASS - 1, 9), _row('bus', 2, 9)]
    readiness = build_readiness(_facts(coverage=coverage, class_ids={'car': 1, 'bus': 3}))
    check = _check(readiness, 'class_balance')
    assert (check.severity, check.label) == ('block', 'Class balance')
    assert {r.class_name for r in check.classes} == {'car', 'bus'}
    assert readiness.verdict == 'blocked'
    assert check.link is not None


def test_the_class_balance_counts_what_the_export_writes_not_the_validated_total() -> None:
    """A validated item a person dismissed is in the summary's count and not in the export."""
    coverage = [_row('car', 5_000, 9)]
    readiness = build_readiness(
        _facts(
            coverage=coverage, class_ids={'car': 1}, exportable={1: HARD_MIN_CROPS_PER_CLASS - 1}
        )
    )
    check = _check(readiness, 'class_balance')
    assert check.severity == 'block'
    assert [(r.class_name, r.count) for r in check.classes] == [
        ('car', HARD_MIN_CROPS_PER_CLASS - 1)
    ]


def test_a_class_is_named_by_its_words_in_the_sentence_and_by_its_id_in_the_row() -> None:
    coverage = [_row('dining_table', 5, 9)]
    check = _check(
        build_readiness(_facts(coverage=coverage, class_ids={'dining_table': 1})), 'class_balance'
    )
    assert 'Dining table (5)' in check.message
    assert 'dining_table' not in check.message
    assert [(r.class_name, r.display_name) for r in check.classes] == [
        ('dining_table', 'Dining table')
    ]


def test_a_class_between_the_floors_only_warns() -> None:
    coverage = [_row('car', HARD_MIN_CROPS_PER_CLASS, 9)]
    readiness = build_readiness(_facts(coverage=coverage, class_ids={'car': 1}))
    assert _check(readiness, 'class_balance').severity == 'warn'
    assert readiness.verdict == 'warn'


def test_the_checklist_and_train_preflight_judge_a_class_the_same_way() -> None:
    from src.services.training.preflight_checks import class_balance_check

    counts = {1: HARD_MIN_CROPS_PER_CLASS - 1, 2: WARN_MIN_CROPS_PER_CLASS}
    names = dr._Names({1: 'car', 2: 'person'})
    preflight = class_balance_check([1, 2], counts, names)
    coverage = [_row('car', counts[1], 9), _row('person', counts[2], 9)]
    ours = _check(build_readiness(_facts(coverage=coverage)), 'class_balance')
    assert (ours.severity, ours.message) == (preflight.severity, preflight.message)


def test_an_unfrozen_test_set_blocks() -> None:
    check = _check(build_readiness(_facts(holdout_items=0)), 'test_holdout')
    assert (check.severity, check.count) == ('block', 0)
    assert check.link is not None
    assert check.link.section == 'export'


def test_a_class_with_no_test_examples_blocks_and_a_thin_one_warns() -> None:
    zero = _facts(coverage=[_row('car', 999, 0), _row('person', 999, 9)])
    assert _check(build_readiness(zero), 'test_holdout').severity == 'block'
    thin = _facts(coverage=[_row('car', 999, MIN_TEST_CROPS_PER_CLASS - 1), _row('person', 999, 9)])
    assert _check(build_readiness(thin), 'test_holdout').severity == 'warn'


def test_machine_labels_are_counted_per_class_worst_first() -> None:
    coverage = [
        _row('dining_table', 999, 9, machine=10, detector=402),
        _row('person', 999, 9, detector=380),
        _row('bus', 999, 9),
    ]
    readiness = build_readiness(
        _facts(coverage=coverage, class_ids={'dining_table': 1, 'person': 2, 'bus': 3})
    )
    check = _check(readiness, 'machine_labels')
    assert (check.severity, check.count) == ('warn', 792)
    assert [(r.class_name, r.display_name, r.count) for r in check.classes] == [
        ('dining_table', 'Dining table', 412),
        ('person', 'Person', 380),
    ]
    assert check.message.startswith(
        '792 machine labels are not checked (Dining table 412, Person 380)'
    )
    assert 'dining_table' not in check.message
    assert 'Use the link to check them' in check.message


@pytest.mark.parametrize(
    ('audit', 'severity', 'count'),
    [
        ({'audited': 0, 'pending': 0, 'detector': []}, 'warn', 0),
        ({**GOOD_AUDIT, 'audited': 112, 'pending': 188}, 'warn', 188),
        (GOOD_AUDIT, 'ok', 300),
    ],
    ids=['none_yet', 'pending', 'done'],
)
def test_the_audit_check_says_none_pending_or_done(
    audit: dict[str, Any], severity: str, count: int
) -> None:
    check = _check(build_readiness(_facts(audit=audit)), 'accuracy_audit')
    assert (check.severity, check.count) == (severity, count)


def test_the_audit_check_serves_each_classs_precision_with_its_interval() -> None:
    (row,) = _check(build_readiness(_facts()), 'accuracy_audit').classes
    assert (row.class_name, row.count, row.precision, row.ci_low, row.ci_high) == (
        'car',
        200,
        0.95,
        0.91,
        0.97,
    )


def test_stale_near_duplicate_groups_warn_and_current_ones_do_not() -> None:
    stale = _check(build_readiness(_facts(near_dup_stale=['image: pending'])), 'near_duplicates')
    assert (stale.severity, stale.count) == ('warn', 1)
    assert 'image: pending' in stale.message
    assert _check(build_readiness(_facts()), 'near_duplicates').severity == 'ok'


def test_stale_phrases_say_each_reason_once_for_every_level_it_holds() -> None:
    both = dr.stale_phrases([('image', ['no_run']), ('item', ['no_run'])])
    assert both == ['the photo and object groups have never been built']
    mixed = dr.stale_phrases([('image', ['pending']), ('item', ['no_run', 'pending'])])
    assert mixed == [
        'the photo and object groups have items not grouped yet',
        'the object groups have never been built',
    ]
    assert dr.stale_phrases([('image', []), ('item', [])]) == []


@pytest.mark.parametrize(('n', 'severity'), [(0, 'ok'), (31, 'warn')])
def test_unlabelled_objects_on_exportable_photos(n: int, severity: str) -> None:
    check = _check(build_readiness(_facts(unlabeled_on_exportable=n)), 'unlabeled_objects')
    assert (check.severity, check.count, check.count_capped) == (severity, n, False)


def test_a_capped_unlabelled_count_is_served_as_its_lower_bound() -> None:
    check = _check(
        build_readiness(_facts(unlabeled_on_exportable=10_000, unlabeled_capped=True)),
        'unlabeled_objects',
    )
    assert (check.severity, check.count, check.count_capped) == ('warn', 10_000, True)
    assert check.message.startswith('At least 10,000 ')


def test_the_export_check_says_none_stale_or_current() -> None:
    assert _check(build_readiness(_facts(export=None)), 'export_current').severity == 'warn'
    stale = _check(
        build_readiness(_facts(export=('block', 'built from a previous index'))), 'export_current'
    )
    assert (stale.severity, stale.message) == ('block', 'built from a previous index')
    unknown = _check(
        build_readiness(_facts(export=('unknown', 'could not read'))), 'export_current'
    )
    assert unknown.severity == 'warn'
    assert _check(build_readiness(_facts()), 'export_current').label == 'Latest export'


EXPORT_RECORD_ID = '01930000-0000-7000-8000-000000000001'
EXPORTED_AT = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


@asynccontextmanager
async def _no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


def _judge_export(
    monkeypatch: pytest.MonkeyPatch,
    *,
    manifest: dict[str, Any] | None,
    record: ExportRecord | None,
    changed: datetime | None,
) -> Any:
    monkeypatch.setattr(dr, 'project_tx', _no_tx)
    monkeypatch.setattr(dr, 'read_export_manifest_of', lambda _dir: manifest or None)
    monkeypatch.setattr(
        'src.services.curation.export.resolve_current_export_dir', lambda: 'exports/current'
    )
    monkeypatch.setattr(dr, 'get_export', AsyncMock(return_value=record))
    monkeypatch.setattr(dr, 'last_item_change', AsyncMock(return_value=changed))
    return dr._export_state(MagicMock(), uuid.uuid4())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('manifest', 'record', 'changed', 'severity', 'text'),
    [
        ({}, None, None, None, None),
        ({'image_count': 1}, None, None, 'unknown', 'no export record'),
        ({'dataset_export_id': EXPORT_RECORD_ID}, None, None, 'unknown', 'no export record'),
        (
            {'dataset_export_id': EXPORT_RECORD_ID},
            ExportRecord(kind='yolo', created_at=EXPORTED_AT),
            EXPORTED_AT - timedelta(minutes=1),
            'ok',
            'yolo export was made at 2026-11-20T12:00:00+00:00',
        ),
        (
            {'dataset_export_id': EXPORT_RECORD_ID},
            ExportRecord(kind='yolo', created_at=EXPORTED_AT),
            EXPORTED_AT + timedelta(minutes=1),
            'warn',
            'Items changed after the latest export',
        ),
    ],
)
async def test_the_latest_export_is_judged_from_its_dataset_exports_row(
    monkeypatch: pytest.MonkeyPatch,
    manifest: dict[str, Any],
    record: ExportRecord | None,
    changed: datetime | None,
    severity: str | None,
    text: str | None,
) -> None:
    state = await _judge_export(monkeypatch, manifest=manifest, record=record, changed=changed)
    if severity is None:
        assert state is None
        return
    assert state is not None
    assert state[0] == severity
    assert text in state[1]


def test_every_link_is_a_page_and_a_query_the_workspace_reads() -> None:
    worst = _facts(
        coverage=[_row('car', 1, 0, machine=5, detector=5)],
        class_ids={'car': 1},
        holdout_items=0,
        audit={'audited': 0, 'pending': 0, 'detector': []},
        near_dup_stale=['image: no_run'],
        unlabeled_on_exportable=4,
        export=None,
    )
    links = [c.link for c in build_readiness(worst).checks if c.link is not None]
    assert len(links) == 8
    views = {'gallery', 'clusters', 'detections', 'review', 'table', 'map', 'embedding'}
    for link in links:
        assert link.section in {'workspace', 'export', 'quality/audit', 'classes'}
        query = parse_qs(link.query or '', strict_parsing=bool(link.query))
        if link.section == 'workspace':
            assert set(query) <= {'view', 'queue', 'near_dup'}
            assert set(query.get('view', ['gallery'])) <= views
            assert set(query.get('queue', ['to_label'])) <= set(QUEUES)


# --- the coverage count and the route ----------------------------------------------------------


@dataclass
class _Entry:
    class_id: int
    class_name: str
    deprecated: bool = False
    group: str | None = None


def test_coverage_rows_name_each_active_class_with_zeros_for_one_without_items() -> None:
    counts = {
        1: ClassCoverageCounts(validated=2, unchecked=2, detector_only=1, test=1),
        2: ClassCoverageCounts(validated=0, unchecked=1, detector_only=1, test=0),
        9: ClassCoverageCounts(validated=5, unchecked=0, detector_only=0, test=0),
    }
    classes = cast('Any', [_Entry(1, 'car'), _Entry(2, 'person'), _Entry(3, 'truck')])
    rows, ids = dr.coverage_rows(counts, classes, {1: 2, 2: 0})
    assert ids == {'car': 1, 'person': 2, 'truck': 3}
    by_name = {r.class_name: r for r in rows}
    assert (
        by_name['car'].validated,
        by_name['car'].detector_only,
        by_name['car'].machine_only,
        by_name['car'].test,
    ) == (2, 1, 1, 1)
    assert [by_name[n].photos for n in ('car', 'person', 'truck')] == [2, 0, 0]
    assert (by_name['person'].validated, by_name['person'].detector_only) == (0, 1)
    assert by_name['truck'] == _row('truck', 0, 0)
    assert 'bus' not in by_name


def test_the_route_serves_the_checklist(monkeypatch: pytest.MonkeyPatch) -> None:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import _common, quality, router as curation_router

    async def facts(*_a: Any, **_kw: Any) -> ReadinessFacts:
        return _facts(near_dup_stale=['image: no_run'])

    async def near(*_a: Any, **_kw: Any) -> Any:
        level = SimpleNamespace(level='image', stale_reasons=['no_run'])
        return SimpleNamespace(levels=[level])

    class _Snapshot:
        async def snapshot(self) -> Any:
            return SimpleNamespace(classes=[])

    async def no_database() -> Any:
        yield None

    monkeypatch.setattr(quality, 'gather_facts', facts)
    monkeypatch.setattr(quality, 'near_dup_status', near)
    monkeypatch.setattr(quality, 'current_project_id', lambda: 'p')
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_common._registry_dep] = lambda: _Snapshot()
    app.dependency_overrides[get_db] = no_database
    resp = TestClient(app).get('/curation/projects/default/quality/readiness')
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['verdict'] == 'warn'
    assert body['checks'][0]['id'] == 'class_balance'
    assert body['coverage'][0] == {
        'class_name': 'car',
        'display_name': 'Car',
        'validated': 500,
        'machine_only': 0,
        'detector_only': 0,
        'test': 5,
        'photos': 500,
    }
    assert body['min_photos_per_class'] == MIN_PHOTOS_PER_CLASS
    assert body['computed_at'].endswith('+00:00')
