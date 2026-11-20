"""The accuracy audit over an in-memory items index: draw a sample, queue it, record the human
verdicts, report.

The draw reads its candidates from the index (lane S2b moves that read) and writes one
``audit_sampled`` claim per drawn crop (``audit_builder``). ``Marks`` replaces the claim write: it
runs the real builder on each crop as its document shows it and then marks that document the way the
search projection does, so the queue and report reads below (still on the index) see the draw. The
claims against real rows are in ``tests/db/test_label_writes.py`` (pending the wave run); the verdict
of a later human label is the fold's (``tests/domain``).
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from curation.seen_fakes import seen
from src.config.curation_accessors import base_curation_config
from src.domain.audit_math import AUDIT_OUTCOME, AUDIT_SAMPLE
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import AuditSampled
from src.services.curation import audit
from src.services.curation.class_label import ItemLabel, class_label_update
from src.services.curation.holdout import build_cohort_query
from src.services.record.human import ActResult


ITEMS = base_curation_config().items_index
BASE = '/curation/projects/default/audit'
REVIEW = '/curation/projects/default/review'


def _doc(crop_id: str, detector: str | None, label: str | None, **kw: Any) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        'class_id': 1,
        'class_name': label,
        'class_source': 'vlm',
        'class_validated': False,
        'detector_class_name': detector,
        'detector_confidence': 0.8,
        'confidence': 0.8,
        'test_holdout': False,
        **kw,
    }


def _population() -> dict[str, dict[str, Any]]:
    docs = [_doc(f'car{i}', 'car', 'car' if i % 2 else 'truck') for i in range(6)]
    docs += [_doc(f'bus{i}', 'bus', 'bus') for i in range(3)]
    docs += [
        # never drawn
        _doc('human', 'car', 'car', class_validated=True, class_source='human'),
        _doc('holdout', 'car', 'car', test_holdout=True),
        _doc('excluded', 'car', 'car', class_excluded=True),
        _doc('imported', 'car', 'car', class_source='external_label'),
        _doc('no_detector', None, 'car'),
        _doc('no_class', 'car', None, class_id=None),
    ]
    return {d['crop_id']: d for d in docs}


@pytest.fixture
def fake() -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch({ITEMS: _population()})


class Marks:
    """The claim write of the draw, over the documents of one fake index."""

    def __init__(self, fake: QueryFakeOpenSearch) -> None:
        self.fake = fake
        self.operations: list[dict[str, Any]] = []

    def use(self, fake: QueryFakeOpenSearch) -> None:
        self.fake = fake

    async def run_act(
        self, _project: Any, crop_ids: Any, *, kind: str, build_for: Any, **kw: Any
    ) -> ActResult:
        build = await build_for(None, 'op-audit')
        docs = self.fake.docs(ITEMS)
        written: list[str] = []
        for key, crop_id in enumerate(crop_ids, 1):
            doc = docs[crop_id]
            act = build(
                seen(
                    key=key,
                    class_name=doc.get('class_name'),
                    class_source=doc.get('class_source'),
                    class_validated=bool(doc.get('class_validated')),
                    holdout=bool(doc.get('test_holdout')),
                    detector_class_name=doc.get('detector_class_name'),
                    audit_sample=bool(doc.get(AUDIT_SAMPLE)),
                )
            )
            if act.empty:
                continue
            [claim] = act.claims
            assert claim.kind is ClaimKind.AUDIT_SAMPLED
            assert isinstance(claim.payload, AuditSampled)
            doc.update(
                {
                    AUDIT_SAMPLE: True,
                    'audit_batch_id': claim.payload.batch_id,
                    'audit_label_name': claim.payload.label_name,
                    'audit_label_source': claim.payload.label_source,
                }
            )
            written.append(crop_id)
        self.operations.append({'kind': kind, 'selected': len(crop_ids), 'written': written, **kw})
        return ActResult(uuid.UUID(int=5), tuple(written), (), ())


@pytest.fixture(autouse=True)
def marks(fake: QueryFakeOpenSearch, monkeypatch: pytest.MonkeyPatch) -> Marks:
    rec = Marks(fake)
    monkeypatch.setattr(audit, 'run_act', rec.run_act)
    monkeypatch.setattr(audit, 'current_project_id', lambda: uuid.UUID(int=1))
    return rec


@pytest.fixture
def client(fake: QueryFakeOpenSearch, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app)


def _sampled(fake: QueryFakeOpenSearch) -> set[str]:
    return {k for k, d in fake.docs(ITEMS).items() if d.get(AUDIT_SAMPLE)}


def _start(client: TestClient, **body: Any) -> Any:
    return client.post(f'{BASE}/start', json={'min_per_class': 2, 'sample_size': 5, **body})


def test_start_draws_a_stratified_sample_from_eligible_crops_only(
    client: TestClient, fake: QueryFakeOpenSearch
) -> None:
    r = _start(client)
    assert r.status_code == 200, r.text
    body = r.json()
    # 6 car + 3 bus eligible. Floors of 2 each (4), the last of the budget of 5 goes to car.
    strata = {s['detector_class']: s for s in body['strata']}
    assert (strata['car']['available'], strata['car']['sampled']) == (6, 3)
    assert (strata['bus']['available'], strata['bus']['sampled']) == (3, 2)
    assert body['sampled'] == 5
    drawn = _sampled(fake)
    assert len(drawn) == 5
    assert not drawn & {'human', 'holdout', 'excluded', 'imported', 'no_detector', 'no_class'}
    for crop_id in drawn:
        doc = fake.docs(ITEMS)[crop_id]
        assert doc['audit_batch_id'] == body['batch_id']
        assert doc['audit_label_name'] == doc['class_name']
        assert doc['audit_label_source'] == 'vlm'
        assert doc['class_validated'] is False  # sampling never validates anything


def test_the_sample_is_deterministic_and_never_redraws_a_sampled_crop(
    client: TestClient, fake: QueryFakeOpenSearch, marks: Marks
) -> None:
    first = _start(client).json()
    drawn = _sampled(fake)
    second = _start(client)
    assert second.status_code == 200
    again = _sampled(fake) - drawn
    assert not again & drawn
    assert first['batch_id'] != second.json()['batch_id']
    # the same population and parameters pick the same crops
    fresh = QueryFakeOpenSearch({ITEMS: _population()})
    marks.use(fresh)
    fresh_drawn = {k for k, d in _run_start(fresh).items() if d.get(AUDIT_SAMPLE)}
    assert fresh_drawn == drawn


def _run_start(fake: QueryFakeOpenSearch) -> dict[str, dict[str, Any]]:
    import asyncio

    from src.services.curation.audit import start_audit

    asyncio.run(start_audit(fake, min_per_class=2, sample_size=5))
    return fake.docs(ITEMS)


def test_start_with_nothing_eligible_is_a_409() -> None:
    from _curation_app import mount_curation_routers

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    empty = QueryFakeOpenSearch({ITEMS: {}})
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: empty
    r = TestClient(app).post(f'{BASE}/start', json={})
    assert r.status_code == 409
    assert r.json()['detail']['error'] == 'audit_no_candidates'


def test_start_skips_a_crop_that_became_human_validated_after_the_scan(
    fake: QueryFakeOpenSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from src.services.curation import audit

    real = audit.scan_items

    async def racing_scan(*args: Any, **kwargs: Any) -> Any:
        found = await real(*args, **kwargs)
        # a human validates one of the scanned crops between the scan and the write
        fake.docs(ITEMS)['bus0'].update({'class_validated': True, 'class_source': 'human'})
        return found

    monkeypatch.setattr(audit, 'scan_items', racing_scan)
    asyncio.run(audit.start_audit(fake, min_per_class=3, sample_size=100))
    assert 'bus0' not in _sampled(fake)
    assert fake.docs(ITEMS)['bus0']['class_source'] == 'human'


def test_the_audit_queue_lists_the_sampled_crops_still_waiting_for_a_human(
    client: TestClient, fake: QueryFakeOpenSearch
) -> None:
    _start(client)
    ids = sorted(_sampled(fake))
    waiting = client.get(f'{REVIEW}/audit', params={'limit': 100}).json()
    assert {i['crop_id'] for i in waiting['items']} == set(ids)
    assert waiting['total'] == 5
    fake.docs(ITEMS)[ids[0]].update(
        class_label_update(
            fake.docs(ITEMS)[ids[0]],
            ItemLabel.human(class_id=1, class_name='car', label_source='human', writer='test'),
        )
    )
    after = client.get(f'{REVIEW}/audit', params={'limit': 100}).json()
    assert ids[0] not in {i['crop_id'] for i in after['items']}
    assert after['total'] == 4


def test_the_audit_queue_route_is_gone(client: TestClient) -> None:
    # The sample is read from the `audit` review queue; GET /audit/queue was removed.
    assert client.get(f'{BASE}/queue').status_code == 404


def _label(fake: QueryFakeOpenSearch, crop_id: str, name: str) -> None:
    doc = fake.docs(ITEMS)[crop_id]
    doc.update(
        class_label_update(
            doc, ItemLabel.human(class_id=1, class_name=name, label_source='human', writer='test')
        )
    )


def test_a_human_verdict_stamps_the_outcome_and_the_report_counts_it(
    client: TestClient, fake: QueryFakeOpenSearch
) -> None:
    _start(client, min_per_class=1, sample_size=20)
    docs = fake.docs(ITEMS)
    # car1 and car3 carry label 'car', car0/2/4 carry 'truck' (detector said car for all).
    _label(fake, 'car1', 'car')  # detector right, label right -> agree
    _label(fake, 'car0', 'car')  # detector right, label (truck) wrong -> vlm_wrong
    _label(fake, 'car2', 'truck')  # detector wrong, label (truck) right -> detector_wrong
    _label(fake, 'bus0', 'person')  # both wrong
    assert docs['car1'][AUDIT_OUTCOME] == 'agree'
    assert docs['car0'][AUDIT_OUTCOME] == 'vlm_wrong'
    assert docs['car2'][AUDIT_OUTCOME] == 'detector_wrong'
    assert docs['bus0'][AUDIT_OUTCOME] == 'both_wrong'

    report = client.get(f'{BASE}/report', params={'min_per_class': 3}).json()
    assert report['audited'] == 4
    assert report['pending'] == len(_sampled(fake)) - 4
    detector = {c['name']: c for c in report['detector']}
    assert (detector['car']['n'], detector['car']['correct']) == (3, 2)
    assert detector['car']['insufficient_sample'] is False
    assert (detector['bus']['n'], detector['bus']['correct']) == (1, 0)
    assert detector['bus']['insufficient_sample'] is True
    assert report['confusion'] == {'car': {'car': 2, 'truck': 1}, 'bus': {'person': 1}}
    assert report['outcomes'] == {
        'agree': 1,
        'detector_wrong': 1,
        'vlm_wrong': 1,
        'both_wrong': 1,
    }


def test_an_undone_verdict_drops_out_of_the_report(
    client: TestClient, fake: QueryFakeOpenSearch
) -> None:
    _start(client, min_per_class=1, sample_size=20)
    _label(fake, 'car1', 'car')
    assert client.get(f'{BASE}/report').json()['audited'] == 1
    fake.docs(ITEMS)['car1']['class_validated'] = False  # the label was undone
    assert client.get(f'{BASE}/report').json()['audited'] == 0


def test_only_a_human_verdict_on_a_sampled_crop_is_stamped() -> None:
    plain = _doc('c', 'car', 'car')
    human = ItemLabel.human(class_id=1, class_name='car', label_source='human', writer='t')
    assert AUDIT_OUTCOME not in class_label_update(plain, human)  # not sampled
    sampled = {**plain, 'audit_sample': True, 'audit_label_name': 'car'}
    imported = ItemLabel.imported(import_id='i1', class_id=1, class_name='car')
    assert AUDIT_OUTCOME not in class_label_update(sampled, imported)  # not a human
    suggestion = ItemLabel.imported(
        import_id='i1', class_id=1, class_name='car', trust='suggestion'
    )
    assert AUDIT_OUTCOME not in class_label_update(sampled, suggestion)
    assert class_label_update(sampled, human)[AUDIT_OUTCOME] == 'agree'


@pytest.mark.asyncio
async def test_audited_human_labels_are_holdout_eligible_and_unaudited_vlm_labels_are_not(
    client: TestClient, fake: QueryFakeOpenSearch
) -> None:
    _start(client, min_per_class=1, sample_size=20)
    _label(fake, 'car1', 'car')
    resp = await fake.search(index=ITEMS, body={'size': 100, 'query': build_cohort_query()})
    matched = {h['_id'] for h in resp['hits']['hits']}  # the real freeze cohort query
    assert 'car1' in matched  # audited, then human-labelled
    unaudited_vlm = {
        k
        for k, d in fake.docs(ITEMS).items()
        if d['class_source'] == 'vlm' and not d.get(AUDIT_SAMPLE)
    }
    assert unaudited_vlm
    assert not unaudited_vlm & matched


def test_two_starts_in_the_same_clock_second_get_different_batch_ids(
    fake: QueryFakeOpenSearch,
) -> None:
    import asyncio
    from datetime import UTC, datetime

    from src.services.curation.audit import start_audit

    moment = datetime(2026, 10, 9, 12, 0, 0, 500, tzinfo=UTC)
    first = asyncio.run(start_audit(fake, min_per_class=2, sample_size=2, now=moment))
    second = asyncio.run(start_audit(fake, min_per_class=2, sample_size=2, now=moment))
    assert first['batch_id'] != second['batch_id']
    later = asyncio.run(
        start_audit(fake, min_per_class=2, sample_size=2, now=moment.replace(second=1))
    )
    # still sortable by time: the timestamp leads the id
    assert sorted([later['batch_id'], first['batch_id']]) == [first['batch_id'], later['batch_id']]


def test_the_draw_is_one_audit_start_operation_with_a_claim_per_drawn_crop(
    client: TestClient, fake: QueryFakeOpenSearch, marks: Marks
) -> None:
    body = _start(client).json()
    [operation] = marks.operations
    assert operation['kind'] == 'audit_start'
    assert operation['created_by'] == 'human:audit_start'
    assert operation['params'] == {'selected': 5, 'batch_id': body['batch_id']}
    assert set(operation['written']) == _sampled(fake)


@pytest.mark.parametrize(
    'change',
    [
        {'class_validated': True},
        {'holdout': True},
        {'class_source': 'human'},
        {'audit_sample': True},
        {'class_name': None},
        {'detector_class_name': None},
    ],
)
def test_an_item_that_is_decided_drawn_or_without_an_answer_is_not_marked(
    change: dict[str, Any],
) -> None:
    open_item = {'class_name': 'car', 'class_source': 'vlm', 'detector_class_name': 'car'}
    assert not audit.audit_builder('audit-1', 'op-1')(seen(**open_item)).empty
    assert audit.audit_builder('audit-1', 'op-1')(seen(**{**open_item, **change})).empty


def test_the_mark_keeps_the_machine_label_the_crop_had_when_drawn() -> None:
    item = seen(class_name='truck', class_source='vlm', detector_class_name='car')
    [claim] = audit.audit_builder('audit-9', 'op-1')(item).claims
    assert claim.payload == AuditSampled(batch_id='audit-9', label_name='truck', label_source='vlm')
    assert claim.op_id == 'op-1'
