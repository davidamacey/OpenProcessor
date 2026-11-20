"""The verdict reads of the claim log: their statements and their rows; no database (the plan
tests, ``ix_claims_dup_verdict``, are in ``tests/db/test_near_dup_keys.py``)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import TYPE_CHECKING

from _fakes import FakeResult, FakeSession, Row

from src.db.repos import duplicate_verdicts as repo
from src.domain import claim_builders
from src.domain.claim_kinds import ClaimKind


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.uuid4()
A, B = 'ab' * 16, 'cd' * 16
VERDICT = uuid.uuid4()


def _stored(claim_id: int = 9) -> Row:
    return Row(
        claim_id=claim_id,
        at=dt.datetime(2026, 11, 20, tzinfo=dt.UTC),
        actor='api',
        subject_crop_id=uuid.UUID(A),
        subject_pair_id=uuid.UUID(B),
        payload={'id': str(VERDICT), 'level': 'crop', 'decision': 'same'},
    )


def test_a_page_walks_the_project_s_verdicts_newest_first_below_the_cursor() -> None:
    session = FakeSession(FakeResult([_stored()]))
    rows = asyncio.run(repo.page_verdicts(session, PROJECT, member=A, before=50, limit=10))
    sql = session.sql().replace('::UUID', '')
    assert "c.project_id = %(project)s AND c.kind = 'duplicate_verdict' AND c.claim_id <" in sql
    assert 'ORDER BY c.claim_id DESC LIMIT %(n)s' in sql
    assert 'NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)' in sql
    assert 'OFFSET' not in sql
    params = session.calls[0][1]
    assert (params['before'], params['member'], params['n']) == (50, uuid.UUID(A), 10)
    assert rows == [repo.VerdictRow(9, VERDICT, 'item', A, B, 'same', 'api', _stored().at)]


def test_a_first_page_starts_below_every_claim_id() -> None:
    session = FakeSession()
    asyncio.run(repo.page_verdicts(session, PROJECT, limit=5))
    assert session.calls[0][1]['before'] == repo.NEWEST
    assert session.calls[0][1]['member'] is None


def test_a_verdict_is_found_by_the_id_its_payload_carries() -> None:
    session = FakeSession(FakeResult([_stored(4)]))
    found = asyncio.run(repo.find_verdict(session, PROJECT, VERDICT))
    assert "c.payload->>'id' = %(id)s" in session.sql().replace('::UUID', '')
    assert session.calls[0][1] == {'project': PROJECT, 'id': str(VERDICT)}
    assert found is not None
    assert found.claim_id == 4


def test_no_live_verdict_finds_none() -> None:
    assert asyncio.run(repo.find_verdict(FakeSession(), PROJECT, VERDICT)) is None


def test_the_verdicts_of_a_pair_name_both_wire_ids_and_the_level() -> None:
    session = FakeSession(FakeResult([_stored()]))
    rows = asyncio.run(repo.verdicts_of_pair(session, PROJECT, level='item', first=A, second=B))
    assert (
        'c.subject_crop_id = %(first)s AND c.subject_pair_id = %(second)s'
        in session.sql().replace('::UUID', '')
    )
    assert [r.decision for r in rows] == ['same']


def test_a_verdict_claim_carries_its_wire_id_and_its_withdraw_names_the_claim() -> None:
    (draft,) = claim_builders.duplicate_verdict(
        A, B, verdict_id=VERDICT, level='crop', decision='different'
    )
    assert draft.payload.model_dump(mode='json')['id'] == str(VERDICT)
    undo = claim_builders.withdraw_claim(9, op_id=None)
    assert (undo.kind, undo.withdraws_claim_id) == (ClaimKind.WITHDRAW, 9)


def test_the_level_of_a_read_is_the_payload_level_of_the_claim() -> None:
    session = FakeSession()
    asyncio.run(repo.page_verdicts(session, PROJECT, level='item', limit=5))
    assert session.calls[0][1]['level'] == 'crop'


def test_a_walk_reads_pages_down_the_claim_id_until_a_short_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(repo, 'WALK_PAGE', 2)
    session = FakeSession(FakeResult([_stored(9), _stored(7)]), FakeResult([_stored(5)]))
    rows = asyncio.run(repo.live_verdicts(session, PROJECT, 'item'))
    assert [r.claim_id for r in rows] == [9, 7, 5]
    assert [c[1]['before'] for c in session.calls] == [repo.NEWEST, 7]


def test_the_newest_verdict_on_a_pair_wins_by_member_keys_and_the_core_level_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    older = _stored(3)
    older.payload = {'id': str(VERDICT), 'level': 'crop', 'decision': 'different'}
    session = FakeSession(FakeResult([_stored(9), older]))

    async def item_keys(_s: object, _p: object, crop_ids: set[str]) -> dict[str, int]:
        assert crop_ids == {A, B}
        return {A: 40, B: 7}

    monkeypatch.setattr(repo.items, 'item_keys_by_crop_id', item_keys)
    assert asyncio.run(repo.live_pairs(session, PROJECT, 'item')) == {(7, 40): 'same'}
    assert asyncio.run(repo.live_pairs(FakeSession(), None, 'item')) == {}
