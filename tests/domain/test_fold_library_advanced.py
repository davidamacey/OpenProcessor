"""The exclusion fold over histories of claims: the deciding live claim per rule, a withdraw, and a rule that
is gone or comes back.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

from src.db.repos import library_advanced_state, photo_state
from src.domain import claim_builders_library_advanced as b
from src.domain.claim_builders import withdraw_claim
from src.domain.claims import Claim, ClaimDraft, commit
from src.domain.fold_library_advanced import FORCED, RELEASED, exclusion_rule_ids, fold_exclusions
from tests.storage._fakes import FakeResult, FakeSession, Row


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)
RULE_A = uuid.UUID('00000000-0000-4000-8000-0000000000a1')
RULE_B = uuid.UUID('00000000-0000-4000-8000-0000000000b2')
KEYS = {RULE_A: 11, RULE_B: 12}


class History:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, draft: ClaimDraft) -> int:
        n = len(self.claims) + 1
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))
        return n

    def withdraw(self, claim_id: int) -> None:
        self.add(withdraw_claim(claim_id, op_id=OP))


def test_a_photo_with_no_exclusion_claim_has_no_decision() -> None:
    assert fold_exclusions([], KEYS) == {}


def test_forced_then_released_the_last_claim_decides_and_the_reverse() -> None:
    h = History()
    h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    assert fold_exclusions(h.claims, KEYS) == {11: FORCED}
    h.add(b.exclusion_released(5, rule_id=RULE_A, op_id=OP))
    assert fold_exclusions(h.claims, KEYS) == {11: RELEASED}
    h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    assert fold_exclusions(h.claims, KEYS) == {11: FORCED}


def test_each_rule_decides_on_its_own() -> None:
    h = History()
    h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    h.add(b.exclusion_released(5, rule_id=RULE_B, op_id=OP))
    assert fold_exclusions(h.claims, KEYS) == {11: FORCED, 12: RELEASED}


def test_a_withdrawn_claim_does_not_count_and_the_older_one_comes_back() -> None:
    h = History()
    h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    release = h.add(b.exclusion_released(5, rule_id=RULE_A, op_id=OP))
    h.withdraw(release)
    assert fold_exclusions(h.claims, KEYS) == {11: FORCED}
    h2 = History()
    only = h2.add(b.exclusion_forced(5, rule_id=RULE_B, op_id=OP))
    h2.withdraw(only)
    assert fold_exclusions(h2.claims, KEYS) == {}


def test_a_claim_of_a_rule_that_is_gone_is_ignored_and_resolves_when_the_rule_returns() -> None:
    h = History()
    h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    h.add(b.exclusion_forced(5, rule_id=RULE_B, op_id=OP))
    assert exclusion_rule_ids(h.claims) == {RULE_A, RULE_B}
    assert fold_exclusions(h.claims, {RULE_B: 12}) == {12: FORCED}
    assert fold_exclusions(h.claims, {RULE_A: 21, RULE_B: 12}) == {21: FORCED, 12: FORCED}


def test_the_rule_ids_are_those_of_live_claims_only() -> None:
    h = History()
    only = h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    h.withdraw(only)
    assert exclusion_rule_ids(h.claims) == set()


def _store(session: FakeSession, claims: dict[int, list[Claim]]) -> int:
    return asyncio.run(
        library_advanced_state.store_photo_exclusions(cast('Any', session), PROJECT, claims)
    )


def test_the_writer_does_nothing_for_photos_with_no_exclusion_claim() -> None:
    session = FakeSession()
    assert _store(session, {5: [], 6: []}) == 0
    assert session.calls == []


def test_the_writer_resolves_the_rules_by_set_deletes_the_stale_and_upserts_the_decided() -> None:
    h = History()
    h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    h.add(b.exclusion_released(5, rule_id=RULE_B, op_id=OP))
    session = FakeSession(
        FakeResult([Row(rule_id=RULE_A, rule_key=11), Row(rule_id=RULE_B, rule_key=12)]),
        FakeResult(rowcount=1),
        FakeResult(rowcount=2),
    )
    assert _store(session, {5: h.claims, 6: []}) == 3
    reads, delete, upsert = (session.sql(i) for i in range(3))
    assert 'FROM exclusion_rules' in reads
    assert 'rule_id = ANY' in reads
    assert 'project_id' in reads
    assert delete.startswith('DELETE FROM photo_exclusions')
    assert delete_params(session) == {
        'photos': [5],
        'keep_photos': [5, 5],
        'keep_rules': [11, 12],
    }
    assert 'INSERT INTO photo_exclusions' in upsert
    assert 'IS DISTINCT FROM' in upsert


def delete_params(session: FakeSession) -> dict[str, Any]:
    params = session.calls[1][1]
    return {k: params[k] for k in ('photos', 'keep_photos', 'keep_rules')}


def test_the_writer_deletes_the_rows_of_a_photo_whose_claims_are_all_withdrawn_or_whose_rule_is_gone() -> (
    None
):
    h = History()
    only = h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    h.withdraw(only)
    gone = History()
    gone.add(b.exclusion_forced(6, rule_id=RULE_B, op_id=OP))
    session = FakeSession(FakeResult([]), FakeResult(rowcount=2))
    assert _store(session, {5: h.claims, 6: gone.claims}) == 2
    assert delete_params(session) == {'photos': [5, 6], 'keep_photos': [], 'keep_rules': []}
    assert len(session.calls) == 2


def test_the_photo_state_writer_folds_the_exclusions_from_the_claims_it_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = History()
    h.add(b.exclusion_forced(5, rule_id=RULE_A, op_id=OP))
    seen: list[Any] = []

    async def no_lock(_session: Any, _keys: Any) -> None:
        return None

    async def loaded(_session: Any, keys: Any) -> dict[int, list[Claim]]:
        return dict.fromkeys(keys, h.claims)

    async def upserted(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    async def exclusions(_session: Any, project: uuid.UUID, claims: Any) -> int:
        seen.append((project, dict(claims)))
        return 0

    monkeypatch.setattr(photo_state, 'lock_photos', no_lock)
    monkeypatch.setattr(photo_state, 'load_photo_claims', loaded)
    monkeypatch.setattr(photo_state, 'upsert_returning', upserted)
    monkeypatch.setattr(photo_state, 'store_photo_exclusions', exclusions)
    asyncio.run(photo_state.store_photo_states(cast('Any', FakeSession()), PROJECT, [5]))
    assert seen == [(PROJECT, {5: h.claims})]
