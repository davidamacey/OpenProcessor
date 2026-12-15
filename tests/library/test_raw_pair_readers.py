"""Every reader that keys on a stack's reason treats ``raw_pair`` as it treats ``edited_copy`` (plan 17 section 7,
review B10): a RAW and its still are one shot in two files, never ranked by tiers, never merged by the clean-up,
never "not the best" in the filter, and the reason survives a regrouping.

Offline. The statements against the database are in the ``db`` tests of ``tests/library/test_raw_pair_pass.py``,
pending the wave run.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import stacks as filter_stacks
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_stacks as stack_repo
from src.db.repos.near_dup import StoredGroup
from src.domain import cleanup as rules, stack_pick
from src.domain.cleanup_words import SKIP_LABELS
from src.domain.raw_pairs import Facts
from src.services.library import cleanup_merge as merge
from src.services.near_duplicates.grouping import copied, with_lineage
from tests._fake_args import fake_session


T0 = dt.datetime.fromisoformat('2026-05-04T10:30:15')
G1 = uuid.UUID(int=1)


def _facts(key: int, name: str, taken: dt.datetime = T0, model: str = 'ILCE-7M3') -> Facts:
    return Facts(key, name, taken, False, None, 'SONY', model, 6000, 4000)


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> list[Any]:
        self.calls.append((str(statement), params))
        return []


@pytest.mark.asyncio
async def test_a_raw_pair_group_is_never_offered_to_the_tier_ranking_nor_moved_by_a_redo() -> None:
    session = _Recorder()
    await stack_repo.groups_needing_a_top(fake_session(session), uuid.uuid4(), None, 10, redo=True)
    ((sql, params),) = session.calls
    assert stack_pick.UNRANKED_REASONS == ('edited_copy', 'raw_pair')
    assert 'reason <> ALL(' in sql
    assert params['unranked'] == ['edited_copy', 'raw_pair']


def test_a_stack_holding_a_raw_and_its_still_is_skipped_by_the_clean_up_whatever_its_reason() -> (
    None
):
    def member(key: int) -> rules.Member:
        return rules.Member(key, T0, False, None, None, 'none', frozenset())

    view = rules.StackView(False, member(1), (member(2),))
    assert not rules.is_candidate('raw_pair')
    assert rules.skip_reason(view, locked=False, protected=(), holds_raw_pair=True) == 'raw_pair'
    assert rules.skip_reason(view, locked=False, protected=(), holds_raw_pair=False) is None
    assert rules.skip_reason(view, locked=True, protected=(), holds_raw_pair=True) == 'locked'


def test_every_skip_reason_has_a_served_sentence() -> None:
    assert set(SKIP_LABELS) == set(rules.SKIP_REASONS)
    assert SKIP_LABELS['raw_pair'] == (
        'This stack holds a RAW file and its JPEG, which are one photo, so neither goes to the trash.'
    )


def test_the_clean_up_finds_the_groups_that_hold_a_raw_and_its_still() -> None:
    inside = merge.repo.MergeGroup(uuid.uuid4(), uuid.uuid4(), 'near_copy', False, (1, 2, 3))
    apart = merge.repo.MergeGroup(uuid.uuid4(), uuid.uuid4(), 'near_copy', False, (4, 5))
    facts = {
        1: _facts(1, 'a/DSC_1.ARW'),
        2: _facts(2, 'b/DSC_1.JPG'),
        3: _facts(3, 'a/DSC_9.JPG', T0 + dt.timedelta(minutes=5)),
        4: _facts(4, 'a/DSC_2.ARW'),
        5: _facts(5, 'a/DSC_3.JPG', T0 + dt.timedelta(minutes=1)),
    }
    assert merge._groups_with_raw_pairs([inside, apart], facts) == {inside.group_id}


def test_the_filter_and_the_clean_up_act_on_near_copies_only() -> None:
    assert rules.MERGED_REASON == 'near_copy'
    binder = Binder()
    scope = LibraryScope(project_id=uuid.uuid4(), stack_run_id=uuid.uuid4())
    sql = filter_stacks.condition('cleanup', 'is', True, scope, binder)
    assert 'g.reason = ' in sql
    assert 'near_copy' in binder.params.values()
    assert 'raw_pair' not in binder.params.values()


def test_a_regrouped_raw_pair_stack_keeps_its_reason_and_an_untouched_one_is_copied_with_it() -> (
    None
):
    stored = StoredGroup(G1, 1, (1, 2), {1: 1.0, 2: 0.9}, 0.9, 0.9, 2, 'raw_pair')
    assert copied(stored).reason == 'raw_pair'
    grouped = _grouped((1, 2, 7))
    assert with_lineage([grouped], [stored], [uuid.uuid4()])[0].reason == 'raw_pair'


def _grouped(members: tuple[int, ...]) -> Any:
    from src.domain.near_dup import Group

    return Group(
        members=members,
        representative=members[0],
        cosine_to_rep=dict.fromkeys(members, 0.97),
        min_edge_cosine=0.96,
        min_cosine_to_rep=0.97,
    )


def test_the_top_of_a_raw_pair_or_an_edit_is_the_stored_one_while_it_is_shown() -> None:
    assert stack_pick.fixed_top('raw_pair', 2, {1, 2}) == 2
    assert stack_pick.fixed_top('edited_copy', 1, {1, 2}) == 1
    assert stack_pick.fixed_top('raw_pair', 2, {1}) is None
    assert stack_pick.fixed_top('raw_pair', None, {1, 2}) is None
    assert stack_pick.fixed_top('near_copy', 2, {1, 2}) is None
