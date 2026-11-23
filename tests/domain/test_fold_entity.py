"""The entity fold over histories: names and their keys, the keyword path, merge, fields, members.

Each case is a history of entity claims (and withdraws); the fold must give the row a rebuild stores.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest

from src.db.repos import gallery_state
from src.db.repos.claim_rows import draft_row
from src.domain import claim_builders_entity as b
from src.domain.claim_builders import withdraw_claim
from src.domain.claims import Claim, ClaimDraft, commit
from src.domain.fold_entity import entity_name_key, fold_entity, fold_membership
from src.domain.fold_gallery_state import EdgeView, EntityStateRow, EntityView, MembershipRow
from tests.storage._fakes import FakeResult, FakeSession, Row


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)
IMAGE = 'ab' * 16
ALBUM = EntityView(3, str(uuid.uuid4()), 'album')
KEYWORD = EntityView(5, str(uuid.uuid4()), 'keyword')
TRAVEL = uuid.UUID('00000000-0000-4000-8000-000000000010')
ANA = uuid.UUID('00000000-0000-4000-8000-000000000011')


class History:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, draft: ClaimDraft) -> int:
        n = len(self.claims) + 1
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))
        return n

    def withdraw(self, claim_id: int) -> None:
        self.add(withdraw_claim(claim_id, op_id=OP))


def test_the_name_key_is_nfkc_casefolded_with_spaces_collapsed() -> None:
    assert entity_name_key('  Ｓtraße   Trips ') == 'strasse trips'
    assert entity_name_key('Travel') == entity_name_key('TRAVEL')


def test_a_created_album_takes_its_name_newest_wins_and_a_withdraw_restores() -> None:
    h = History()
    h.add(b.entity_created(3, kind='album', name='Lisbon', op_id=OP))
    assert fold_entity(ALBUM, h.claims, None, None).name == 'Lisbon'
    rename = h.add(b.entity_named(3, name='Lisbon 2019', op_id=OP))
    row = fold_entity(ALBUM, h.claims, None, None)
    assert (row.name, row.name_key, row.path) == ('Lisbon 2019', 'lisbon 2019', None)
    h.withdraw(rename)
    row = fold_entity(ALBUM, h.claims, None, None)
    assert (row.name, row.revision, row.state) == ('Lisbon', 3, 'active')


def test_a_keyword_path_is_its_parents_path_and_a_parent_rename_moves_it() -> None:
    parent = EntityStateRow(4, 'keyword', name='Travel', name_key='travel', path='Travel')
    h = History()
    h.add(b.entity_created(5, kind='keyword', op_id=OP))
    h.add(b.entity_named(5, name='Portugal', parent_entity_id=TRAVEL, op_id=OP))
    row = fold_entity(KEYWORD, h.claims, parent, None)
    assert (row.parent_key, row.path) == (4, 'Travel/Portugal')
    renamed = EntityStateRow(4, 'keyword', name='Trips', name_key='trips', path='Trips')
    assert fold_entity(KEYWORD, h.claims, renamed, None).path == 'Trips/Portugal'
    top = History()
    top.add(b.entity_named(5, name='Portugal', op_id=OP))
    assert fold_entity(KEYWORD, top.claims, None, None).path == 'Portugal'


def test_a_merge_lands_on_the_key_of_its_target_and_a_missing_target_merges_nothing() -> None:
    h = History()
    merge = h.add(b.entity_merged(3, into_entity_id=ANA, op_id=OP))
    row = fold_entity(ALBUM, h.claims, None, None, entity_keys={ANA: 9})
    assert (row.merged_into, row.state) == (9, 'merged')
    assert fold_entity(ALBUM, h.claims, None, None).state == 'active'
    h.withdraw(merge)
    assert fold_entity(ALBUM, h.claims, None, None, entity_keys={ANA: 9}).merged_into is None


def test_album_fields_hidden_description_cover_and_sort() -> None:
    h = History()
    h.add(b.entity_hidden(3, hidden=True, op_id=OP))
    h.add(b.entity_described(3, description='Spring', op_id=OP))
    h.add(b.entity_cover_set(3, photo_key=77, photo_id=IMAGE, op_id=OP))
    h.add(b.entity_sort_set(3, sort='taken_desc', op_id=OP))
    row = fold_entity(ALBUM, h.claims, None, None)
    assert (row.hidden, row.description, row.cover_photo_key, row.sort) == (
        True,
        'Spring',
        77,
        'taken_desc',
    )
    h.add(b.entity_described(3, description='', op_id=OP))
    assert fold_entity(ALBUM, h.claims, None, None).description is None


def test_a_machine_entity_keeps_its_stored_name_until_a_person_renames_it() -> None:
    place = EntityView(6, str(uuid.uuid4()), 'keyword', analyser_id=2, machine_name='Beach')
    stored = EntityStateRow(6, 'keyword', name='Beach', name_key='beach', path='Beach', hidden=True)
    row = fold_entity(place, [], None, stored)
    assert (row.name, row.path, row.hidden) == (
        'Beach',
        'Beach',
        False,
    )  # only the name is the base
    h = History()
    h.add(b.entity_named(6, name='Seaside', op_id=OP))
    assert fold_entity(place, h.claims, None, stored).name == 'Seaside'
    person_made = EntityView(7, str(uuid.uuid4()), 'album')
    assert fold_entity(person_made, [], None, stored).name is None


def test_withdrawing_a_rename_of_a_machine_entity_brings_the_machine_name_back() -> None:
    read = EntityView(8, str(uuid.uuid4()), 'keyword', analyser_id=2, machine_name='Vacation')
    renamed = EntityStateRow(8, 'keyword', name='Holiday', name_key='holiday', path='Holiday')
    h = History()
    rename = h.add(b.entity_named(8, name='Holiday', op_id=OP))
    assert fold_entity(read, h.claims, None, renamed).name == 'Holiday'
    h.withdraw(rename)
    row = fold_entity(read, h.claims, None, renamed)  # the stored row still holds the rename
    assert (row.name, row.name_key, row.path) == ('Vacation', 'vacation', 'Vacation')
    assert fold_entity(read, [], None, None).name == 'Vacation'  # a rebuild with no stored row


def test_member_claims_never_count_in_the_entity_fold() -> None:
    h = History()
    h.add(b.member_added(3, photo_key=5, photo_id=IMAGE, op_id=OP))
    assert fold_entity(ALBUM, [], None, None) == fold_entity(
        ALBUM, [c for c in h.claims if c.kind.value.startswith('entity')], None, None
    )


def test_membership_newest_wins_a_human_removal_beats_a_machine_edge() -> None:
    edge = EdgeView(3, 'machine', 0.8)
    assert fold_membership(3, 5, [], edge) == MembershipRow(3, 5, 'machine', weight=0.8)
    assert fold_membership(3, 5, [], None) is None
    h = History()
    added = h.add(b.member_added(3, photo_key=5, photo_id=IMAGE, position=2.0, op_id=OP))
    assert fold_membership(3, 5, h.claims, edge) == MembershipRow(3, 5, 'human', position=2.0)
    h.add(b.member_removed(3, photo_key=5, photo_id=IMAGE, op_id=OP))
    assert fold_membership(3, 5, h.claims, edge) is None
    undone = History()
    first = undone.add(b.member_added(3, photo_key=5, photo_id=IMAGE, op_id=OP))
    undone.withdraw(first)
    assert fold_membership(3, 5, undone.claims, edge) == MembershipRow(3, 5, 'machine', weight=0.8)
    del added


# --- the writers, read as SQL with no database --------------------------------------------------


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def _member_row(entity: int, photo: int, claim_id: int, kind: str = 'added') -> Row:
    builder = b.member_added if kind == 'added' else b.member_removed
    draft = builder(entity, photo_key=photo, photo_id=IMAGE, op_id=OP)
    return Row(**draft_row(PROJECT, draft), claim_id=claim_id, at=T0, owner=[entity, photo])


def test_memberships_move_member_count_by_the_signed_change_in_one_statement() -> None:
    session = FakeSession(
        FakeResult([Row(entity_key=3, subject_key=6, weight=0.9)]),  # machine edges
        FakeResult([Row(entity_key=3, subject_key=7)]),  # rows there now
        FakeResult([_member_row(3, 5, 1), _member_row(3, 7, 2, 'removed')]),  # member claims
        FakeResult(
            [Row(e=3, p=5, inserted=True), Row(e=3, p=6, inserted=True)]
        ),  # upsert: 5 human, 6 machine
        FakeResult([Row(entity_key=3, subject_key=7)]),  # delete: 7 removed by a person
        FakeResult(),  # member_count
        FakeResult(),  # which of the entities are keywords (none: no search copy to refresh)
    )
    changed = run(
        gallery_state.store_memberships(
            cast('Any', session), PROJECT, [(3, 7), (3, 5), (3, 6), (3, 5)]
        )
    )
    assert changed == 3
    upsert = session.calls[3]
    assert 'INSERT INTO membership_state' in str(upsert[0])
    assert 'DELETE FROM membership_state' in str(session.calls[4][0])
    assert session.calls[4][1] == {'entities': [3], 'photos': [7]}
    assert session.calls[5][1] == {'entities': [3], 'moves': [1]}
    assert 'member_count = s.member_count + u.d' in str(session.calls[5][0])
    edges_sql = ' '.join(str(session.calls[0][0]).split())
    assert "subject_kind = 'photo' AND subject_key = ANY(:photos)" in edges_sql


def test_a_merge_follows_the_stored_chain_to_its_end_and_a_cycle_is_refused() -> None:
    session = FakeSession(FakeResult([Row(entity_key=9, merged_into=12)]), FakeResult())
    assert run(gallery_state._chain_ends(cast('Any', session), {3: 9})) == {3: 12}
    looping = FakeSession(FakeResult([Row(entity_key=9, merged_into=3)]))
    with pytest.raises(ValueError, match='does not end'):
        run(gallery_state._chain_ends(cast('Any', looping), {3: 9}))


def test_a_machine_entity_needs_its_analyser_and_takes_no_unknown_column() -> None:
    with pytest.raises(ValueError, match='needs analyser_id'):
        run(
            gallery_state.create_machine_entity(
                cast('Any', FakeSession()), PROJECT, 'keyword', 'Beach', {}
            )
        )
    with pytest.raises(ValueError, match='needs analyser_id'):
        run(
            gallery_state.create_machine_entity(
                cast('Any', FakeSession()), PROJECT, 'keyword', 'Beach', {'analyser_id': 1, 'x': 2}
            )
        )
