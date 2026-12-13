"""The repositories of the storage record read as SQL, with no database.

A fake session records each statement; the tests read what is sent (the shape of the upsert, the lock
mode and order, the number of round trips) and the pure conversions between a claim and its row. What a
server answers is in the ``db`` tests of this change (pending the wave run).
"""

from __future__ import annotations

import asyncio
import dataclasses
import struct
import uuid
from datetime import UTC, datetime
from typing import Any

import _storage_plan as plan
import pytest
from _fakes import FakeResult, FakeSession, Row
from sqlalchemy.dialects import postgresql

from src.db.models.analysis import AnalysisLedger
from src.db.models.claims import Claim as ClaimRow
from src.db.models.items import Detection
from src.db.models.scores import ItemProjection
from src.db.repos import (
    analysers,
    claims,
    entities,
    faces,
    gallery_state,
    items,
    photo_locks,
    photos,
    results,
    state,
    upserts,
)
from src.db.repos.claim_rows import CLAIM_COLUMNS, claim_from_row, draft_row
from src.db.repos.fold_load import load_item_inputs
from src.domain import claim_builders, claim_builders_entity, claim_builders_face
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import FlagSet
from src.domain.claims import ClaimDraft, Subject, commit
from src.domain.fold import fold_item
from src.domain.fold_gallery_state import EntityView, FaceRef
from src.domain.fold_state import BoxState, FoldSettings
from src.domain.results import (
    DEFAULT_PRECEDENCE,
    DetectionResult,
    ItemInputs,
    ItemRow,
    RegistryClass,
    RegistrySnapshot,
)
from src.domain.wire_ids import to_wire


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
CROP = 'ab' * 16
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
BOX = (0.1, 0.1, 0.5, 0.5)
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def f32(values: tuple[float, ...]) -> list[float]:
    return list(struct.unpack(f'{len(values)}f', struct.pack(f'{len(values)}f', *values)))


# --- the upsert statement ---------------------------------------------------------------------


def _detection_row(item: int, analyser: int, **extra: Any) -> dict[str, Any]:
    return {'project_id': PROJECT, 'photo_key': 1, 'item_key': item, 'analyser_id': analyser,
            'bbox': list(BOX), 'class_name': 'car', **extra}  # fmt: skip


def test_an_upsert_updates_only_a_row_that_differs() -> None:
    session = FakeSession()
    run(
        upserts.upsert_distinct(
            session, Detection, [_detection_row(1, 2)], key=('item_key', 'analyser_id')
        )
    )
    sql = session.sql()
    assert 'ON CONFLICT (item_key, analyser_id) DO UPDATE SET' in sql
    set_clause, where = sql.split(' DO UPDATE SET ')[1].split(' WHERE ')
    assert 'item_key' not in set_clause.replace('excluded.item_key', '')
    assert 'bbox = excluded.bbox' in set_clause
    assert 'IS DISTINCT FROM' in where
    for column in ('bbox', 'class_name', 'photo_key', 'project_id'):
        assert f'detections.{column}' in where
        assert f'excluded.{column}' in where


def test_a_column_that_does_not_decide_a_change_is_written_but_not_compared() -> None:
    session = FakeSession()
    rows = [{'item_key': 1, 'project_id': PROJECT, 'analyser_id': 1, 'x': 1.0, 'y': 2.0}]
    run(
        upserts.upsert_distinct(session, ItemProjection, rows, key=('item_key',), no_compare=('y',))
    )
    sql = session.sql()
    set_clause, where = sql.split(' DO UPDATE SET ')[1].split(' WHERE ')
    assert 'y = excluded.y' in set_clause
    assert 'item_projections.y' not in where
    assert 'item_projections.x' in where


def test_the_ledger_stamps_updated_at_only_when_it_changes_another_column() -> None:
    session = FakeSession()
    entry = analysers.LedgerEntry(1, 'detector', 3, 'done')
    run(analysers.record_ledger(session, PROJECT, [entry]))
    set_clause, where = session.sql().split(' DO UPDATE SET ')[1].split(' WHERE ')
    assert 'updated_at = now()' in set_clause
    assert 'updated_at' not in where
    assert 'ON CONFLICT (photo_key, kind)' in session.sql()
    assert AnalysisLedger.__tablename__ in session.sql()


def test_rows_of_one_statement_must_share_their_columns_and_hold_the_key() -> None:
    with pytest.raises(upserts.RowShapeError):
        run(
            upserts.upsert_distinct(
                FakeSession(), Detection, [{'item_key': 1}, {'analyser_id': 1}], key=('item_key',)
            )
        )
    with pytest.raises(upserts.RowShapeError):
        run(upserts.upsert_distinct(FakeSession(), Detection, [{'bbox': [1]}], key=('item_key',)))


def test_a_key_given_twice_in_one_statement_keeps_the_last_row() -> None:
    session = FakeSession()
    rows = [_detection_row(1, 2, class_name='car'), _detection_row(1, 2, class_name='van')]
    run(upserts.upsert_distinct(session, Detection, rows, key=('item_key', 'analyser_id')))
    ((statement, _),) = session.calls
    bound = statement.compile(dialect=postgresql.dialect()).params.values()
    assert 'van' in bound
    assert 'car' not in bound


def test_a_large_batch_is_split_under_the_parameter_limit_and_nothing_is_sent_for_none() -> None:
    session = FakeSession()
    rows = [_detection_row(i, 1) for i in range(12_000)]
    run(upserts.upsert_distinct(session, Detection, rows, key=('item_key', 'analyser_id')))
    assert len(session.calls) > 1
    per_statement = max(
        len(c[0].compile(dialect=postgresql.dialect()).params) for c in session.calls
    )
    assert per_statement < 65_535
    empty = FakeSession()
    assert run(upserts.upsert_distinct(empty, Detection, [], key=('item_key',))) == 0
    assert empty.calls == []


# --- claims ------------------------------------------------------------------------------------


def _view() -> claim_builders.ItemView:
    return claim_builders.ItemView(crop_id=CROP, photo_key=7, frame=1, bbox=BOX, machine_bbox=BOX)


def _drafts() -> list[ClaimDraft]:
    view = _view()
    return [
        *claim_builders.label(view, class_name='car', class_id_hint=1, op_id=OP),
        *claim_builders.exclude(view, reason='not_an_object', op_id=OP),
        *claim_builders.holdout_freeze(view, freeze_id=OP, machine_class=None, op_id=OP),
        claim_builders.withdraw(5, view, op_id=OP),
        *claim_builders.duplicate_verdict(
            CROP, 'cd' * 16, verdict_id=uuid.uuid4(), level='crop', decision='same'
        ),
    ]


def test_every_claim_column_a_query_selects_is_a_column_of_the_table() -> None:
    assert set(CLAIM_COLUMNS) <= {c.name for c in ClaimRow.__table__.columns}


def test_an_insert_row_names_every_column_and_leaves_the_id_and_time_to_the_table() -> None:
    rows = [draft_row(PROJECT, d) for d in _drafts()]
    assert len({tuple(r) for r in rows}) == 1
    assert 'claim_id' not in rows[0]
    assert 'at' not in rows[0]
    assert set(rows[0]) <= {c.name for c in ClaimRow.__table__.columns}


def test_a_claim_survives_its_row_up_to_the_float4_a_box_is_stored_in() -> None:
    for n, draft in enumerate(_drafts(), start=1):
        stored = draft_row(PROJECT, draft)
        for column in ('subject_bbox', 'subject_machine_bbox'):
            if stored[column] is not None:
                stored[column] = f32(tuple(stored[column]))  # what a real[] column hands back
        row = {**stored, 'claim_id': n, 'at': T0}
        loaded = claim_from_row(row)
        expected = commit(draft, claim_id=n, at=T0)
        assert loaded.kind is expected.kind
        assert loaded.payload == expected.payload
        assert loaded.subject.crop_id == expected.subject.crop_id
        assert loaded.subject.photo_key == expected.subject.photo_key
        assert loaded.op_id == expected.op_id
        if expected.subject.bbox is not None:
            assert loaded.subject.bbox == pytest.approx(expected.subject.bbox, abs=1e-6)
        assert loaded.withdraws_claim_id == expected.withdraws_claim_id


def test_a_carried_decider_survives_its_row_and_a_plain_claim_stores_null() -> None:
    (plain,) = claim_builders.exclude(_view(), reason='x', op_id=OP)
    carried = dataclasses.replace(
        plain, actor_kind=ActorKind.COMBINE, actor='combine:j:s', carried_actor_kind=ActorKind.HUMAN
    )
    assert draft_row(PROJECT, plain)['carried_actor_kind'] is None
    stored = draft_row(PROJECT, carried)
    assert stored['carried_actor_kind'] == 'human'
    loaded = claim_from_row({**stored, 'claim_id': 1, 'at': T0})
    assert (loaded.carried_actor_kind, loaded.decider) == (ActorKind.HUMAN, ActorKind.HUMAN)
    assert claim_from_row({**draft_row(PROJECT, plain), 'claim_id': 1, 'at': T0}).decider is (
        ActorKind.HUMAN
    )


def test_a_withdraw_row_has_no_photo_so_it_is_found_through_its_target() -> None:
    row = draft_row(PROJECT, claim_builders.withdraw(5, _view(), op_id=OP))
    assert row['subject_kind'] == 'claim'
    assert row['photo_key'] is None
    assert row['withdraws_claim_id'] == 5


def test_appending_is_insert_on_conflict_do_nothing_with_no_target() -> None:
    session = FakeSession(FakeResult([Row(claim_id=9), Row(claim_id=4)]))
    ids = run(claims.append_claims(session, PROJECT, _drafts()[:2]))
    assert ids == [4, 9]
    sql = session.sql()
    assert sql.startswith('INSERT INTO claims')
    assert 'ON CONFLICT DO NOTHING' in sql
    assert 'RETURNING claims.claim_id' in sql


def test_nothing_is_sent_to_append_no_claims() -> None:
    session = FakeSession()
    assert run(claims.append_claims(session, PROJECT, [])) == []
    assert session.calls == []


def test_the_claims_of_many_items_are_one_statement_with_their_withdraws() -> None:
    withdraw_row = {
        **draft_row(PROJECT, claim_builders.withdraw(1, _view(), op_id=OP)),
        'claim_id': 2,
        'at': T0,
    }
    body_row = {**draft_row(PROJECT, _drafts()[0]), 'claim_id': 1, 'at': T0}
    session = FakeSession(
        FakeResult([Row(item_key=3, **body_row), Row(item_key=3, **withdraw_row)])
    )
    loaded = run(claims.load_claims_for_items(session, [5, 3, 5]))
    assert len(session.calls) == 1
    assert session.calls[0][1] == {'keys': [3, 5]}
    sql = ' '.join(str(session.calls[0][0]).split())
    assert 'UNION ALL' in sql
    assert 'w.withdraws_claim_id = b.claim_id' in sql
    assert 'ORDER BY item_key, claim_id' in sql
    assert [c.claim_id for c in loaded[3]] == [1, 2]
    assert loaded[5] == []


def test_the_undo_walk_pages_an_operations_live_claims_by_id() -> None:
    session = FakeSession()
    run(claims.live_claims_of_operation(session, OP, after_claim_id=40, limit=1000))
    sql = ' '.join(str(session.calls[0][0]).split())
    assert 'c.op_id = :op' in sql
    assert "c.kind <> 'withdraw'" in sql
    assert 'NOT EXISTS' in sql
    assert 'ORDER BY c.claim_id' in sql
    assert session.calls[0][1]['after'] == 40


def _gallery_row(draft: ClaimDraft, claim_id: int, **extra: Any) -> Row:
    return Row(**draft_row(PROJECT, draft), claim_id=claim_id, at=T0, **extra)


def test_a_claim_row_names_the_face_and_entity_columns_and_reads_them_back() -> None:
    face = claim_builders_face.face_confirmed(
        FaceRef(CROP, 5), person_key=3, person_entity_id=uuid.uuid4(), op_id=OP
    )
    assert {'subject_face_id', 'subject_entity_key'} <= set(CLAIM_COLUMNS)
    assert 'subject_video_key' not in CLAIM_COLUMNS
    row = draft_row(PROJECT, face)
    assert (row['subject_face_id'], row['subject_entity_key']) == (uuid.UUID(hex=CROP), 3)
    # every item claim stores the two as null, so one VALUES list holds both kinds of row
    item = draft_row(PROJECT, _drafts()[0])
    assert set(item) == set(row)
    assert (item['subject_face_id'], item['subject_entity_key']) == (None, None)
    assert 'subject_video_key' not in item
    assert claim_from_row({**row, 'claim_id': 1, 'at': T0}).subject.face_id == CROP


def test_the_item_loaders_read_only_item_and_box_claims_so_a_photo_claim_never_reaches_a_fold() -> (
    None
):
    for load, arg in (
        (claims.load_claims_for_items, [3]),
        (claims.load_subject_claims_of_photos, [5]),
    ):
        session = FakeSession()
        run(load(session, arg))
        sql = ' '.join(str(session.calls[0][0]).split())
        assert "c.subject_kind IN ('item', 'box')" in sql
    # a favourite on a photo whose items are folded: what the item loader would hand the fold
    favourite = ClaimDraft(
        ActorKind.HUMAN,
        'api',
        OP,
        ClaimKind.FAVOURITE_SET,
        Subject(SubjectKind.PHOTO, photo_key=5),
        FlagSet(value=True),
    )
    assert draft_row(PROJECT, favourite)['subject_crop_id'] is None


def _sql(session: FakeSession) -> str:
    return ' '.join(str(session.calls[0][0]).split())


def test_the_photo_state_loader_reads_photo_and_media_claims_by_photo_with_their_withdraws() -> (
    None
):
    heart = ClaimDraft(
        ActorKind.HUMAN,
        'api',
        OP,
        ClaimKind.FAVOURITE_SET,
        Subject(SubjectKind.PHOTO, photo_key=5),
        FlagSet(value=True),
    )
    undo = claim_builders.withdraw_claim(1, op_id=OP)
    session = FakeSession(
        FakeResult([_gallery_row(heart, 1, owner=5), _gallery_row(undo, 2, owner=5)])
    )
    loaded = run(claims.load_photo_claims(session, [9, 5, 5]))
    sql = _sql(session)
    assert "c.photo_key = ANY(:photos) AND c.subject_kind IN ('photo', 'media')" in sql
    assert 'w.withdraws_claim_id = b.claim_id' in sql
    assert 'ORDER BY owner, claim_id' in sql
    assert session.calls[0][1] == {'photos': [5, 9]}
    assert [c.claim_id for c in loaded[5]] == [1, 2]
    assert loaded[9] == []
    assert run(claims.load_photo_claims(FakeSession(), [])) == {}


def test_the_entity_loader_uses_the_predicate_of_the_field_index_without_member_claims() -> None:
    session = FakeSession()
    run(claims.load_entity_claims(session, [4, 3]))
    sql = _sql(session)
    assert "c.subject_kind = 'entity' AND c.kind NOT IN ('member_added', 'member_removed')" in sql
    assert session.calls[0][1] == {'entities': [3, 4]}


def test_the_member_loader_reads_every_pair_in_one_statement_by_photo() -> None:
    added = claim_builders_entity.member_added(3, photo_key=5, photo_id=CROP, op_id=OP)
    other = claim_builders_entity.member_added(4, photo_key=5, photo_id=CROP, op_id=OP)
    session = FakeSession(
        FakeResult([_gallery_row(added, 1, owner=[3, 5]), _gallery_row(other, 2, owner=[4, 5])])
    )
    loaded = run(claims.load_member_claims(session, [(3, 6), (3, 5), (4, 6)]))
    assert len(session.calls) == 1
    sql = _sql(session)
    assert 'ARRAY[c.subject_entity_key, c.photo_key] AS owner' in sql
    assert 'c.photo_key = ANY(:photos) AND c.subject_entity_key = ANY(:entities)' in sql
    assert "c.kind IN ('member_added', 'member_removed')" in sql
    assert session.calls[0][1] == {'photos': [5, 6], 'entities': [3, 4]}
    assert [c.kind for c in loaded[3, 5]] == [ClaimKind.MEMBER_ADDED]
    assert loaded[3, 6] == loaded[4, 6] == []
    assert (4, 5) not in loaded  # a pair not asked for is dropped
    assert run(claims.load_member_claims(FakeSession(), [])) == {}


def test_the_face_loader_reads_through_the_photos_and_answers_by_wire_id() -> None:
    face_id = 'cd' * 16
    reject = claim_builders_face.face_rejected(
        FaceRef(face_id, 5), person_key=3, person_entity_id=uuid.uuid4(), op_id=OP
    )
    session = FakeSession(FakeResult([_gallery_row(reject, 1, owner=uuid.UUID(hex=face_id))]))
    loaded = run(claims.load_face_claims(session, [5], [face_id]))
    sql = _sql(session)
    assert "c.photo_key = ANY(:photos) AND c.subject_kind = 'face'" in sql
    assert 'c.subject_face_id = ANY(:faces)' in sql
    assert session.calls[0][1] == {'photos': [5], 'faces': [uuid.UUID(hex=face_id)]}
    assert [c.kind for c in loaded[face_id]] == [ClaimKind.FACE_REJECTED]


def test_the_undo_walk_row_carries_the_gallery_subject() -> None:
    face_id = 'cd' * 16
    session = FakeSession(
        FakeResult(
            [
                Row(
                    claim_id=4,
                    photo_key=5,
                    subject_crop_id=None,
                    item_key=None,
                    subject_kind='face',
                    subject_entity_key=3,
                    subject_face_id=uuid.UUID(hex=face_id),
                )
            ]
        )
    )
    (claim,) = run(claims.live_claims_of_operation(session, OP))
    assert (claim.subject_kind, claim.entity_key, claim.face_id) == ('face', 3, face_id)
    assert claim.item_key is None
    assert 'c.subject_entity_key, c.subject_face_id' in _sql(session)


# --- photos, items, locks ----------------------------------------------------------------------


def test_a_photo_insert_answers_only_the_photos_it_stored() -> None:
    new = photos.NewPhoto(
        CROP, b'\x00' * 16, b'\x00' * 32, 'root/a.jpg', 10, 4, 3, 1, 'gpu', 'upload'
    )
    session = FakeSession(
        FakeResult([Row(photo_key=11, image_id=uuid.UUID(CROP))]),
        FakeResult(['workspace']),  # the project's kind: a workspace writes no photo_state
        FakeResult(),  # the zero photo_counts row
        FakeResult([Row(photo_key=11, source='upload')]),  # the tally context
    )
    stored = run(photos.insert_photos(session, PROJECT, [new]))
    assert stored == {CROP: 11}
    sql = session.sql()
    assert 'ON CONFLICT (project_id, image_id) DO NOTHING' in sql
    assert 'RETURNING photos.photo_key, photos.image_id' in sql
    assert 'SELECT projects.kind' in session.sql(1)
    assert 'INSERT INTO photo_counts' in session.sql(2)
    assert 'INSERT INTO sum_deltas' in str(session.calls[4][0])  # sum_photos +1, not located
    assert session.calls[4][1]['kind'] == [5]


def test_the_photo_lock_is_for_no_key_update_in_key_order() -> None:
    session = FakeSession(FakeResult([Row(photo_key=2), Row(photo_key=9)]))
    assert run(photo_locks.lock_photos(session, [9, 2, 9])) == [2, 9]
    sql = session.sql()
    assert sql.endswith('FOR NO KEY UPDATE')
    assert 'ORDER BY photos.photo_key' in sql
    assert session.calls[0][0].compile(dialect=postgresql.dialect()).params


def test_the_item_lock_is_for_update_in_ascending_key_order_whatever_the_callers_order() -> None:
    sessions = []
    for order in ([9, 2, 5], [5, 9, 2]):
        s = FakeSession(FakeResult([Row(item_key=2), Row(item_key=5), Row(item_key=9)]))
        run(items.lock_items(s, order))
        sessions.append(s)
    for s in sessions:
        sql = s.sql()
        assert 'item_key = ANY' in sql
        assert 'ORDER BY items.item_key' in sql
        assert sql.endswith('FOR UPDATE')
    # the same statement and the same sorted array: two writers over the same items take the same locks in the same order
    arrays = [
        list(next(iter(s.calls[0][0].compile(dialect=postgresql.dialect()).params.values())))
        for s in sessions
    ]
    assert arrays == [[2, 5, 9], [2, 5, 9]]


@pytest.mark.parametrize(
    ('lock', 'table', 'key'),
    [(entities.lock_entities, 'entities', 'entity_key'), (faces.lock_faces, 'faces', 'face_key')],
)
def test_the_entity_and_face_locks_are_for_no_key_update_in_key_order(
    lock: Any, table: str, key: str
) -> None:
    session = FakeSession(FakeResult([Row(**{key: 2}), Row(**{key: 9})]))
    assert run(lock(session, [9, 2, 9])) == [2, 9]
    sql = session.sql()
    assert sql.endswith('FOR NO KEY UPDATE')
    assert f'ORDER BY {table}.{key}' in sql
    array = next(iter(session.calls[0][0].compile(dialect=postgresql.dialect()).params.values()))
    assert list(array) == [2, 9]
    assert run(lock(FakeSession(), [])) == []


def test_an_entity_a_person_creates_takes_its_id_from_the_operation_and_never_doubles() -> None:
    op = str(uuid.uuid4())
    sessions = [FakeSession(FakeResult(), FakeResult([7])) for _ in range(2)]
    refs = [run(entities.create_entity(s, PROJECT, 'album', op_id=op)) for s in sessions]
    other = run(
        entities.create_entity(
            FakeSession(FakeResult(), FakeResult([8])), PROJECT, 'album', op_id=op, slot='b'
        )
    )
    assert refs[0] == refs[1] == entities.EntityRef(7, str(entities.entity_id_for(op)))
    assert other.entity_id != refs[0].entity_id
    s = sessions[0]
    assert 'ON CONFLICT (project_id, entity_id) DO NOTHING' in s.sql(0)
    assert s.calls[0][0].compile(dialect=postgresql.dialect()).params['entity_id'] == uuid.UUID(
        refs[0].entity_id
    )
    assert 'entities.project_id = ' in s.sql(1)
    assert 'entities.entity_id = ' in s.sql(1)
    assert 'entities.kind = ' in s.sql(1)


def test_a_keyword_rename_locks_the_children_before_it_reads_their_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, list[int]]] = []

    async def views(_s: Any, keys: Any) -> dict[int, EntityView]:
        return {k: EntityView(k, str(uuid.UUID(int=k)), 'keyword') for k in keys}

    async def claims_of(_s: Any, keys: Any) -> dict[int, list[Any]]:
        events.append(('claims', list(keys)))
        return {k: [] for k in keys}

    async def nothing(*_a: Any) -> dict[Any, Any]:
        return {}

    async def upsert(_s: Any, _t: Any, rows: Any, **_k: Any) -> list[Row]:
        return [
            Row(k=r['entity_key'], moved=r['entity_key'] == 1, renamed=False, merge_changed=False)
            for r in rows
        ]

    async def lock(_s: Any, keys: Any) -> list[int]:
        events.append(('lock', sorted(keys)))
        return sorted(keys)

    for name, fake in (
        ('_entity_views', views),
        ('load_entity_claims', claims_of),
        ('_stored_states', nothing),
        ('_keys_of', nothing),
        ('upsert_returning', upsert),
    ):
        monkeypatch.setattr(gallery_state, name, fake)
    monkeypatch.setattr(gallery_state, 'lock_entities', lock, raising=False)
    session = FakeSession(FakeResult([Row(entity_key=6), Row(entity_key=5)]), FakeResult())
    assert run(gallery_state.store_entity_states(session, PROJECT, [1])) == 3
    assert events == [('claims', [1]), ('lock', [5, 6]), ('claims', [5, 6])]


def test_a_keyword_subtree_is_one_recursive_read_down_parent_key() -> None:
    session = FakeSession(FakeResult([Row(entity_key=2), Row(entity_key=5), Row(entity_key=6)]))
    assert run(entities.keyword_subtree(session, [5, 2, 5])) == [2, 5, 6]
    sql = ' '.join(str(session.calls[0][0]).split())
    assert sql.startswith('WITH RECURSIVE')
    assert 's.parent_key = sub.entity_key' in sql
    assert "s.kind = 'keyword'" in sql
    assert session.calls[0][1] == {'keys': [2, 5]}
    assert run(entities.keyword_subtree(FakeSession(), [])) == []


def test_a_top_level_keyword_is_looked_up_with_is_null_which_the_unique_index_serves() -> None:
    top, child = FakeSession(), FakeSession()
    run(entities.keyword_key_by_name(top, PROJECT, 'travel', None))
    run(entities.keyword_key_by_name(child, PROJECT, 'portugal', 4))
    assert 'entity_state.parent_key IS NULL' in top.sql()
    assert 'entity_state.parent_key = ' in child.sql()
    for s in (top, child):
        assert 'IS NOT DISTINCT FROM' not in s.sql()
        assert 'entity_state.kind = ' in s.sql()


def test_no_lock_is_taken_for_no_keys() -> None:
    s = FakeSession()
    assert run(items.lock_items(s, [])) == []
    assert s.calls == []


# --- analysers ---------------------------------------------------------------------------------


def test_a_configuration_hashes_the_same_in_any_key_order() -> None:
    a = analysers.config_sha256({'prompt_pack': 'p', 'revision': 3})
    assert a == analysers.config_sha256({'revision': 3, 'prompt_pack': 'p'})
    assert a != analysers.config_sha256({'prompt_pack': 'p', 'revision': 4})
    assert len(a) == 64


def test_an_existing_analyser_is_found_not_duplicated() -> None:
    analysers._ANALYSER_IDS.clear()
    session = FakeSession(FakeResult([7]))
    got = run(
        analysers.get_or_create_analyser(
            session, kind='vlm', name='m@1', version='1', params={'a': 1}
        )
    )
    assert got == 7
    assert len(session.calls) == 1
    assert 'WHERE analysers.kind' in session.sql(0)


def test_an_analyser_a_concurrent_transaction_inserted_is_read_after_the_conflict() -> None:
    analysers._ANALYSER_IDS.clear()
    session = FakeSession(FakeResult([]), FakeResult([]), FakeResult([7]))
    got = run(
        analysers.get_or_create_analyser(
            session, kind='vlm', name='m@2', version='1', params={'a': 1}
        )
    )
    assert got == 7
    assert 'ON CONFLICT ON CONSTRAINT uq_analysers_identity DO NOTHING' in session.sql(1)
    assert 'WHERE analysers.kind' in session.sql(2)


def test_the_work_list_is_an_equality_on_the_current_analyser() -> None:
    session = FakeSession()
    run(analysers.photos_needing(session, PROJECT, kind='detector', analyser_id=3))
    sql = ' '.join(str(session.calls[0][0]).split())
    assert 'l.analyser_id <> :analyser' in sql
    assert "l.state <> 'done'" in sql
    assert 'l.photo_key IS NULL' in sql


# --- results -----------------------------------------------------------------------------------


def test_results_are_written_parents_first_and_an_unknown_table_is_refused() -> None:
    session = FakeSession(FakeResult(), FakeResult([Row(item_key=1, box_id='b1', box_key=50)]))
    writes = [
        results.ResultWrite(
            'box_texts',
            [{'item_key': 1, 'box_id': 'b1', 'reader': 'ocr', 'analyser_id': 2, 'text': 'x'}],
        ),
        results.ResultWrite(
            'region_boxes',
            [
                {
                    'item_key': 1,
                    'box_id': 'b1',
                    'analyser_id': 2,
                    'region_seq': 1,
                    'bbox': list(BOX),
                    'state': 'proposed',
                }
            ],
        ),
    ]
    run(results.upsert_results(session, PROJECT, writes))
    tables = [
        session.sql(i).split()[2]
        for i in range(len(session.calls))
        if session.sql(i).startswith('INSERT')
    ]
    assert tables == ['region_boxes', 'box_texts']
    with pytest.raises(results.ResultRowError):
        run(
            results.upsert_results(
                FakeSession(), PROJECT, [results.ResultWrite('claims', [{'a': 1}])]
            )
        )


def test_a_reading_of_a_box_that_does_not_exist_is_a_writer_bug() -> None:
    session = FakeSession(FakeResult([]))
    write = results.ResultWrite(
        'box_texts', [{'item_key': 1, 'box_id': 'zz', 'reader': 'ocr', 'analyser_id': 2}]
    )
    with pytest.raises(results.ResultRowError):
        run(results.upsert_results(session, PROJECT, [write]))


def test_a_vlm_answer_without_a_class_never_replaces_one_with_a_class() -> None:
    session = FakeSession()
    row = {
        'item_key': 1,
        'project_id': PROJECT,
        'source': 'vlm',
        'analyser_id': 2,
        'class_name': None,
        'outcome': 'empty',
    }
    run(results.upsert_results(session, PROJECT, [results.ResultWrite('class_opinions', [row])]))
    where = session.sql().split(' WHERE ')[1]
    assert '(excluded.class_name IS NOT NULL OR class_opinions.class_name IS NULL)' in where
    assert 'IS DISTINCT FROM' in where


def test_the_result_tables_are_all_planned_tables_with_a_conflict_key_that_exists() -> None:
    for name, spec in results.RESULT_SPECS.items():
        assert name in plan.TABLES_NOW
        assert set(spec.key) <= set(plan.COLUMNS_NOW[name])


# --- state -------------------------------------------------------------------------------------


def _fold() -> Any:
    detection = DetectionResult(
        'detector', 'primary', '1', BOX, T0, class_name='car', analyser_id=1
    )
    inputs = ItemInputs(
        item=ItemRow(crop_id=CROP, photo_key=7, created_at=T0), frame=1, detections=(detection,),
        claims=tuple(
            commit(d, claim_id=n, at=T0) for n, d in enumerate(
                claim_builders.label(_view(), class_name='car', class_id_hint=1, op_id=OP), start=1)
        ),
    )  # fmt: skip
    registry = RegistrySnapshot((RegistryClass(1, 'car'),))
    fold = fold_item(inputs, registry, FoldSettings('primary', DEFAULT_PRECEDENCE))
    assert fold is not None
    return fold


def test_the_item_state_row_is_exactly_the_planned_columns() -> None:
    row = state.item_state_row(PROJECT, 4, _fold().state)
    assert list(row) == list(plan.COLUMNS_NOW['item_state'])
    assert row['crop_id'] == uuid.UUID(CROP)
    assert row['class_op_id'] == uuid.UUID(OP)
    assert row['class_validated'] is True


def test_the_box_state_row_is_the_planned_columns_without_the_identity_key() -> None:
    box = BoxState('b1', BOX, 'proposed', 1, detected_at='2026-01-01T00:00:00+00:00')
    row = state.box_state_row(PROJECT, 4, box, {'b1': 50})
    written = [
        c
        for c in plan.COLUMNS_NOW['box_state']
        if c != 'box_row_key' and c not in plan.GENERATED_COLUMNS['box_state']
    ]
    assert list(row) == written
    assert row['box_key'] == 50
    claimed = state.box_state_row(
        PROJECT, 4, BoxState('b2', BOX, 'accepted', 2, from_claims_only=True), {'b2': 51}
    )
    assert claimed['box_key'] is None


def test_the_box_state_row_stores_the_winning_readings_columns() -> None:
    vote = uuid.UUID('00000000-0000-0000-0000-0000000000b1')
    box = BoxState(
        'b1', BOX, 'proposed', 1, text_tier='confident', text_reader='r', text_reader_version='2',
        text_conf_char_min=0.5, text_frame='AB1', text_frames=5, text_frames_agree=4,
        text_vote_id=vote.hex,
    )  # fmt: skip
    row = state.box_state_row(PROJECT, 4, box, {'b1': 50})
    assert (row['text_tier'], row['text_reader'], row['text_reader_version']) == (
        'confident',
        'r',
        '2',
    )
    assert (row['text_conf_char_min'], row['text_frame']) == (0.5, 'AB1')
    assert (row['text_frames'], row['text_frames_agree'], row['text_vote_id']) == (5, 4, vote)


def test_the_item_rows_are_written_only_where_they_differ_and_updated_at_does_not_decide() -> None:
    session = FakeSession()
    run(state.store_states(session, PROJECT, folds={4: _fold()}))
    set_clause, where = session.sql().split(' DO UPDATE SET ')[1].split(' WHERE ')
    assert 'updated_at = excluded.updated_at' in set_clause
    assert 'item_state.updated_at' not in where
    assert 'item_state.class_validated' in where
    assert 'ON CONFLICT (item_key)' in session.sql()


def test_the_item_upsert_returns_the_old_and_the_new_counted_values_under_aliases() -> None:
    session = FakeSession()
    run(state.store_states(session, PROJECT, folds={4: _fold()}))
    returning = session.sql().split(' RETURNING ')[1]
    assert 'old.item_key AS o_absent' in returning  # NULL exactly when the row is an insert
    assert 'old.class_id AS o_class_id' in returning
    assert 'new.class_id AS n_class_id' in returning


def test_boxes_the_fold_no_longer_shows_are_deleted_in_the_same_pass() -> None:
    session = FakeSession()
    run(state.store_states(session, PROJECT, folds={4: _fold()}))
    assert any(
        'DELETE FROM box_state' in str(c[0])
        and 'NOT EXISTS' in str(c[0])
        and 'RETURNING b.item_key, b.text_fold, b.detector, b.state' in str(c[0])
        for c in session.calls
    )


def _upsert_answer(new_class: int | None, old_class: int | None, *, insert: bool) -> Row:
    """One ``RETURNING`` row of the item upsert: the counted columns before and after."""
    base = dict.fromkeys(plan.COLUMNS_NOW['item_state'], None)
    values: dict[str, Any] = {
        **base, 'photo_key': 7, 'excluded': False, 'holdout': False, 'class_validated': False,
        'region_validated': False, 'region_count': 0, 'region_rejected_count': 0,
        'needs_new_class': False, 'audit_sample': False, 'vlm_class_empty': False,
        'area': 0.1, 'rank': 1, 'detector_class_name': None, 'detector_confidence': None,
    }  # fmt: skip
    answer: dict[str, Any] = {'k': 4, 'o_absent': None if insert else 4}
    for c, value in values.items():
        answer[f'n_{c}'] = value if c != 'class_id' else new_class
        answer[f'o_{c}'] = value if c != 'class_id' else old_class
    return Row(**answer)


def test_a_label_inserts_one_delta_statement_with_the_minus_and_the_plus_of_its_keys() -> None:
    session = FakeSession(
        FakeResult([_upsert_answer(1, None, insert=False)]),
        FakeResult(),  # stale boxes (the fold has no boxes)
        FakeResult([Row(photo_key=7, source='upload')]),  # the tally context
    )
    outcome = run(state.store_states(session, PROJECT, folds={4: _fold()}))
    inserts = [c for c in session.calls if 'INSERT INTO sum_deltas' in str(c[0])]
    assert len(inserts) == 1  # one statement however many keys moved
    params = inserts[0][1]
    assert outcome.deltas == len(params['kind']) > 0
    items_rows = [i for i, k in enumerate(params['kind']) if k == 1]
    assert sorted(params['n'][i] for i in items_rows) == [-1, 1]
    assert {params['class_id'][i] for i in items_rows} == {-1, 1}


def test_a_write_that_changes_no_counted_column_inserts_no_delta() -> None:
    row = _upsert_answer(None, None, insert=False)
    session = FakeSession(
        FakeResult([row]), FakeResult(),
        FakeResult([Row(photo_key=7, source='upload')]),
    )  # fmt: skip
    outcome = run(state.store_states(session, PROJECT, folds={4: _fold()}))
    assert outcome.deltas == 0
    assert not [c for c in session.calls if 'INSERT INTO sum_deltas' in str(c[0])]


# --- what the fold reads -----------------------------------------------------------------------


@pytest.mark.parametrize('n_items', [1, 50])
def test_the_fold_inputs_cost_one_query_per_table_family_however_many_items(n_items: int) -> None:
    keys = list(range(1, n_items + 1))
    item_rows = [Row(item_key=k, crop_id=uuid.UUID(f'{k:032x}'), photo_key=1, created_at=T0, box_seq=0,
                     geometry_seq=0, region_seq=0, frame=1) for k in keys]  # fmt: skip
    session = FakeSession(FakeResult(item_rows))
    loaded = run(load_item_inputs(session, reversed(keys), text_consensus=lambda _r: None))
    # items, detections, class opinions, region results, boxes, readings, claims
    assert len(session.calls) == 7
    assert sorted(loaded) == keys
    assert all(item.inputs.claims == () for item in loaded.values())
    assert loaded[1].inputs.item.crop_id == to_wire(uuid.UUID(f'{1:032x}'))


def test_no_item_no_query() -> None:
    session = FakeSession()
    assert run(load_item_inputs(session, [], text_consensus=lambda _r: None)) == {}
    assert session.calls == []
