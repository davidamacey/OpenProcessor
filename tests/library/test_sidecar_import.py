"""Importing an OpenProcessor sidecar into another library: the claims it becomes and the guards.

These offline tests hold the pure rules (what claims, whose export is ignored, how keywords group);
``test_sidecar_import_db.py`` writes the claims through the real act path and reads the folded values.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.domain.claim_builders_sidecar_import import IMPORT_ACTOR, exported_edit_claims
from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.claim_payloads import CaptureCorrected, TextSet
from src.domain.library_operations import LIBRARY_OPERATION_KINDS, OPERATION_SENTENCES
from src.services.library.metadata import sidecar_import
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.ingest_index import PreparedImage


ORIGIN = '6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11'
EDITS: dict[str, Any] = {
    'origin': ORIGIN,
    'taken_local': '2020-01-02T03:04:05',
    'offset_minutes': 120,
    'lat': 48.5,
    'lon': -122.25,
    'altitude_m': 12.5,
    'title': 'Sunset',
    'caption': 'Line one\nline two',
    'keywords': ['Places/Coast/Pier', 'Trip'],
}


def test_the_edits_become_one_capture_claim_and_one_text_claim_of_the_import_actor() -> None:
    drafts = exported_edit_claims(7, EDITS, op_id='op-1')
    assert [d.kind for d in drafts] == [ClaimKind.CAPTURE_CORRECTED, ClaimKind.TEXT_SET]
    assert {(d.actor_kind, d.actor, d.op_id) for d in drafts} == {
        (ActorKind.IMPORT, IMPORT_ACTOR, 'op-1')
    }
    capture, text = (d.payload for d in drafts)
    assert isinstance(capture, CaptureCorrected)
    assert capture.taken_local == dt.datetime.fromisoformat('2020-01-02T03:04:05')
    assert (capture.offset_minutes, capture.lat, capture.lon) == (120, 48.5, -122.25)
    assert capture.altitude_m == 12.5
    assert isinstance(text, TextSet)
    assert (text.title, text.caption) == ('Sunset', 'Line one\nline two')
    assert {d.subject.photo_key for d in drafts} == {7}


def test_only_what_the_sidecar_carried_is_claimed() -> None:
    assert exported_edit_claims(1, {'origin': ORIGIN, 'keywords': ['a']}, op_id=None) == []
    only_title = exported_edit_claims(1, {'title': 'T'}, op_id=None)
    assert [d.kind for d in only_title] == [ClaimKind.TEXT_SET]
    only_place = exported_edit_claims(1, {'lat': 1.0, 'lon': 2.0}, op_id=None)
    payload = only_place[0].payload
    assert isinstance(payload, CaptureCorrected)
    assert payload.taken_local is None
    assert (payload.lat, payload.lon) == (1.0, 2.0)


def test_a_library_ignores_the_sidecar_of_its_own_export() -> None:
    me = uuid.UUID(ORIGIN)
    mine = {1: {**EDITS}, 2: {**EDITS, 'origin': str(uuid.uuid4())}, 3: {**EDITS, 'origin': None}}
    assert sorted(sidecar_import.foreign_edits(me, mine)) == [2, 3]


PROJECT = uuid.UUID('11111111-2222-4333-8444-555555555555')


def test_the_operation_id_is_the_project_the_photo_and_the_payload() -> None:
    first = sidecar_import.operation_id(PROJECT, 'img-1', EDITS)
    assert first == sidecar_import.operation_id(PROJECT, 'img-1', dict(reversed(EDITS.items())))
    assert first != sidecar_import.operation_id(PROJECT, 'img-2', EDITS)
    assert first != sidecar_import.operation_id(PROJECT, 'img-1', {**EDITS, 'title': 'Other'})
    assert first != sidecar_import.operation_id(uuid.uuid4(), 'img-1', EDITS)
    assert sidecar_import.operation_id(PROJECT, 'img-1', EDITS, 'keywords') != first


class _Operations:
    """The operation rows and writes of one fake library, in place of the database."""

    def __init__(self) -> None:
        self.status: dict[uuid.UUID, str] = {}
        self.opened: list[uuid.UUID] = []
        self.claims: list[uuid.UUID] = []
        self.tags: list[uuid.UUID] = []
        self.fail_claims = 0
        self.settled: list[int] = []

    async def settle(self, _project: uuid.UUID, keys: list[int]) -> None:
        self.settled += keys

    async def image_ids(self, _project: uuid.UUID, keys: list[int]) -> dict[int, str]:
        return {key: f'img-{key}' for key in keys}

    async def open_once(
        self, _project: uuid.UUID, op_id: uuid.UUID, _kind: str, _params: dict[str, Any]
    ) -> bool:
        if op_id not in self.status:
            self.status[op_id] = 'writing'
            self.opened.append(op_id)
        return self.status[op_id] == 'written'

    async def write_claims(
        self, _project: uuid.UUID, op_id: uuid.UUID, _key: int, _edits: Any
    ) -> None:
        if self.fail_claims:
            self.fail_claims -= 1
            msg = 'the database went away after the commit'
            raise SQLAlchemyError(msg)
        self.claims.append(op_id)
        self.status[op_id] = 'written'

    async def tag(self, _project: uuid.UUID, op_id: uuid.UUID, _key: int, _paths: Any) -> None:
        self.tags.append(op_id)
        self.status[op_id] = 'written'

    def patch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sidecar_import, '_image_ids', self.image_ids)
        monkeypatch.setattr(sidecar_import, '_open_once', self.open_once)
        monkeypatch.setattr(sidecar_import, '_write_claims', self.write_claims)
        monkeypatch.setattr(sidecar_import, '_tag', self.tag)
        monkeypatch.setattr(sidecar_import, '_settle', self.settle)


def test_importing_the_same_edits_twice_is_one_operation_per_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _Operations()
    world.patch(monkeypatch)
    edits = {4: dict(EDITS), 5: {**EDITS, 'title': 'Other'}}
    first = asyncio.run(sidecar_import.import_exported_edits(PROJECT, edits))
    second = asyncio.run(sidecar_import.import_exported_edits(PROJECT, edits))
    assert (first.imported, first.already) == (2, 0)
    assert (second.imported, second.already) == (0, 2)
    assert len(world.opened) == 4  # per photo: its claims and its keywords
    assert len(world.claims) == len(world.tags) == 2


def test_a_failed_write_leaves_the_operation_open_and_the_next_call_finishes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _Operations()
    world.patch(monkeypatch)
    world.fail_claims = 1
    with pytest.raises(SQLAlchemyError):
        asyncio.run(sidecar_import.import_exported_edits(PROJECT, {4: dict(EDITS)}))
    assert world.claims == []
    done = asyncio.run(sidecar_import.import_exported_edits(PROJECT, {4: dict(EDITS)}))
    assert done.imported == 1
    assert len(world.claims) == 1
    assert len(world.opened) == 2  # the claims' operation once, not again; the keywords' once


def test_the_import_after_a_commit_retries_a_database_failure_and_then_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _Operations()
    world.patch(monkeypatch)
    world.fail_claims = 2
    pauses: list[float] = []

    async def pause(seconds: float) -> None:
        pauses.append(seconds)

    done = asyncio.run(
        sidecar_import.import_after_commit(PROJECT, {4: dict(EDITS)}, attempts=3, pause=pause)
    )
    assert done.imported == 1
    assert len(pauses) == 2
    assert len(world.claims) == 1
    world.fail_claims = 5
    with pytest.raises(SQLAlchemyError):
        asyncio.run(
            sidecar_import.import_after_commit(PROJECT, {9: dict(EDITS)}, attempts=3, pause=pause)
        )


def test_a_failure_that_is_no_database_error_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    async def broken(_project: uuid.UUID, edits: Any) -> Any:
        calls.append(len(edits))
        msg = 'a bug'
        raise ValueError(msg)

    monkeypatch.setattr(sidecar_import, 'import_exported_edits', broken)
    with pytest.raises(ValueError, match='a bug'):
        asyncio.run(sidecar_import.import_after_commit(PROJECT, {1: {}}, attempts=3))
    assert calls == [1]


def test_the_edits_of_a_photo_this_request_read_as_new_are_imported_again_on_a_rerun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a failed import the group is committed again photo by photo: the photo is held by then,
    but its capture (read once, when the photo was new) still carries the edits, and the operation id
    makes the second import a no-op when the first one finished."""
    from src.services.curation import ingest_index

    monkeypatch.setattr(ingest_index, 'is_library', lambda: True)
    prepared = [
        SimpleNamespace(ctx=SimpleNamespace(capture=SimpleNamespace(exported_edits=EDITS))),
        SimpleNamespace(ctx=SimpleNamespace(capture=SimpleNamespace(exported_edits=None))),
        SimpleNamespace(ctx=SimpleNamespace(capture=None)),
    ]
    group = ingest_index._Group(cast('Sequence[PreparedImage]', prepared))
    group.photo_keys = {0: 11, 1: 12, 2: 13}
    assert ingest_index._exported_edits(group) == {11: EDITS}
    monkeypatch.setattr(ingest_index, 'is_library', lambda: False)
    assert ingest_index._exported_edits(group) == {}


def test_keywords_become_the_paths_of_one_tag_per_photo() -> None:
    assert sidecar_import.keyword_paths({'keywords': ['A/B', 'C']}) == ('A/B', 'C')
    assert sidecar_import.keyword_paths({'keywords': []}) == ()
    assert sidecar_import.keyword_paths({}) == ()


def test_the_operation_has_a_kind_and_a_served_sentence() -> None:
    assert sidecar_import.KIND in LIBRARY_OPERATION_KINDS
    assert OPERATION_SENTENCES[sidecar_import.KIND]({'n_photos': 2}).startswith('Imported')


def test_the_mark_of_a_photo_is_cleared_when_its_edits_are_imported_and_not_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _Operations()
    world.patch(monkeypatch)
    world.fail_claims = 1
    own = {**EDITS, 'origin': str(PROJECT)}
    with pytest.raises(SQLAlchemyError):
        asyncio.run(sidecar_import.import_exported_edits(PROJECT, {4: dict(EDITS)}))
    assert world.settled == []  # the mark stays: a resend finishes the photo
    asyncio.run(sidecar_import.import_exported_edits(PROJECT, {4: dict(EDITS), 5: own}))
    assert sorted(world.settled) == [4, 5]  # a library's own export has nothing to import either


def test_only_the_photos_with_edits_from_another_library_get_a_pending_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def analyser(_session: Any) -> int:
        return 77

    monkeypatch.setattr(sidecar_import, 'sidecar_import_analyser', analyser)
    edits = {1: dict(EDITS), 2: {**EDITS, 'origin': str(PROJECT)}}
    marks = asyncio.run(sidecar_import.pending_marks(fake_session(object()), PROJECT, edits))
    assert [(m.photo_key, m.kind, m.analyser_id, m.state) for m in marks] == [
        (1, 'sidecar_import', 77, 'pending')
    ]
    assert asyncio.run(sidecar_import.pending_marks(fake_session(object()), PROJECT, {})) == []
