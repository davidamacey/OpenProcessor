"""The gallery act path: locks in the plan's order, revisions under the lock, chunks, refusals, undo.

Every repository call is replaced by a recorder (as in ``tests/curation/test_human_act.py``), so the tests
read the order of the steps and what is handed to ``apply_gallery``, with no database. Two sessions on one
photo, a replayed operation and an erasure racing an act against real rows are in
``tests/db/test_gallery_acts.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError

from src.db.repos import entities
from src.db.repos.claims import OperationClaim
from src.db.repos.records import LabelOperationRow, RecordNotFoundError
from src.domain import (
    claim_builders_entity as entity,
    claim_builders_face as face_builders,
    claim_builders_library_photo as builders,
)
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import FlagSet
from src.domain.claims import Claim, ClaimDraft, Subject, commit
from src.domain.fold_gallery_state import FaceRef
from src.services.library import annotations as photo_acts
from src.services.record import human
from src.services.record.apply import GalleryOutcome, GalleryScope, gallery_scope
from src.tasks.runtime.context import JobContext
from tests._fake_args import fake_as, fake_session


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
OP = uuid.UUID('00000000-0000-4000-8000-0000000000aa')
PERSON = uuid.UUID('00000000-0000-4000-8000-000000000123')
IMAGE = 'ab' * 16


def _face_id(key: int) -> str:
    return f'{key:032x}'


class Recorder:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        photos: Sequence[int] = range(1, 3000),
        entities: Sequence[int] = (3, 4),
        faces: Sequence[int] = (70, 71),
    ) -> None:
        self.calls: list[str] = []
        self.locked: list[tuple[str, list[int]]] = []
        self.applied: list[dict[str, Any]] = []
        self.saved: list[dict[str, Any]] = []
        self.opened: list[dict[str, Any]] = []
        self.photos, self.entities, self.faces = set(photos), set(entities), set(faces)
        self.photo_rev: dict[int, int] = {}
        self.entity_rev: dict[int, int] = {}
        self.appended_claims: set[tuple[object, ...]] = set()
        self.live: list[OperationClaim] = []
        self.afters: list[int] = []
        self.withdrawn: set[int] = set()
        self.op_row: LabelOperationRow | None = None
        self.transactions = 0
        self.rolled_back = 0
        self.fail_apply: Exception | None = None
        self.later: list[Claim] = []
        self.asked: list[tuple[str, list[int]]] = []
        monkeypatch.setattr(human, 'changed_since_asked', self.changed_since_asked, raising=False)
        for name in (
            'lock_entities',
            'lock_photos',
            'lock_faces',
            'photo_revisions',
            'entity_revisions',
            'face_refs',
            'face_keys_by_id',
            'apply_gallery',
            'apply',
            'open_operation',
            'save_label_operation',
            'get_label_operation',
            'lock_label_operation_status',
            'live_claims_of_operation',
        ):
            monkeypatch.setattr(human, name, getattr(self, name))
        monkeypatch.setattr(human, 'async_session_factory', lambda: self.session)
        monkeypatch.setattr(human, 'project_tx', self.project_tx)

    @contextlib.asynccontextmanager
    async def session(self) -> AsyncIterator[object]:
        yield object()

    @contextlib.asynccontextmanager
    async def project_tx(self, session: object, project: uuid.UUID) -> AsyncIterator[object]:
        self.transactions += 1
        try:
            yield session
        except BaseException:
            self.rolled_back += 1
            raise

    async def _lock(self, name: str, held: set[int], keys: Any) -> list[int]:
        wanted = sorted(set(keys))
        self.calls.append(name)
        if wanted:
            self.locked.append((name, wanted))
        return [k for k in wanted if k in held]

    async def lock_entities(self, _s: Any, keys: Any) -> list[int]:
        return await self._lock('lock_entities', self.entities, keys)

    async def lock_photos(self, _s: Any, keys: Any) -> list[int]:
        return await self._lock('lock_photos', self.photos, keys)

    async def lock_faces(self, _s: Any, keys: Any) -> list[int]:
        return await self._lock('lock_faces', self.faces, keys)

    async def photo_revisions(self, _s: Any, _p: Any, keys: Any) -> dict[int, int]:
        self.calls.append('photo_revisions')
        return {k: self.photo_rev[k] for k in keys if k in self.photo_rev}

    async def entity_revisions(self, _s: Any, _p: Any, keys: Any) -> dict[int, int]:
        self.calls.append('entity_revisions')
        return {k: self.entity_rev[k] for k in keys if k in self.entity_rev}

    async def face_refs(self, _s: Any, keys: Any) -> dict[int, FaceRef]:
        self.calls.append('face_refs')
        return {k: FaceRef(_face_id(k), photo_key=7) for k in keys}

    async def face_keys_by_id(self, _s: Any, _p: Any, ids: Any) -> dict[str, int]:
        return {f: int(f, 16) for f in ids if int(f, 16) in self.faces}

    async def apply_gallery(self, _s: Any, _p: Any, **kwargs: Any) -> GalleryOutcome:
        self.calls.append('apply_gallery')
        if self.fail_apply is not None:
            raise self.fail_apply
        self.applied.append(kwargs)
        fresh = []
        for n, claim in enumerate(kwargs['claims']):
            key = (
                (claim.op_id, claim.kind, claim.subject)
                if claim.withdraws_claim_id is None
                else ('withdraw', claim.withdraws_claim_id)
            )
            if key not in self.appended_claims:
                self.appended_claims.add(key)
                fresh.append(n + 1)
            if claim.withdraws_claim_id is not None:
                self.withdrawn.add(claim.withdraws_claim_id)
        return GalleryOutcome(tuple(fresh))

    async def apply(self, *_a: Any, **_k: Any) -> None:
        self.calls.append('apply')

    async def changed_since_asked(
        self, _s: Any, op_id: str, photo_keys: Any, _kinds: Any
    ) -> list[Claim]:
        self.asked.append((op_id, list(photo_keys)))
        return [c for c in self.later if c.subject.photo_key in photo_keys]

    async def open_operation(self, _s: Any, _p: Any, **kwargs: Any) -> uuid.UUID:
        self.calls.append('open_operation')
        self.opened.append(kwargs)
        return OP

    async def save_label_operation(self, _s: Any, _p: Any, op_id: Any, **kwargs: Any) -> None:
        self.calls.append(f'save:{kwargs["status"]}')
        self.saved.append(kwargs)

    async def get_label_operation(self, _s: Any, _p: Any, _op: Any) -> LabelOperationRow | None:
        return self.op_row

    async def lock_label_operation_status(self, _s: Any, _p: Any, _op: Any) -> str | None:
        self.calls.append('lock_operation')
        return None if self.op_row is None else self.op_row.status

    async def live_claims_of_operation(
        self, _s: Any, _op: str, *, after_claim_id: int = 0, limit: int = 1000
    ) -> list[OperationClaim]:
        self.calls.append('live_claims')
        self.afters.append(after_claim_id)
        live = [
            c for c in self.live if c.claim_id not in self.withdrawn and c.claim_id > after_claim_id
        ]
        return live[:limit]


def _favourite(photo_key: int, op_id: str) -> ClaimDraft:
    return ClaimDraft(
        ActorKind.HUMAN,
        'api',
        op_id,
        ClaimKind.FAVOURITE_SET,
        Subject(SubjectKind.PHOTO, photo_key=photo_key),
        FlagSet(value=True),
    )


def _heart_for(session: Any, op_id: str) -> Any:
    async def make() -> human.GalleryBuilder:
        return lambda seen: [_favourite(k, op_id) for k in sorted(seen.photos)]

    return make()


def _album_add_for(session: Any, op_id: str) -> Any:
    async def make() -> human.GalleryBuilder:
        return lambda seen: [
            entity.member_added(3, photo_key=k, photo_id=IMAGE, op_id=op_id)
            for k in sorted(seen.photos)
        ]

    return make()


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_locks_come_entities_then_photos_then_faces_ascending_before_any_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    subjects = human.GallerySubjects(photo_keys=(9, 2, 5), entity_keys=(4, 3), face_keys=(71, 70))
    seen = run(human.lock_gallery(fake_session(object()), PROJECT, subjects))
    assert rec.calls[:3] == ['lock_entities', 'lock_photos', 'lock_faces']
    assert rec.locked == [
        ('lock_entities', [3, 4]),
        ('lock_photos', [2, 5, 9]),
        ('lock_faces', [70, 71]),
    ]
    assert set(rec.calls[3:]) == {'photo_revisions', 'entity_revisions', 'face_refs'}
    assert dict(seen.photos) == {2: 0, 5: 0, 9: 0}
    assert seen.faces[70] == FaceRef(_face_id(70), 7)
    assert seen.missing == human.GallerySubjects()


def test_subjects_gone_meanwhile_are_reported_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    Recorder(monkeypatch, photos=(2,), entities=(), faces=())
    subjects = human.GallerySubjects(photo_keys=(2, 5), entity_keys=(3,), face_keys=(70,))
    seen = run(human.lock_gallery(fake_session(object()), PROJECT, subjects))
    assert seen.missing == human.GallerySubjects((5,), (3,), (70,))


def test_a_stale_expected_revision_is_refused_and_appends_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    rec.photo_rev[5] = 4
    with pytest.raises(human.RevisionConflictError) as refused:
        run(
            human.run_gallery_one(
                PROJECT,
                kind='annotate',
                params={},
                subjects=human.GallerySubjects(photo_keys=(5,)),
                build_for=_heart_for,
                expected_revision=3,
            )
        )
    assert (refused.value.kind, refused.value.key, refused.value.actual) == ('photo', 5, 4)
    assert 'apply_gallery' not in rec.calls
    assert rec.rolled_back == 1  # the operation row opened in the same transaction goes with it


def test_a_current_expected_revision_on_an_entity_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(monkeypatch)
    rec.entity_rev[3] = 2
    result = run(
        human.run_gallery_one(
            PROJECT,
            kind='album_add',
            params={'album': 'x'},
            subjects=human.GallerySubjects(photo_keys=(5,), entity_keys=(3,)),
            build_for=_album_add_for,
            expected_revision=2,
        )
    )
    assert result == human.GalleryOneResult(OP, 'written')
    assert rec.opened[0]['created_by'] == human.LIBRARY_ONE_WRITER
    assert rec.calls.index('open_operation') < rec.calls.index('lock_entities')
    assert rec.applied[0]['scope'].members == ((3, 5),)
    assert rec.saved[-1]['status'] == 'written'
    assert rec.saved[-1]['params']['count'] == 1


def test_run_gallery_one_leaves_no_operation_when_a_subject_is_gone_or_nothing_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch, photos=())
    gone = run(
        human.run_gallery_one(
            PROJECT,
            kind='annotate',
            params={},
            subjects=human.GallerySubjects(photo_keys=(5,)),
            build_for=_heart_for,
        )
    )
    assert gone == human.GalleryOneResult(None, 'missing')
    assert rec.rolled_back == 1

    def nothing_for(session: Any, op_id: str) -> Any:
        async def make() -> human.GalleryBuilder:
            return lambda seen: []

        return make()

    rec = Recorder(monkeypatch)
    skipped = run(
        human.run_gallery_one(
            PROJECT,
            kind='annotate',
            params={},
            subjects=human.GallerySubjects(photo_keys=(5,)),
            build_for=nothing_for,
        )
    )
    assert skipped == human.GalleryOneResult(None, 'skipped')
    assert rec.rolled_back == 1
    assert not [s for s in rec.saved if s['status'] == 'written']


class _Diag:
    def __init__(self, constraint: str) -> None:
        self.constraint_name = constraint


class _OrigError(Exception):
    def __init__(self, constraint: str) -> None:
        super().__init__(constraint)
        self.diag = _Diag(constraint)


def test_a_keyword_unique_violation_becomes_keyword_exists_and_another_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for constraint, expected in (
        ('uq_entity_state_keyword', human.KeywordExistsError),
        ('uq_other', IntegrityError),
    ):
        rec = Recorder(monkeypatch)
        rec.fail_apply = IntegrityError('INSERT', {}, _OrigError(constraint))
        with pytest.raises(expected):
            run(
                human.run_gallery_one(
                    PROJECT,
                    kind='keyword_edit',
                    params={},
                    subjects=human.GallerySubjects(entity_keys=(3,)),
                    build_for=_rename_for,
                )
            )
        assert rec.rolled_back == 1


def _rename_for(session: Any, op_id: str) -> Any:
    async def make() -> human.GalleryBuilder:
        return lambda seen: [entity.entity_named(3, name='Trips', op_id=op_id)]

    return make()


def test_a_chunk_of_more_than_a_thousand_photos_is_refused_before_any_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    subjects = human.GallerySubjects(photo_keys=tuple(range(1, 1002)))
    with pytest.raises(ValueError, match='at most 1000'):
        run(human.write_gallery_chunk(fake_session(object()), PROJECT, subjects, lambda seen: []))
    assert rec.calls == []


def test_a_bulk_act_writes_chunks_of_a_thousand_locking_the_entities_in_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    result = run(
        human.run_gallery_act(
            PROJECT,
            kind='album_add',
            params={'album': 'x'},
            photo_keys=list(range(2500, 0, -1)),
            entity_keys=[3],
            build_for=_album_add_for,
        )
    )
    assert rec.opened[0]['created_by'] == human.LIBRARY_WRITER
    photo_locks = [keys for name, keys in rec.locked if name == 'lock_photos']
    assert [len(k) for k in photo_locks] == [1000, 1000, 500]
    assert [keys for name, keys in rec.locked if name == 'lock_entities'] == [[3], [3], [3]]
    assert rec.transactions == 1 + 3 + 1  # the row, three chunks, the row written
    assert result.written == 2500
    assert result.appended == 2500
    assert rec.saved[-1]['params']['count'] == 2500
    assert 'apply' not in rec.calls


def test_a_replayed_act_appends_nothing_and_a_photo_gone_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch, photos=(1, 2))
    first = run(
        human.write_gallery_act(PROJECT, OP, params={}, photo_keys=[1, 2, 3], build_for=_heart_for)
    )
    again = run(
        human.write_gallery_act(PROJECT, OP, params={}, photo_keys=[1, 2, 3], build_for=_heart_for)
    )
    assert (first.written, first.appended) == (2, 2)
    assert (again.written, again.appended) == (2, 0)
    assert first.missing == human.GallerySubjects(photo_keys=(3,))
    keys = [[(c.op_id, c.kind, c.subject) for c in a['claims']] for a in rec.applied]
    assert keys[0] == keys[1]


def _statuses(monkeypatch: pytest.MonkeyPatch, *statuses: str) -> None:
    """The operation's row reads ``statuses`` in turn, then the last of them."""
    left = list(statuses)

    async def locked(*_args: Any) -> str:
        return left.pop(0) if len(left) > 1 else left[0]

    monkeypatch.setattr(human, 'lock_label_operation_status', locked)


@pytest.mark.parametrize('status', ['undoing', 'undone'])
def test_a_writer_writes_no_chunk_once_its_operation_is_undone(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    rec = Recorder(monkeypatch)
    _statuses(monkeypatch, 'writing', status)
    result = run(
        human.write_gallery_act(
            PROJECT, OP, params={}, photo_keys=list(range(1, 2501)), build_for=_heart_for
        )
    )
    assert result.written == 1000, 'the chunk before the undo, and nothing after it'
    assert len(rec.applied) == 1
    assert rec.saved == [], 'the row is not put back to written'


def test_a_writer_does_not_close_an_operation_undone_after_its_last_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch, photos=(1, 2))
    _statuses(monkeypatch, 'writing', 'undoing')
    run(human.write_gallery_act(PROJECT, OP, params={}, photo_keys=[1, 2], build_for=_heart_for))
    assert len(rec.applied) == 1
    assert rec.saved == []


class _EntityTable:
    """The ``entities`` table as far as ``create_entity`` reaches it: the unique wire id, a server
    default when none is given, and ``ON CONFLICT DO NOTHING``."""

    def __init__(self) -> None:
        self.rows: dict[object, int] = {}

    async def execute(self, statement: Any, _params: Any = None) -> Any:
        compiled = statement.compile(dialect=postgresql.dialect())
        if statement.is_insert:
            entity_id = compiled.params.get('entity_id') or uuid.uuid4()
            if entity_id in self.rows and 'ON CONFLICT' not in str(compiled):
                raise IntegrityError('insert', {}, Exception('uq_entities_entity_id'))
            self.rows.setdefault(entity_id, 100 + len(self.rows))
            return _Answer(self.rows[entity_id], entity_id)
        ((key, entity_id),) = (
            (self.rows[v], v) for v in compiled.params.values() if v in self.rows
        )
        return _Answer(key, entity_id)


class _Answer:
    def __init__(self, entity_key: int, entity_id: object) -> None:
        self.entity_key, self.entity_id = entity_key, entity_id

    def scalar_one(self) -> int:
        return self.entity_key

    def one(self) -> _Answer:
        return self


def test_a_resumed_act_with_a_creating_builder_creates_nothing_new(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    table = _EntityTable()

    async def new_album_for(_session: Any, op_id: str) -> human.GalleryBuilder:
        album = await entities.create_entity(fake_session(table), PROJECT, 'album', op_id=op_id)
        return lambda seen: [
            entity.member_added(album.entity_key, photo_key=k, photo_id=IMAGE, op_id=op_id)
            for k in sorted(seen.photos)
        ]

    photos = list(range(1, 2501))
    first = run(
        human.write_gallery_act(PROJECT, OP, params={}, photo_keys=photos, build_for=new_album_for)
    )
    again = run(
        human.write_gallery_act(PROJECT, OP, params={}, photo_keys=photos, build_for=new_album_for)
    )
    assert len(table.rows) == 1  # three chunks and a resume: one album
    assert (first.appended, again.appended) == (2500, 0)
    subjects = {c.subject.entity_key for a in rec.applied for c in a['claims']}
    assert subjects == set(table.rows.values())


def test_a_face_claim_refolds_the_face_by_its_locked_key(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(monkeypatch)

    def confirm_for(session: Any, op_id: str) -> Any:
        async def make() -> human.GalleryBuilder:
            return lambda seen: [
                face_builders.face_confirmed(
                    ref, person_key=3, person_entity_id=PERSON, op_id=op_id
                )
                for ref in seen.faces.values()
            ]

        return make()

    run(
        human.run_gallery_one(
            PROJECT,
            kind='face_confirm',
            params={},
            subjects=human.GallerySubjects(entity_keys=(3,), face_keys=(70,)),
            build_for=confirm_for,
        )
    )
    assert rec.applied[0]['scope'].faces == (70,)
    assert rec.applied[0]['scope'].entities == ()


def _op_row(kind: str, status: str = 'written') -> LabelOperationRow:
    from datetime import UTC, datetime

    return LabelOperationRow(
        OP, PROJECT, kind, status, {'n': 1}, 0, None, datetime(2026, 1, 1, tzinfo=UTC), 'x', None
    )


def _live(n: int) -> list[OperationClaim]:
    return [
        OperationClaim(
            claim_id=i,
            photo_key=i,
            crop_id=None,
            item_key=None,
            subject_kind='photo',
        )
        for i in range(1, n + 1)
    ] + [
        OperationClaim(
            claim_id=n + 1,
            photo_key=7,
            crop_id=None,
            item_key=None,
            subject_kind='face',
            entity_key=3,
            face_id=_face_id(70),
        )
    ]


def test_the_undo_walk_withdraws_every_live_claim_page_by_page_under_the_undone_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    rec.op_row = _op_row('annotate')
    rec.live = _live(1500)
    tally = run(human.undo_gallery_operation(PROJECT, OP))
    assert tally == human.GalleryUndoTally(OP, 1501)
    assert rec.saved[0]['status'] == 'undoing'
    assert rec.saved[-1]['status'] == 'undone'
    assert rec.saved[-1]['undone_at'] is not None
    assert [len(a['claims']) for a in rec.applied] == [1000, 501]
    assert rec.afters == [0, 1000, 1501]  # keyset: a page never rescans the withdrawn ones
    drafts = [c for a in rec.applied for c in a['claims']]
    assert {c.op_id for c in drafts} == {str(OP)}
    assert {c.kind for c in drafts} == {ClaimKind.WITHDRAW}
    assert sorted(c.withdraws_claim_id for c in drafts) == list(range(1, 1502))
    assert rec.applied[1]['scope'].faces == (70,)
    # the face's photo is locked with the page, not refolded: a face claim feeds no photo_state
    assert 7 in [keys for name, keys in rec.locked if name == 'lock_photos'][-1]
    assert 7 not in rec.applied[1]['scope'].photos
    # each page locks in the plan's order before it writes
    page_two = rec.calls[rec.calls.index('apply_gallery') + 1 :]
    assert page_two.index('lock_entities') < page_two.index('lock_photos')
    assert page_two.index('lock_photos') < page_two.index('lock_faces')
    assert page_two.index('lock_faces') < page_two.index('apply_gallery')
    assert 'apply' not in rec.calls


def test_an_undo_killed_after_a_page_resumes_with_only_what_is_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    rec.op_row = _op_row('annotate')
    rec.live = _live(1500)

    class Ctx:
        def __init__(self) -> None:
            self.pages = 0

        def cancelled(self) -> bool:
            return self.pages >= 1

        async def progress(self, *_a: Any) -> None:
            self.pages += 1

    first = run(human.undo_gallery_operation(PROJECT, OP, ctx=fake_as(JobContext, Ctx())))
    assert (first.withdrawn, first.cancelled) == (1000, True)
    assert rec.saved[-1]['status'] == 'undoing'
    rest = run(human.undo_gallery_operation(PROJECT, OP))
    assert (rest.withdrawn, rest.cancelled) == (501, False)
    again = run(human.undo_gallery_operation(PROJECT, OP))
    assert again.withdrawn == 0


def test_an_undo_withdraws_the_claims_of_a_face_that_is_gone_and_refolds_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch, faces=(71,))  # face 70 was dropped by a detector re-run
    rec.op_row = _op_row('annotate')
    rec.live = _live(3)
    tally = run(human.undo_gallery_operation(PROJECT, OP))
    assert tally == human.GalleryUndoTally(OP, 4, faces_gone=1)
    assert sorted(c.withdraws_claim_id for c in rec.applied[0]['claims']) == [1, 2, 3, 4]
    assert rec.applied[0]['scope'].faces == ()
    assert rec.applied[0]['scope'].photos == (1, 2, 3)
    assert rec.saved[-1]['status'] == 'undone'


def test_an_unknown_or_item_operation_is_refused_before_anything_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    with pytest.raises(RecordNotFoundError):
        run(human.undo_gallery_operation(PROJECT, OP))
    rec.op_row = _op_row('label')
    with pytest.raises(ValueError, match='not a library operation'):
        run(human.undo_gallery_operation(PROJECT, OP))
    assert rec.saved == []
    assert 'live_claims' not in rec.calls


def test_a_one_photo_act_is_a_single_writer_and_a_bulk_act_is_not() -> None:
    assert human.LIBRARY_ONE_WRITER in human.SINGLE_ACT_WRITERS
    assert human.LIBRARY_WRITER not in human.SINGLE_ACT_WRITERS


def test_the_scope_of_a_write_is_the_photos_entities_pairs_and_faces_it_names() -> None:
    op = str(OP)
    drafts = [
        _favourite(5, op),
        entity.member_added(3, photo_key=6, photo_id=IMAGE, op_id=op),
        entity.entity_cover_set(4, photo_key=6, photo_id=IMAGE, op_id=op),
        face_builders.face_rejected(
            FaceRef(_face_id(70), 7), person_key=3, person_entity_id=PERSON, op_id=op
        ),
    ]
    scope = gallery_scope(drafts, face_keys={_face_id(70): 70})
    assert scope == GalleryScope(photos=(5,), entities=(4,), members=((3, 6),), faces=(70,))
    withdrawn = [
        OperationClaim(1, 6, None, None, subject_kind='entity', entity_key=3),
        OperationClaim(2, None, None, None, subject_kind='entity', entity_key=4),
        OperationClaim(3, 5, None, None, subject_kind='media'),
    ]
    assert gallery_scope((), withdrawn) == GalleryScope(
        photos=(5,), entities=(3, 4), members=((3, 6),)
    )


def test_an_item_claim_or_an_unkeyed_face_never_enters_a_gallery_write() -> None:
    with pytest.raises(ValueError, match='never folds items'):
        gallery_scope((), [OperationClaim(1, 5, 'ab' * 16, 9, subject_kind='item')])
    face = face_builders.face_confirmed(
        FaceRef(_face_id(70), 7), person_key=3, person_entity_id=PERSON, op_id=str(OP)
    )
    with pytest.raises(ValueError, match='has no key'):
        gallery_scope([face])


def _later(draft: ClaimDraft) -> Claim:
    return commit(draft, claim_id=900, at=dt.datetime(2026, 12, 1, tzinfo=dt.UTC))


OTHER_OP = '00000000-0000-4000-8000-0000000000bb'


def test_a_queued_act_leaves_what_the_person_changed_after_asking_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    rec.later = [_later(builders.favourite_set(2, value=False, op_id=OTHER_OP))]
    result = run(
        human.write_gallery_act(PROJECT, OP, params={}, photo_keys=(1, 2, 3), build_for=_heart_for)
    )
    assert [c.subject.photo_key for c in rec.applied[0]['claims']] == [1, 3]
    assert result.written == 2
    assert rec.asked == [(str(OP), [1, 2, 3])]


def test_a_later_change_of_another_mark_does_not_stop_a_queued_act(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    rec.later = [_later(builders.pick_set(2, value='reject', op_id=OTHER_OP))]
    run(human.write_gallery_act(PROJECT, OP, params={}, photo_keys=(2,), build_for=_heart_for))
    assert [c.subject.photo_key for c in rec.applied[0]['claims']] == [2]


def test_a_queued_bulk_act_counts_only_the_photos_it_still_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    rec.later = [_later(builders.favourite_set(2, value=False, op_id=OTHER_OP))]

    async def marks(*_args: Any) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(photo_acts, 'lock_photos', rec.lock_photos)
    monkeypatch.setattr(photo_acts, 'photo_marks', marks)
    act = photo_acts.annotate_of({'favourite': True})
    tally = run(photo_acts.write_photo_chunk(fake_session(object()), PROJECT, act, [1, 2], OP))
    assert (tally.photos, dict(tally.changes)) == (1, {'favourite': 1})
