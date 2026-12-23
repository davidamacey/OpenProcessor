"""A person's edits through the service: name, hide, cover, merge, split, a yes and a no on a face.

Pending the wave run (``db`` marker). The counts are checked against a GROUP BY over ``face_state``
(ruling K4); every write is one operation the library's undo takes back; a stale revision is 409; a
person under a forget is 409 ``in_use``. The last tests prove the people lock: a merge never holds a
row lock while it waits, so a grouping chunk that holds the faces never meets a lock cycle.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import re
import uuid
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces
from sqlalchemy import text

from src.core.exceptions import RequestRejectedError
from src.db.repos import person_faces as repo
from src.db.repos.entities import lock_entities
from src.db.repos.faces import lock_faces
from src.db.repos.gallery_state import store_face_states
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_people import (
    FaceActRequest,
    FaceMoveRequest,
    FaceSelect,
    PeopleMergeRequest,
    PersonPatch,
    SplitRequest,
)
from src.services.face_identity.grouping import (
    chunks,
    people_analysers,
    plan_people,
    read_decisions,
    read_world,
    write_chunk,
)
from src.services.library.people import edits, face_choice
from src.services.record.human import undo_gallery_operation


_GROUP_BY = (
    'SELECT person_entity_key, count(DISTINCT f.photo_key) FROM face_state fs '
    'JOIN faces f ON f.face_key = fs.face_key '
    "WHERE fs.person_entity_key IS NOT NULL AND fs.person_state IN ('assigned', 'confirmed') "
    'GROUP BY 1'
)


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _wire(w: PeopleWorld, key: int) -> str:
    return str(w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', key)[0][0])


def _face_wire(w: PeopleWorld, face: int) -> str:
    return to_wire(w.sql('SELECT face_id FROM faces WHERE face_key = %s', face)[0][0])


def _call(w: PeopleWorld, call: Any) -> Any:
    with w.bound():
        return asyncio.run(call)


def _refused(w: PeopleWorld, call: Any) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as raised:
        _call(w, call)
    return raised.value


def _counts_are_group_by(w: PeopleWorld, persons: list[int]) -> None:
    grouped = dict(w.sql(_GROUP_BY))
    stored = dict(w.sql("SELECT entity_key, member_count FROM entity_state WHERE kind = 'person'"))
    assert {p: stored[p] for p in persons} == {p: int(grouped.get(p, 0)) for p in persons}


def _two_people(w: PeopleWorld) -> tuple[int, int, list[int], list[int]]:
    ada, bea = w.person(), w.person()
    of_ada = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    of_bea = put_faces(w, [(look(1), n) for n in (4, 5)])
    for face in of_ada:
        w.assign(face, ada)
    for face in of_bea:
        w.assign(face, bea)
    return ada, bea, of_ada, of_bea


def _undo(w: PeopleWorld, op_id: str) -> None:
    _call(w, undo_gallery_operation(w.project, uuid.UUID(op_id)))


def _op_id(w: PeopleWorld, kind: str) -> str:
    rows = w.sql(
        'SELECT id FROM label_operations WHERE project_id = %s AND kind = %s', w.project, kind
    )
    return str(rows[0][0])


# --- name, hide, cover ------------------------------------------------------------------------


@pytest.mark.db
def test_a_person_is_named_hidden_and_given_a_cover_and_every_edit_checks_the_revision(
    world: PeopleWorld,
) -> None:
    w = world
    ada, _bea, of_ada, of_bea = _two_people(w)
    person = _wire(w, ada)
    shown = _call(
        w, edits.edit_person(w.project, person, PersonPatch(name=' Ada  L ', expected_revision=0))
    )
    assert (shown.name, shown.state, shown.revision) == ('Ada L', 'named', 1)
    again = _call(
        w, edits.edit_person(w.project, person, PersonPatch(name='Ada L', expected_revision=1))
    )
    assert again.revision == 1  # nothing to change: no claim, no operation
    assert (
        w.sql(
            "SELECT count(*) FROM label_operations WHERE project_id = %s AND kind = 'person_edit'",
            w.project,
        )[0][0]
        == 1
    )
    stale = _refused(
        w, edits.edit_person(w.project, person, PersonPatch(hidden=True, expected_revision=0))
    )
    assert (stale.status_code, stale.detail['error']) == (409, 'revision_conflict')
    hidden = _call(
        w, edits.edit_person(w.project, person, PersonPatch(hidden=True, expected_revision=1))
    )
    assert (hidden.hidden, hidden.state) == (True, 'hidden')
    cover = _face_wire(w, of_ada[2])
    covered = _call(
        w,
        edits.edit_person(w.project, person, PersonPatch(cover_face_id=cover, expected_revision=2)),
    )
    assert covered.cover_url is not None
    assert re.search(rf'/library/faces/{cover}/thumbnail\?c=[0-9a-f]{{12}}$', covered.cover_url)
    stranger = _face_wire(w, of_bea[0])
    refused = _refused(
        w,
        edits.edit_person(
            w.project, person, PersonPatch(cover_face_id=stranger, expected_revision=3)
        ),
    )
    assert refused.status_code == 422  # a cover is one of the person's own faces
    name_op = w.sql(
        "SELECT id FROM label_operations WHERE project_id = %s AND kind = 'person_edit' "
        'ORDER BY created_at LIMIT 1',
        w.project,
    )
    _undo(w, str(name_op[0][0]))
    assert w.sql('SELECT name FROM entity_state WHERE entity_key = %s', ada)[0][0] is None


@pytest.mark.db
def test_an_edit_of_a_person_under_a_forget_or_a_deleted_one_is_refused(world: PeopleWorld) -> None:
    w = world
    ada, bea, *_ = _two_people(w)
    w.forget(ada)
    for call in (
        edits.edit_person(w.project, _wire(w, ada), PersonPatch(name='X', expected_revision=0)),
        edits.merge_people(
            w.project,
            PeopleMergeRequest(
                person_ids=[_wire(w, bea)],
                into_person_id=_wire(w, ada),
                expected_revisions={_wire(w, bea): 0, _wire(w, ada): 0},
            ),
        ),
    ):
        refused = _refused(w, call)
        assert (refused.status_code, refused.detail['error']) == (409, 'in_use')
    gone = _wire(w, bea)
    w.delete_person(bea)
    missing = _refused(
        w, edits.edit_person(w.project, gone, PersonPatch(name='X', expected_revision=0))
    )
    assert missing.status_code == 404


# --- merge ------------------------------------------------------------------------------------


@pytest.mark.db
def test_a_merge_moves_the_faces_and_counts_and_its_undo_gives_them_back(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, of_ada, of_bea = _two_people(w)
    request = PeopleMergeRequest(
        person_ids=[_wire(w, ada)],
        into_person_id=_wire(w, bea),
        expected_revisions={_wire(w, ada): 0, _wire(w, bea): 0},
    )
    merged = _call(w, edits.merge_people(w.project, request))
    assert (merged.person_id, merged.photo_count, merged.face_count) == (_wire(w, bea), 5, 5)
    assert [w.state(f) for f in of_ada] == [(bea, 'assigned')] * 3
    _counts_are_group_by(w, [ada, bea])
    _undo(w, _op_id(w, 'person_merge'))
    assert [w.state(f) for f in of_ada] == [(ada, 'assigned')] * 3
    assert [w.state(f) for f in of_bea] == [(bea, 'assigned')] * 2
    _counts_are_group_by(w, [ada, bea])


@pytest.mark.db
def test_a_merge_checks_every_revision_and_a_chain_resolves_to_its_end(world: PeopleWorld) -> None:
    w = world
    ada, bea, *_ = _two_people(w)
    cy = w.person()
    (face,) = put_faces(w, [(look(2), 6)])
    w.assign(face, cy)
    _call(
        w, edits.edit_person(w.project, _wire(w, bea), PersonPatch(name='Bea', expected_revision=0))
    )
    stale = _refused(
        w,
        edits.merge_people(
            w.project,
            PeopleMergeRequest(
                person_ids=[_wire(w, ada)],
                into_person_id=_wire(w, bea),
                expected_revisions={_wire(w, ada): 0, _wire(w, bea): 0},  # bea is at 1 now
            ),
        ),
    )
    assert (stale.status_code, stale.detail['error']) == (409, 'revision_conflict')
    assert w.sql('SELECT merged_into FROM entity_state WHERE entity_key = %s', ada)[0][0] is None
    step = PeopleMergeRequest(
        person_ids=[_wire(w, ada)],
        into_person_id=_wire(w, bea),
        expected_revisions={_wire(w, ada): 0, _wire(w, bea): 1},
    )
    _call(w, edits.merge_people(w.project, step))
    # ada is merged into bea; merging "ada" into cy merges its live end, bea
    chain = PeopleMergeRequest(
        person_ids=[_wire(w, ada)],
        into_person_id=_wire(w, cy),
        expected_revisions={_wire(w, ada): 1, _wire(w, cy): 0},
    )
    end = _call(w, edits.merge_people(w.project, chain))
    assert end.person_id == _wire(w, cy)
    assert w.sql('SELECT merged_into FROM entity_state WHERE entity_key = %s', bea)[0][0] == cy
    _counts_are_group_by(w, [ada, bea, cy])


def _regroup(w: PeopleWorld) -> None:
    """One grouping run over the library, chunk by chunk, as the job writes it."""
    assert w.record.lock_key is not None
    lock_key = w.record.lock_key

    async def read(session):
        decisions = await read_decisions(session, w.project)
        world = await read_world(session, w.project, decisions)
        return plan_people(world, decisions.closed), await people_analysers(session)

    plan, analysers = w.run(read)
    for chunk in chunks(plan.faces):
        w.run(lambda s, c=chunk: write_chunk(s, w.project, lock_key, plan, c, analysers))


@pytest.mark.db
def test_the_undo_of_a_merge_after_a_grouping_run_gives_the_faces_back(world: PeopleWorld) -> None:
    w = world
    ada, bea, of_ada, of_bea = _two_people(w)
    request = PeopleMergeRequest(
        person_ids=[_wire(w, ada)],
        into_person_id=_wire(w, bea),
        expected_revisions={_wire(w, ada): 0, _wire(w, bea): 0},
    )
    _call(w, edits.merge_people(w.project, request))
    _regroup(w)
    _undo(w, _op_id(w, 'person_merge'))
    assert [w.state(f) for f in of_ada] == [(ada, 'assigned')] * 3
    assert [w.state(f) for f in of_bea] == [(bea, 'assigned')] * 2
    _counts_are_group_by(w, [ada, bea])


# --- a yes, a no, a split --------------------------------------------------------------------


@pytest.mark.db
def test_confirm_and_reject_move_faces_and_counts_and_undo_takes_them_back(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, of_ada, of_bea = _two_people(w)
    person = _wire(w, bea)
    confirmed = _call(
        w,
        edits.decide_faces(
            w.project, person, FaceActRequest(face_ids=[_face_wire(w, of_ada[0])]), confirm=True
        ),
    )
    assert (confirmed.n_faces, confirmed.person_id) == (1, person)
    assert w.state(of_ada[0]) == (bea, 'confirmed')
    _counts_are_group_by(w, [ada, bea])
    _regroup(w)  # a run keeps a confirmed face where the person put it
    assert w.state(of_ada[0]) == (bea, 'confirmed')
    rejected = _call(
        w,
        edits.decide_faces(
            w.project, person, FaceActRequest(face_ids=[_face_wire(w, of_bea[0])]), confirm=False
        ),
    )
    assert rejected.n_faces == 1
    assert w.state(of_bea[0])[0] != bea
    _regroup(w)
    assert w.state(of_bea[0])[0] != bea  # never added back
    _counts_are_group_by(w, [ada, bea])
    _undo(w, confirmed.op_id)
    assert w.state(of_ada[0]) == (ada, 'assigned')
    _counts_are_group_by(w, [ada, bea])
    unknown = _refused(
        w,
        edits.decide_faces(
            w.project, person, FaceActRequest(face_ids=[str(uuid.uuid4())]), confirm=True
        ),
    )
    assert unknown.status_code == 404


@pytest.mark.db
def test_a_split_makes_a_new_person_of_the_faces_and_a_run_keeps_it(world: PeopleWorld) -> None:
    w = world
    ada, _bea, of_ada, of_bea = _two_people(w)
    moved = of_ada[:2]
    done = _call(
        w,
        edits.split_person(
            w.project,
            _wire(w, ada),
            SplitRequest(face_ids=[_face_wire(w, f) for f in moved], new_name='Ada (child)'),
        ),
    )
    new = done.new_person
    assert (new.name, new.photo_count, new.face_count) == ('Ada (child)', 2, 2)
    assert (done.person.photo_count, done.person.face_count) == (1, 1)
    new_key = w.sql(
        'SELECT entity_key FROM entities WHERE entity_id = %s', uuid.UUID(new.person_id)
    )[0][0]
    assert [w.state(f) for f in moved] == [(new_key, 'confirmed')] * 2
    _regroup(w)
    assert [w.state(f) for f in moved] == [(new_key, 'confirmed')] * 2
    _counts_are_group_by(w, [ada, new_key])
    not_hers = _refused(
        w,
        edits.split_person(
            w.project,
            _wire(w, ada),
            SplitRequest(face_ids=[_face_wire(w, of_ada[0]), _face_wire(w, of_bea[0])]),
        ),
    )
    assert not_hers.status_code == 422
    _undo(w, _op_id(w, 'person_split'))
    assert [w.state(f)[0] for f in moved] == [ada, ada]
    _counts_are_group_by(w, [ada, new_key])


# --- the people lock ---------------------------------------------------------------------------


def _merge_request(w: PeopleWorld, ada: int, bea: int) -> PeopleMergeRequest:
    return PeopleMergeRequest(
        person_ids=[_wire(w, ada)],
        into_person_id=_wire(w, bea),
        expected_revisions={_wire(w, ada): 0, _wire(w, bea): 0},
    )


@pytest.mark.db
@pytest.mark.parametrize('undo', [False, True], ids=['merge', 'undo of a merge'])
def test_a_merge_waits_for_the_people_lock_without_a_row_lock_so_a_grouping_chunk_never_deadlocks(
    world: PeopleWorld, undo: bool
) -> None:
    # The chunk holds the people lock and the faces, then asks for the entity rows and rewrites the
    # counts. A merge that took its entity locks before the people lock would hold ada's row and
    # wait for the chunk's faces: a lock cycle. This one waits first, holding nothing.
    w = world
    ada, bea, of_ada, _ = _two_people(w)
    merge = _merge_request(w, ada, bea)
    if undo:
        _call(w, edits.merge_people(w.project, merge))
    op_id = _op_id(w, 'person_merge') if undo else ''

    def act() -> Any:
        if undo:
            return _undo(w, op_id)
        return _call(w, edits.merge_people(w.project, merge))

    async def chunk(pool: concurrent.futures.Executor) -> concurrent.futures.Future[Any]:
        async with _session(w) as session:
            await session.execute(text("SET LOCAL lock_timeout = '3s'"))
            assert w.record.lock_key is not None
            await repo.lock_person_assign(session, w.record.lock_key, wait=True)
            locked = await lock_faces(session, of_ada)
            # only now: a merge started earlier can finish before this session holds the lock
            future = pool.submit(caller.run, act)
            with pytest.raises(concurrent.futures.TimeoutError):
                future.result(timeout=2)  # the merge is waiting for the people lock
            await lock_entities(session, [ada, bea])  # the chunk's next step: no cycle
            await store_face_states(session, w.project, locked)
            await session.execute(
                text('UPDATE entity_state SET member_count = member_count WHERE entity_key = :k'),
                {'k': ada},
            )
        return future

    caller = contextvars.copy_context()  # the merge thread is not bound to the project by the chunk
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        with w.bound():
            future = asyncio.run(chunk(pool))
        future.result(timeout=60)
    merged_into = w.sql('SELECT merged_into FROM entity_state WHERE entity_key = %s', ada)[0][0]
    assert merged_into == (None if undo else bea)
    _counts_are_group_by(w, [ada, bea])


def _session(w: PeopleWorld) -> Any:
    class Scoped:
        async def __aenter__(self) -> Any:
            self.session = async_session_factory()()
            self.tx = project_tx(self.session, w.project)
            return await self.tx.__aenter__()

        async def __aexit__(self, *exc: Any) -> None:
            await self.tx.__aexit__(*exc)
            await self.session.close()

    return Scoped()


@pytest.mark.db
def test_a_merge_and_grouping_chunks_on_one_person_both_finish_with_consistent_counts(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, *_ = _two_people(w)
    (extra,) = put_faces(w, [(look(0), 9)])  # new: the run assigns it to ada's person (or its end)
    merge = _merge_request(w, ada, bea)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        regroup = pool.submit(contextvars.copy_context().run, _regroup, w)
        merged = pool.submit(
            contextvars.copy_context().run, lambda: _call(w, edits.merge_people(w.project, merge))
        )
        regroup.result(timeout=120)
        merged.result(timeout=120)
    ends = {
        p
        for p, *_ in w.sql(
            'SELECT person_entity_key FROM face_state WHERE person_entity_key IS NOT NULL'
        )
    }
    assert w.state(extra)[0] in ends
    _counts_are_group_by(w, [ada, bea])
    assert w.sql('SELECT merged_into FROM entity_state WHERE entity_key = %s', ada)[0][0] == bea


# --- bulk faces: a whole list, a dry run, a move ----------------------------------------------


def _suggested_of_ada(w: PeopleWorld, n: int = 4) -> tuple[int, int, list[int]]:
    """Ada holds one face; ``n`` more are suggested to her (the review band); Bea holds two."""
    ada, bea, _of_ada, _of_bea = _two_people(w)
    near = put_faces(w, [(look(2), 10 + i) for i in range(n)])
    for face in near:
        w.assign(face, ada, state='suggested')
    return ada, bea, near


def _operations(w: PeopleWorld) -> int:
    return w.sql('SELECT count(*) FROM label_operations WHERE project_id = %s', w.project)[0][0]


@pytest.mark.db
def test_a_dry_run_counts_the_faces_and_writes_nothing(world: PeopleWorld) -> None:
    w = world
    ada, _bea, near = _suggested_of_ada(w)
    before = _operations(w)
    seen = _call(
        w,
        edits.decide_faces(
            w.project,
            _wire(w, ada),
            FaceActRequest(select=FaceSelect(source='suggestions'), dry_run=True),
            confirm=True,
        ),
    )
    assert (seen.n_faces, seen.n_photos, seen.n_skipped, seen.dry_run, seen.op_id) == (
        4, 4, 0, True, None,
    )  # fmt: skip
    assert [w.state(f) for f in near] == [(ada, 'suggested')] * 4
    assert _operations(w) == before


@pytest.mark.db
def test_a_whole_list_is_confirmed_in_one_operation_less_the_faces_turned_off(
    world: PeopleWorld,
) -> None:
    w = world
    ada, _bea, near = _suggested_of_ada(w)
    off = _face_wire(w, near[0])
    done = _call(
        w,
        edits.decide_faces(
            w.project,
            _wire(w, ada),
            FaceActRequest(
                select=FaceSelect(source='suggestions', except_face_ids=[off]), expected_count=3
            ),
            confirm=True,
        ),
    )
    assert (done.n_faces, done.dry_run) == (3, False)
    assert [w.state(f) for f in near[1:]] == [(ada, 'confirmed')] * 3
    assert w.state(near[0]) == (ada, 'suggested')
    ops = w.sql(
        "SELECT params FROM label_operations WHERE project_id = %s AND kind = 'face_confirm'",
        w.project,
    )
    assert len(ops) == 1  # one operation for the whole list
    assert (ops[0][0]['decision'], ops[0][0]['n_faces'], ops[0][0]['by']) == (
        'confirmed',
        3,
        'list',
    )
    _undo(w, done.op_id)
    assert [w.state(f) for f in near] == [(ada, 'suggested')] * 4


@pytest.mark.db
def test_a_list_that_changed_since_the_dry_run_is_409_and_writes_nothing(
    world: PeopleWorld,
) -> None:
    w = world
    ada, _bea, near = _suggested_of_ada(w)
    before = _operations(w)
    stale = _refused(
        w,
        edits.decide_faces(
            w.project,
            _wire(w, ada),
            FaceActRequest(select=FaceSelect(source='suggestions'), expected_count=5),
            confirm=True,
        ),
    )
    assert stale.status_code == 409
    assert _operations(w) == before
    assert [w.state(f) for f in near] == [(ada, 'suggested')] * 4


@pytest.mark.db
def test_a_list_over_the_bound_is_refused_not_cut(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    ada, _bea, near = _suggested_of_ada(w)
    monkeypatch.setattr(face_choice, 'MAX_FACES', 3)
    refused = _refused(
        w,
        edits.decide_faces(
            w.project,
            _wire(w, ada),
            FaceActRequest(select=FaceSelect(source='suggestions'), dry_run=True),
            confirm=True,
        ),
    )
    assert refused.status_code == 422
    assert [w.state(f) for f in near] == [(ada, 'suggested')] * 4


@pytest.mark.db
def test_a_list_never_holds_a_face_another_person_confirmed_or_a_locked_photo(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, near = _suggested_of_ada(w)
    w.claim(near[0], bea, 'face_confirmed')  # Bea's own now: no longer one of Ada's suggestions
    # a locked photo is always hidden too (ck_photo_state_locked_hidden): the list leaves it out either way
    w.sql('UPDATE photo_state SET locked = true, hidden = true WHERE photo_key = %s', w.photo(11))
    seen = _call(
        w,
        edits.decide_faces(
            w.project,
            _wire(w, ada),
            FaceActRequest(select=FaceSelect(source='suggestions'), dry_run=True),
            confirm=True,
        ),
    )
    assert seen.n_faces == 2
    done = _call(
        w,
        edits.decide_faces(
            w.project,
            _wire(w, ada),
            FaceActRequest(select=FaceSelect(source='suggestions'), expected_count=2),
            confirm=True,
        ),
    )
    assert done.n_faces == 2
    assert w.state(near[0]) == (bea, 'confirmed')
    assert w.state(near[1]) == (ada, 'suggested')  # on the locked photo: untouched


@pytest.mark.db
def test_a_yes_on_a_face_the_person_already_confirmed_writes_nothing(world: PeopleWorld) -> None:
    w = world
    ada, _bea, of_ada, _of_bea = _two_people(w)
    w.claim(of_ada[0], ada, 'face_confirmed')
    before = _operations(w)
    answer = _call(
        w,
        edits.decide_faces(
            w.project, _wire(w, ada), FaceActRequest(face_ids=[_face_wire(w, of_ada[0])]),
            confirm=True,
        ),
    )  # fmt: skip
    assert (answer.n_faces, answer.n_skipped, answer.op_id) == (0, 1, None)
    assert _operations(w) == before


@pytest.mark.db
def test_a_move_takes_faces_to_another_person_for_good_and_undo_gives_them_back(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, near = _suggested_of_ada(w)
    done = _call(
        w,
        edits.move_faces(
            w.project,
            _wire(w, ada),
            FaceMoveRequest(
                into_person_id=_wire(w, bea),
                select=FaceSelect(source='suggestions'),
                expected_count=4,
            ),
        ),
    )
    assert (done.n_faces, done.person_id) == (4, _wire(w, bea))
    assert [w.state(f) for f in near] == [(bea, 'confirmed')] * 4
    _regroup(w)
    assert [w.state(f) for f in near] == [(bea, 'confirmed')] * 4
    _counts_are_group_by(w, [ada, bea])
    ops = w.sql(
        "SELECT params FROM label_operations WHERE project_id = %s AND kind = 'face_confirm'",
        w.project,
    )
    assert (ops[0][0]['decision'], ops[0][0]['into']) == ('moved', _wire(w, bea))
    _undo(w, done.op_id)
    assert [w.state(f) for f in near] == [(ada, 'suggested')] * 4


@pytest.mark.db
def test_a_move_refuses_a_face_the_person_does_not_hold_and_the_same_person(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, of_ada, of_bea = _two_people(w)
    stranger = _refused(
        w,
        edits.move_faces(
            w.project,
            _wire(w, ada),
            FaceMoveRequest(
                into_person_id=_wire(w, bea),
                face_ids=[_face_wire(w, of_ada[0]), _face_wire(w, of_bea[0])],
            ),
        ),
    )
    assert stranger.status_code == 422
    same = _refused(
        w,
        edits.move_faces(
            w.project,
            _wire(w, ada),
            FaceMoveRequest(into_person_id=_wire(w, ada), face_ids=[_face_wire(w, of_ada[0])]),
        ),
    )
    assert same.status_code == 422
    assert [w.state(f) for f in of_ada] == [(ada, 'assigned')] * 3
