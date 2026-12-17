"""A folder file edited in place is the same photo, on PostgreSQL (``docs/design/changed_file_same_photo_plan.md``).

The commit group of ingest, as ``tests/db/test_library_face_work_invariant.py`` runs it, with the photo at the key
resolved as a refresh: the photo keeps its ``photo_key``, ``image_id`` and the person's claims, takes the new
content and version, has what the old pixels made deleted and written again, and its content findings resolved.
The whole scenario through the folder scan and a bulk run is the wave's live row.

Pending the wave run: ``.venv/bin/python -m pytest -m db tests/library/test_changed_file_same_photo.py -q --no-cov``.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from sqlalchemy import text

from src.config.project_context import bind_project
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.faces import lock_faces
from src.db.repos.faces_drawn import DrawnFace, drawn_analyser, insert_face
from src.db.repos.gallery_state import store_face_states
from src.db.repos.library_files import StoredAtKey, stored_at_keys
from src.db.repos.library_health import NewFinding, upsert_findings
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain.content_ref import ContentRef
from src.domain.embedding_spaces import Role, Target
from src.domain.embedding_state import EMBEDDED
from src.domain.photo_refresh import file_version, refreshed_face_id
from src.services.curation import ingest_index
from src.services.curation.ingest_index import ImageContext, PreparedImage, commit_group
from src.services.curation.ingest_library import LibraryAnswer
from src.services.curation.ingest_models import ERROR_KIND_CHANGED_MEANWHILE
from src.services.curation.item_doc import DetectedItem
from src.services.near_duplicates.content_key import content_image_id
from src.services.projects.registry import ProjectRegistry, set_project_registry
from tests.db.test_library_face_work_invariant import CONTEXT, DETECTOR, _read, _service
from tests.projects.conftest import aseed_project


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.record.apply import FoldContext


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

KEY = 'source/lib/a.jpg'
OLD_NS, NEW_NS = 1_000_000_000_000_000_000, 1_700_000_000_000_000_000


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A library made as a real one is (its spaces and vector tables), bound."""

    async def _context(_session: Any, _project: Any) -> FoldContext:
        return CONTEXT

    monkeypatch.setattr(ingest_index, 'fold_context', _context)

    async def _make() -> Any:
        record = await aseed_project(
            f'samephoto{uuid.uuid4().hex[:8]}', vector_tables=True, kind='library'
        )
        async with async_session_factory()() as session, deployment_tx(session, 'dims'):
            spaces = await list_spaces(session, record.id, live_only=True)
        return record, {s.target: s.dim for s in spaces if s.role is Role.PRIMARY}

    record, dims = asyncio.run(_make())
    registry = ProjectRegistry()
    set_project_registry(registry)
    asyncio.run(registry.ensure_fresh())
    with bind_project(record):
        yield SimpleNamespace(record=record, dims=dims)


def _unit(dim: int, at: int) -> list[float]:
    return [1.0 if i == at else 0.0 for i in range(dim)]


def _library(
    boxes: Sequence[tuple[float, float, float, float]],
    face_dim: int,
    vectors: Sequence[Sequence[float]] | None = None,
) -> LibraryAnswer:
    """The engine's answer about the faces of the photo: one face per box (none: the branch ran and found none),
    with the embeddings given (all alike by default)."""
    n = len(boxes)
    faces = {
        'face_boxes': [list(b) for b in boxes],
        'face_landmarks': [[0.5] * 10] * n,
        'face_scores': [0.9] * n,
        'face_quality': [0.8] * n,
        'face_sharpness': [1.0] * n,
        'face_embeddings': [list(v) for v in vectors] if vectors else [[0.5] * face_dim] * n,
    }
    return LibraryAnswer(faces, None, 'done')


def _prepared(
    data: bytes,
    dims: dict[Target, int],
    *,
    mtime_ns: int,
    refresh: StoredAtKey | None = None,
    image_id: str | None = None,
    key: str = KEY,
    size: tuple[int, int] = (400, 300),
    boxes: Sequence[tuple[float, float, float, float]] = (),
    library: LibraryAnswer | None = None,
) -> PreparedImage:
    """One decoded folder photo of ``data`` at ``key``; with ``refresh`` it is the edit of that stored photo."""
    content = replace(ContentRef.of_bytes(data), mtime_ns=mtime_ns)
    item = DetectedItem(
        bbox_pixel=(10.0, 10.0, 50.0, 60.0),
        score=0.9,
        class_id=1,
        class_name='car',
        box_detector=DETECTOR[0],
        box_detector_version=DETECTOR[1],
    )
    item.pe_embedding = np.full(dims[Target.ITEM], 0.5, np.float32)
    item.embedding_state = EMBEDDED
    ctx = ImageContext(
        image_id=image_id or content_image_id(content.imohash),
        image_path='/lib/a.jpg',
        created=True,
        refresh=refresh,
        source_version=file_version(mtime_ns, content.size),
        width=size[0],
        height=size[1],
        imohash=content.imohash,
        content=content,
        source='folder',
        gpu_frame=cast(
            'Any',
            SimpleNamespace(
                frame=1,
                storage_key=key,
                photo_size=(size[0], size[1]),
                grid_key='grid.jpg',
                thumbhash=b'th',
                library=library or _library(boxes, dims[Target.FACE]),
            ),
        ),
        decode_route='gpu',
    )
    return PreparedImage(
        ctx,
        [item],
        [uuid.uuid4().hex],
        [[0.1, 0.1, 0.2, 0.2]],
        100.0,
        [50.0],
        np.full(dims[Target.FRAME], 0.25, np.float32),
        [],
    )


async def _stored(record: Any, key: str = KEY) -> list[StoredAtKey]:
    async with async_session_factory()() as session, project_tx(session, record.id):
        return (await stored_at_keys(session, record.id, [key])).get(key, [])


def _row(record: Any) -> Any:
    [row] = asyncio.run(
        _read(
            text(
                'SELECT photo_key, image_id, content_sha256, size_bytes, source_version, source_state, '
                'added_xid::text::bigint AS xid FROM photos WHERE project_id = :p AND storage_key = :k'
            ).bindparams(k=KEY),
            record.id,
        )
    )
    return row


def _ledger(record: Any) -> set[tuple[str, str]]:
    rows = asyncio.run(
        _read(
            text(
                'SELECT l.kind, l.state FROM analysis_ledger l JOIN photos p USING (photo_key) '
                'WHERE p.project_id = :p AND p.storage_key = :k'
            ).bindparams(k=KEY),
            record.id,
        )
    )
    return {(r[0], r[1]) for r in rows}


def _first(library: Any, data: bytes) -> Any:
    [outcome] = asyncio.run(
        commit_group(_service(), [_prepared(data, library.dims, mtime_ns=OLD_NS)])
    )
    assert outcome.result.status == 'success'
    return _row(library.record)


def test_an_edit_in_place_keeps_the_photo_and_its_claims_and_takes_the_new_content(
    library: Any,
) -> None:
    before = _first(library, b'edit-old')
    record = library.record
    asyncio.run(_plant_state(record, before.photo_key))
    [stored] = asyncio.run(_stored(record))
    edited = b'edit-new'

    [outcome] = asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    edited, library.dims, mtime_ns=NEW_NS, refresh=stored, image_id=stored.image_id
                )
            ],
        )
    )

    after = _row(record)
    assert outcome.result.status == 'success'
    assert outcome.result.refreshed is True
    assert outcome.result.image_id == stored.image_id
    assert (after.photo_key, str(after.image_id).replace('-', '')) == (
        before.photo_key,
        stored.image_id,
    )
    assert bytes(after.content_sha256) == bytes.fromhex(ContentRef.of_bytes(edited).sha256)
    assert after.size_bytes == len(edited)
    assert after.source_version == file_version(NEW_NS, len(edited))
    assert after.source_state == 'present'
    assert after.xid > before.xid, 'the photo re-enters the rules walk by (added_xid, photo_key)'
    assert asyncio.run(_count(record, 'claims')) == 1, 'a person claim is never touched'
    assert asyncio.run(_count(record, 'photos')) == 1, 'one photo at the key'
    assert not asyncio.run(_open_findings(record)), 'no content finding is left open'


def test_a_refresh_leaves_the_ledger_a_new_photo_gets(library: Any) -> None:
    before = _first(library, b'ledger-old')
    new_photo = _ledger(library.record)
    [stored] = asyncio.run(_stored(library.record))

    asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'ledger-new',
                    library.dims,
                    mtime_ns=NEW_NS,
                    refresh=stored,
                    image_id=stored.image_id,
                )
            ],
        )
    )

    assert _ledger(library.record) == new_photo
    assert before.photo_key == _row(library.record).photo_key


def test_a_refresh_whose_photo_was_refreshed_meanwhile_is_told_to_retry(library: Any) -> None:
    _first(library, b'race-old')
    [stale] = asyncio.run(_stored(library.record))
    asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'race-one',
                    library.dims,
                    mtime_ns=NEW_NS,
                    refresh=stale,
                    image_id=stale.image_id,
                )
            ],
        )
    )

    [late] = asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'race-two',
                    library.dims,
                    mtime_ns=NEW_NS + 1,
                    refresh=stale,
                    image_id=stale.image_id,
                )
            ],
        )
    )

    assert (late.result.status, late.result.error_kind) == ('failed', ERROR_KIND_CHANGED_MEANWHILE)
    assert bytes(_row(library.record).content_sha256) == bytes.fromhex(
        ContentRef.of_bytes(b'race-one').sha256
    )


def test_two_never_seen_versions_of_a_path_in_one_group_leave_one_photo(library: Any) -> None:
    outcomes = asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(b'twin-one', library.dims, mtime_ns=OLD_NS),
                _prepared(b'twin-two', library.dims, mtime_ns=NEW_NS),
            ],
        )
    )

    assert sorted(o.result.status for o in outcomes) == ['failed', 'success']
    [failed] = [o for o in outcomes if o.result.status == 'failed']
    assert failed.result.error_kind == ERROR_KIND_CHANGED_MEANWHILE
    assert asyncio.run(_count(library.record, 'photos')) == 1


async def _plant_state(record: Any, photo_key: int) -> None:
    """A person's claim on the photo and an open content finding about it."""
    async with async_session_factory()() as session, project_tx(session, record.id):
        await session.execute(
            text(
                'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, photo_key, '
                "payload) VALUES (:p, 'human', 'api', :op, 'favourite_set', 'photo', :k, "
                '\'{"value": true}\'::jsonb)'
            ),
            {'p': record.id, 'op': uuid.uuid4(), 'k': photo_key},
        )
        await upsert_findings(
            session,
            record.id,
            None,
            [NewFinding('checksum_mismatch', KEY, photo_key, {})],
        )


async def _count(record: Any, table: str) -> int:
    async with async_session_factory()() as session, project_tx(session, record.id):
        return int(
            (
                await session.execute(
                    text(f'SELECT count(*) FROM {table} WHERE project_id = :p'),  # nosec B608  a test's table name
                    {'p': record.id},
                )
            ).scalar_one()
        )


async def _open_findings(record: Any) -> list[Any]:
    async with async_session_factory()() as session, project_tx(session, record.id):
        rows = await session.execute(
            text(
                'SELECT finding_key FROM library_health_findings WHERE project_id = :p AND kind IN '
                "('checksum_mismatch', 'missing_original') AND resolved_at IS NULL"
            ),
            {'p': record.id},
        )
        return list(rows.all())


FACE = (0.1, 0.1, 0.3, 0.4)


def _faces(record: Any) -> list[Any]:
    return asyncio.run(
        _read(
            text(
                'SELECT f.face_key, f.face_id, a.kind, f.bbox FROM faces f JOIN analysers a '
                'ON a.analyser_id = f.analyser_id JOIN photos p USING (photo_key) '
                'WHERE p.project_id = :p ORDER BY f.face_key'
            ),
            record.id,
        )
    )


async def _draw(record: Any, photo_key: int) -> uuid.UUID:
    """A face a person drew on the photo, which no refresh may delete."""
    face_id = uuid.uuid4()
    async with async_session_factory()() as session, project_tx(session, record.id):
        analyser = await drawn_analyser(session)
        await insert_face(
            session,
            record.id,
            analyser,
            DrawnFace(face_id, photo_key, (0.5, 0.5, 0.7, 0.7), None, None, None, None, 50),
        )
    return face_id


def test_a_refresh_keeps_a_face_its_new_box_overlaps_and_a_persons_drawn_face(library: Any) -> None:
    [first] = asyncio.run(
        commit_group(
            _service(), [_prepared(b'faces-old', library.dims, mtime_ns=OLD_NS, boxes=[FACE])]
        )
    )
    [stored] = asyncio.run(_stored(library.record))
    drawn = asyncio.run(_draw(library.record, _row(library.record).photo_key))
    [machine] = [f for f in _faces(library.record) if f.kind == 'face_detector']
    moved = (0.11, 0.11, 0.31, 0.41)

    [outcome] = asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'faces-new',
                    library.dims,
                    mtime_ns=NEW_NS,
                    refresh=stored,
                    image_id=stored.image_id,
                    boxes=[moved],
                )
            ],
        )
    )

    after = _faces(library.record)
    assert (first.result.status, outcome.result.status) == ('success', 'success')
    kept = [f for f in after if f.kind == 'face_detector']
    assert [(f.face_key, f.face_id) for f in kept] == [(machine.face_key, machine.face_id)]
    assert list(kept[0].bbox) == pytest.approx(list(moved), abs=1e-6), 'the box is the new one'
    assert [f.face_id for f in after if f.kind == 'face_drawn'] == [drawn]
    assert outcome.result.human_geometry_kept == 0, 'the geometry is kept'


def test_a_crop_replaces_the_machine_faces_and_leaves_a_persons_face_where_it_was(
    library: Any,
) -> None:
    dim = library.dims[Target.FACE]
    asyncio.run(
        commit_group(
            _service(), [_prepared(b'crop-old', library.dims, mtime_ns=OLD_NS, boxes=[FACE])]
        )
    )
    [stored] = asyncio.run(_stored(library.record))
    drawn = asyncio.run(_draw(library.record, _row(library.record).photo_key))
    [machine] = [f for f in _faces(library.record) if f.kind == 'face_detector']

    [outcome] = asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'crop-new',
                    library.dims,
                    mtime_ns=NEW_NS,
                    refresh=stored,
                    image_id=stored.image_id,
                    size=(200, 300),
                    library=_library(
                        [FACE], dim, [_unit(dim, 1)]
                    ),  # not the face the old photo held
                )
            ],
        )
    )

    after = _faces(library.record)
    machines = [f for f in after if f.kind == 'face_detector']
    assert machine.face_key not in {f.face_key for f in machines}, 'no face looks like an old one'
    assert [f.face_id for f in machines] == [
        refreshed_face_id(stored.image_id, ContentRef.of_bytes(b'crop-new').sha256, 0)
    ]
    assert [f.face_id for f in after if f.kind == 'face_drawn'] == [drawn], 'a drawn face stays'
    assert outcome.result.human_geometry_kept == 1


def test_a_failed_face_branch_leaves_the_old_faces_where_they_were(library: Any) -> None:
    asyncio.run(
        commit_group(
            _service(), [_prepared(b'branch-old', library.dims, mtime_ns=OLD_NS, boxes=[FACE])]
        )
    )
    [stored] = asyncio.run(_stored(library.record))
    before = _faces(library.record)

    [outcome] = asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'branch-new',
                    library.dims,
                    mtime_ns=NEW_NS,
                    refresh=stored,
                    image_id=stored.image_id,
                    library=LibraryAnswer(None, None, 'failed', 'engine said so'),
                )
            ],
        )
    )

    assert outcome.result.status == 'success'
    assert [(f.face_key, f.face_id) for f in _faces(library.record)] == [
        (f.face_key, f.face_id) for f in before
    ], 'no answer about faces is not an answer of no faces'


async def _person(record: Any) -> int:
    """A person (an entity of kind ``person`` with its state row)."""
    async with async_session_factory()() as session, project_tx(session, record.id):
        key = (
            await session.execute(
                text(
                    "INSERT INTO entities (project_id, kind) VALUES (:p, 'person') RETURNING entity_key"
                ),
                {'p': record.id},
            )
        ).scalar_one()
        await session.execute(
            text(
                'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at) '
                "VALUES (:k, :p, 'person', 'active', 1, now())"
            ),
            {'k': key, 'p': record.id},
        )
    return int(key)


async def _confirm(record: Any, face_key: int, person: int, kind: str = 'face_confirmed') -> None:
    """A person's decision about a face, and the face refolded."""
    async with async_session_factory()() as session, project_tx(session, record.id):
        await session.execute(
            text(
                'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
                "subject_face_id, subject_entity_key, payload) SELECT f.project_id, 'human', 'api', :kind, "
                "'face', f.photo_key, f.face_id, :person, jsonb_build_object('person_entity_id', "
                '(SELECT entity_id::text FROM entities WHERE entity_key = :person)) FROM faces f '
                'WHERE f.face_key = :face'
            ),
            {'kind': kind, 'person': person, 'face': face_key},
        )
        await store_face_states(session, record.id, await lock_faces(session, [face_key]))


def _member_count(record: Any, person: int) -> int:
    [(n,)] = asyncio.run(
        _read(
            text('SELECT member_count FROM entity_state WHERE entity_key = :k').bindparams(
                k=person
            ),
            record.id,
        )
    )
    return int(n)


def test_a_deleted_face_lowers_the_photo_count_of_the_person_who_held_it(library: Any) -> None:
    keys = [f'source/lib/p{n}.jpg' for n in range(3)]
    for n, key in enumerate(keys):
        asyncio.run(
            commit_group(
                _service(),
                [
                    _prepared(
                        f'count-{n}'.encode(), library.dims, mtime_ns=OLD_NS, boxes=[FACE], key=key
                    )
                ],
            )
        )
    person = asyncio.run(_person(library.record))
    for face in _faces(library.record):
        asyncio.run(_confirm(library.record, face.face_key, person))
    assert _member_count(library.record, person) == 3
    [stored] = asyncio.run(_stored(library.record, keys[0]))

    asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'count-new',
                    library.dims,
                    mtime_ns=NEW_NS,
                    refresh=stored,
                    image_id=stored.image_id,
                    key=keys[0],
                    library=_library([], library.dims[Target.FACE]),
                )
            ],
        )
    )

    assert _member_count(library.record, person) == 2, (
        'her photo with the deleted face no longer counts'
    )


def _states(record: Any) -> dict[Any, Any]:
    rows = asyncio.run(
        _read(
            text(
                'SELECT f.face_id, fs.person_state, fs.person_entity_key FROM faces f '
                'JOIN face_state fs USING (face_key) JOIN photos p USING (photo_key) '
                'WHERE p.project_id = :p'
            ),
            record.id,
        )
    )
    return {r.face_id: r for r in rows}


def test_after_a_crop_a_confirmed_face_keeps_its_person_and_a_rejected_one_stays_rejected(
    library: Any,
) -> None:
    dim = library.dims[Target.FACE]
    seen, false_positive = _unit(dim, 0), _unit(dim, 1)
    other = (0.5, 0.5, 0.8, 0.9)
    asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'crop-people-old',
                    library.dims,
                    mtime_ns=OLD_NS,
                    library=_library([FACE, other], dim, [seen, false_positive]),
                )
            ],
        )
    )
    [stored] = asyncio.run(_stored(library.record))
    person = asyncio.run(_person(library.record))
    face, wrong = _faces(library.record)
    asyncio.run(_confirm(library.record, face.face_key, person))
    asyncio.run(_confirm(library.record, wrong.face_key, person, 'face_rejected'))

    asyncio.run(
        commit_group(
            _service(),
            [
                _prepared(
                    b'crop-people-new',
                    library.dims,
                    mtime_ns=NEW_NS,
                    refresh=stored,
                    image_id=stored.image_id,
                    size=(200, 300),
                    library=_library(
                        [other, FACE], dim, [false_positive, seen]
                    ),  # the crop reorders them
                )
            ],
        )
    )

    states = _states(library.record)
    assert set(states) == {face.face_id, wrong.face_id}, (
        'both faces were matched by what they look like'
    )
    assert (states[face.face_id].person_state, states[face.face_id].person_entity_key) == (
        'confirmed',
        person,
    ), 'the confirmed face keeps its person'
    assert states[wrong.face_id].person_state != 'confirmed', (
        'the rejected face is not given to her'
    )
