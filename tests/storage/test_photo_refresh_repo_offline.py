"""The refresh statements with no database: what each one says and what a call sends.

``tests/db/test_photo_refresh_plans.py`` reads its plan (pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from sqlalchemy.dialects import postgresql

from src.db.repos import photo_refresh as repo
from src.db.repos.library_files import STORED_COLUMNS
from src.domain.photo_refresh import CLEAR_CONDITION, CLEARED_TABLES, REFRESH_POLICY


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')
ALL_SCOPES = {'text_written': [7, 9], 'geometry_changed': [7, 9]}
NOW = dt.datetime(2026, 12, 4, tzinfo=dt.UTC)


CONTENT = repo.PhotoContent(
    imohash=b'\x01' * 16,
    content_sha256=b'\x02' * 32,
    size_bytes=3,
    width=4,
    height=5,
    frame=6,
    decode_route='jpeg',
    source_version='9:3',
    ingest_run_tag='run',
    ingest_job_id=None,
    ingest_request_id='req',
)


class _Rows(list[Any]):
    def __init__(self, rows: list[Any], rowcount: int) -> None:
        super().__init__(rows)
        self.rowcount = rowcount


class _Session:
    """Records each statement and its parameters; answers ``rows`` to a read and ``rowcount`` to a write."""

    def __init__(self, rows: list[Any] | None = None, rowcount: int = 1) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.rows = rows or []
        self.rowcount = rowcount

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self.calls.append((statement, params or {}))
        return _Rows(self.rows, self.rowcount)


def _sql(statement: Any) -> str:
    return str(
        statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': False})
    )


def _db(session: _Session) -> AsyncSession:
    return cast('AsyncSession', session)


@pytest.mark.asyncio
async def test_the_folder_files_page_is_a_keyset_after_the_last_key() -> None:
    row = SimpleNamespace(
        source_id=uuid.UUID(int=1), file_key='/a\x1f1:2', image_id='ab' * 16, updated_at=NOW
    )
    session = _Session([row])
    after = (uuid.UUID(int=0), '')

    page = await repo.folder_files_page(_db(session), PROJECT, after, 500)

    assert page == [repo.IngestedFile(uuid.UUID(int=1), '/a\x1f1:2', 'ab' * 16, NOW)]
    params = session.calls[0][1]
    assert (params['after_source'], params['after_file'], params['n']) == (after[0], '', 500)
    text = str(repo.FOLDER_FILES_SQL)
    assert 'OFFSET' not in text
    assert (
        'f.source_id >= :after_source AND (f.source_id > :after_source OR f.file_key > :after_file)'
        in text
    )
    assert 'ORDER BY f.source_id, f.file_key LIMIT :n' in text


def test_the_content_write_sets_the_new_content_and_the_run_and_nothing_that_is_kept() -> None:
    text = str(repo.UPDATE_CONTENTS_SQL)
    assigned = set(re.findall(r'(\w+) = ', text.split(' SET ')[1].split(' FROM ', maxsplit=1)[0]))
    assert assigned == {
        'imohash', 'content_sha256', 'size_bytes', 'width', 'height', 'frame', 'decode_route',
        'source_version', 'source_state', 'added_xid', 'ingest_run_tag', 'ingest_job_id',
        'ingest_request_id',
    }  # fmt: skip
    assert 'added_xid = pg_current_xact_id()' in text, 'a refreshed photo re-enters the rules walk'
    assert 'p.project_id = :project AND p.photo_key = v.photo_key' in text


@pytest.mark.asyncio
async def test_the_contents_of_a_group_are_one_statement_with_the_arrays_in_photo_key_order() -> (
    None
):
    session = _Session(rowcount=2)

    await repo.update_photo_contents(_db(session), PROJECT, [(9, CONTENT), (7, CONTENT)])

    ((statement, params),) = session.calls
    assert statement is repo.UPDATE_CONTENTS_SQL
    assert params['keys'] == [7, 9], 'one row-lock order for every group'
    assert params['shas'] == [CONTENT.content_sha256] * 2
    assert params['versions'] == ['9:3', '9:3']


@pytest.mark.asyncio
async def test_a_content_write_that_reaches_fewer_photos_is_an_error_not_a_refresh_that_wrote_less() -> (
    None
):
    with pytest.raises(LookupError):
        await repo.update_photo_contents(
            _db(_Session(rowcount=1)), PROJECT, [(7, CONTENT), (9, CONTENT)]
        )
    await repo.update_photo_contents(_db(_Session(rowcount=1)), PROJECT, [(7, CONTENT)])
    session = _Session()
    await repo.update_photo_contents(_db(session), PROJECT, [])
    assert session.calls == []


@pytest.mark.asyncio
async def test_the_reread_is_one_read_of_the_stored_columns_by_primary_key() -> None:
    statement = repo.reread_statement(PROJECT, [9, 7])
    assert [c.name for c in statement.selected_columns] == [
        *(c.name for c in STORED_COLUMNS),
        'storage_key',
    ]
    assert 'photos.photo_key = ANY' in _sql(statement)
    session = _Session()
    assert await repo.reread_for_refresh(_db(session), PROJECT, []) == {}
    assert (
        await repo.reread_for_refresh(_db(session), PROJECT, [7]) == {}
    )  # a photo that is gone is absent
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_a_refresh_clears_what_the_old_pixels_made_one_statement_each_in_order() -> None:
    session = _Session()

    await repo.clear_refreshed(_db(session), PROJECT, [9, 7, 9], ['meanings'], scopes=ALL_SCOPES)

    assert [c[0] for c in session.calls] == list(repo.CLEAR_STATEMENTS.values())
    for statement, params in session.calls:
        assert params['keys'] == [7, 9], 'every statement takes all the photos, sorted'
        if statement is repo.CLEAR_EDGES_SQL:
            assert params['kinds'] == ['meanings']
            assert params['project'] == PROJECT
    assert session.calls[-1][0] is repo.CLEAR_LEDGER_SQL, 'the ledger goes last'


@pytest.mark.asyncio
async def test_with_no_pixel_edge_kinds_no_edge_is_deleted_and_no_photos_clear_nothing() -> None:
    session = _Session()
    await repo.clear_refreshed(
        _db(session), PROJECT, [7], [], scopes={'text_written': [7], 'geometry_changed': [7]}
    )
    assert repo.CLEAR_EDGES_SQL not in [c[0] for c in session.calls]
    assert len(session.calls) == len(repo.CLEAR_STATEMENTS) - 1
    empty = _Session()
    await repo.clear_refreshed(_db(empty), PROJECT, [], ['meanings'], scopes={})
    assert empty.calls == []


def test_the_tables_cleared_are_exactly_the_ones_the_policy_clears() -> None:
    assert set(repo.CLEAR_STATEMENTS) == CLEARED_TABLES, (
        'a table the policy rederives by deletion needs a statement, and a statement needs the policy'
    )
    assert {t for t in CLEARED_TABLES if REFRESH_POLICY[t] != 'rederive'} == {'detections'}


def test_a_statement_exists_for_no_table_the_policy_keeps() -> None:
    for table in repo.CLEAR_STATEMENTS:
        assert REFRESH_POLICY[table] in {'rederive', 'follow'}, table
        assert re.fullmatch(
            rf'DELETE FROM {table}( e)? WHERE .*', str(repo.CLEAR_STATEMENTS[table])
        ), table


def test_the_deletes_keep_what_a_refresh_must_not_remove() -> None:
    assert 'import_id IS NULL' in str(repo.CLEAR_DETECTIONS_SQL)
    assert 'item_key IS NULL' in str(repo.CLEAR_PHOTO_TEXT_SQL)
    edges = str(repo.CLEAR_EDGES_SQL)
    assert "subject_kind = 'photo'" in edges
    assert 'a.kind = ANY(:kinds)' in edges
    for statement in repo.CLEAR_STATEMENTS.values():
        assert 'photo_key = ANY(:keys)' in str(statement) or 'subject_key = ANY(:keys)' in str(
            statement
        )


@pytest.mark.asyncio
async def test_the_gaps_of_subjects_are_forgotten_in_one_statement() -> None:
    session = _Session()
    spaces = [uuid.UUID(int=1), uuid.UUID(int=2)]

    await repo.forget_gaps(_db(session), spaces, [9, 7, 9])

    ((statement, params),) = session.calls
    assert statement is repo.FORGET_GAPS_SQL
    assert params == {'spaces': spaces, 'keys': [7, 9]}
    await repo.forget_gaps(_db(session), [], [7])
    await repo.forget_gaps(_db(session), spaces, [])
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_the_gaps_of_the_boxes_of_items_are_forgotten_in_one_statement() -> None:
    session = _Session()
    spaces = [uuid.UUID(int=3)]

    await repo.forget_box_gaps(_db(session), spaces, [5, 4, 5])

    ((statement, params),) = session.calls
    assert statement is repo.FORGET_BOX_GAPS_SQL
    assert params == {'spaces': spaces, 'items': [4, 5]}
    await repo.forget_box_gaps(_db(session), [], [4])
    await repo.forget_box_gaps(_db(session), spaces, [])
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_the_faces_of_a_batch_are_one_read_with_the_kind_of_each_faces_analyser() -> None:
    row = SimpleNamespace(
        photo_key=7,
        face_key=3,
        face_id=uuid.UUID(int=5),
        bbox=[0.1, 0.2, 0.3, 0.4],
        kind='face_drawn',
    )
    session = _Session([row])

    faces = await repo.faces_of_photos(_db(session), PROJECT, [9, 7])

    assert faces == [repo.PhotoFace(7, 3, uuid.UUID(int=5), (0.1, 0.2, 0.3, 0.4), 'face_drawn')]
    ((statement, params),) = session.calls
    assert statement is repo.FACES_OF_PHOTOS_SQL
    assert params == {'project': PROJECT, 'keys': [7, 9]}
    text = str(statement)
    assert 'video_frame_key IS NULL' in text, "a video's faces are not a photo's"
    assert 'a.kind' in text
    assert 'a.kind =' not in text, 'every kind comes back: the rule tells them apart'
    assert await repo.faces_of_photos(_db(_Session()), PROJECT, []) == []


@pytest.mark.asyncio
async def test_faces_are_deleted_with_what_names_them_and_their_state_cascades() -> None:
    session = _Scripted(
        [[SimpleNamespace(face_key=3), SimpleNamespace(face_key=9)]]
    )  # the faces still there

    await repo.delete_faces(_db(session), PROJECT, [9, 3, 9])

    statements = [str(c[0]) for c in session.calls]
    delete = [c for c in session.calls if c[0] is repo.DELETE_FACES_SQL]
    assert [c[1] for c in delete] == [{'project': PROJECT, 'keys': [3, 9]}]
    assert 'FOR NO KEY UPDATE' in _sql(session.calls[0][0]), 'the faces are held first (rank 7)'
    assert any('entity_edges' in text for text in statements), 'what names a face goes with it'


@pytest.mark.asyncio
async def test_no_faces_delete_nothing() -> None:
    session = _Session()
    await repo.delete_faces(_db(session), PROJECT, [])
    assert session.calls == []


@pytest.mark.asyncio
async def test_the_held_items_are_counted_per_photo_in_one_read() -> None:
    session = _Session([SimpleNamespace(photo_key=7, n=2)])

    counts = await repo.held_item_counts(_db(session), [9, 7], [5, 3, 5])

    assert counts == {7: 2}
    ((statement, params),) = session.calls
    assert statement is repo.HELD_ITEMS_SQL
    assert params == {'keys': [7, 9], 'found': [3, 5]}
    assert await repo.held_item_counts(_db(_Session()), [], [1]) == {}


@pytest.mark.asyncio
async def test_text_and_detections_are_cleared_only_for_the_photos_that_replace_them() -> None:
    session = _Session()

    await repo.clear_refreshed(
        _db(session),
        PROJECT,
        [7, 8, 9],
        [],
        scopes={'text_written': [8], 'geometry_changed': [9, 7]},
    )

    keys = {c[0]: c[1]['keys'] for c in session.calls}
    assert keys[repo.CLEAR_PHOTO_TEXT_SQL] == [8], 'only the photo whose new answer carries text'
    assert keys[repo.CLEAR_DETECTIONS_SQL] == [7, 9], 'only the photos that were cropped or turned'
    for statement in (repo.CLEAR_PLACES_SQL, repo.CLEAR_LEDGER_SQL, repo.CLEAR_KEEP_OUT_SQL):
        assert keys[statement] == [7, 8, 9], 'what the ledger rebuilds is cleared for every photo'


@pytest.mark.asyncio
async def test_a_table_whose_replacement_is_not_written_is_not_cleared() -> None:
    session = _Session()

    await repo.clear_refreshed(
        _db(session), PROJECT, [7], [], scopes={'text_written': [], 'geometry_changed': []}
    )

    sent = [c[0] for c in session.calls]
    assert repo.CLEAR_PHOTO_TEXT_SQL not in sent
    assert repo.CLEAR_DETECTIONS_SQL not in sent
    assert repo.CLEAR_LEDGER_SQL in sent


def test_every_cleared_table_says_when_it_is_cleared() -> None:
    assert set(CLEAR_CONDITION) == CLEARED_TABLES
    assert set(CLEAR_CONDITION.values()) <= {'ledger', 'text_written', 'geometry_changed'}
    assert {t for t, c in CLEAR_CONDITION.items() if c != 'ledger'} == {'detections', 'text_lines'}


class _Scripted(_Session):
    """Answers each call from ``answers`` in turn (an empty list when it runs out)."""

    def __init__(self, answers: list[list[Any]]) -> None:
        super().__init__()
        self.answers = answers

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self.calls.append((statement, params or {}))
        return _Rows(self.answers.pop(0) if self.answers else [], 1)


@pytest.mark.asyncio
async def test_the_persons_that_held_the_deleted_faces_are_read_first_and_recounted_last() -> None:
    session = _Scripted(
        [
            [SimpleNamespace(face_key=3), SimpleNamespace(face_key=9)],  # the faces still there
            [SimpleNamespace(person_entity_key=6), SimpleNamespace(person_entity_key=5)],
        ]
    )

    await repo.delete_faces(_db(session), PROJECT, [9, 3])

    statements = [c[0] for c in session.calls]
    read = statements.index(repo.PERSONS_OF_FACES_SQL)
    delete = statements.index(repo.DELETE_FACES_SQL)
    assert read < delete, 'the persons are read while the faces still have their state'
    assert delete == len(statements) - 2, 'the recount follows the delete, last'
    assert 'UPDATE entity_state' in str(statements[-1])
    assert session.calls[-1][1]['persons'] == [5, 6]


@pytest.mark.asyncio
async def test_faces_that_held_no_person_recount_nothing() -> None:
    session = _Scripted([[SimpleNamespace(face_key=3)], []])

    await repo.delete_faces(_db(session), PROJECT, [3])

    assert not any('UPDATE entity_state' in str(c[0]) for c in session.calls)


def test_a_refresh_reopens_every_ledger_kind_not_a_list_of_them() -> None:
    """The motion-photo read and every analyser added later keep a ledger row; a kind named in a list would be
    forgotten by the next one, and the photo would keep the verdict of its old bytes (live: ek14-v, 5 Dec)."""
    sql = ' '.join(str(repo.CLEAR_LEDGER_SQL).lower().split())

    assert sql == 'delete from analysis_ledger where photo_key = any(:keys)'


@pytest.mark.asyncio
async def test_a_refreshed_photos_derived_motion_clip_leaves_its_rows_and_no_other_member() -> None:
    session = _Session()

    await repo.clear_derived_motion(_db(session), {9: 'b' * 32, 7: 'a' * 32}, project_key=12)

    assert [stmt for stmt, _ in session.calls] == [
        repo.CLEAR_MOTION_FILES_SQL,
        repo.CLEAR_MOTION_CLIPS_SQL,
    ]
    for _, params in session.calls:
        assert params['keys'] == [7, 9], 'one row-lock order for every group'
        assert params['clips'] == [
            f'store/projects/12/derived/thumbs/{"a" * 32}/motion.mp4',
            f'store/projects/12/derived/thumbs/{"b" * 32}/motion.mp4',
        ], 'only the clip the front derived: an Apple Live Photo member has another key'
    files = str(repo.CLEAR_MOTION_FILES_SQL)
    assert "role = 'motion'" in files
    assert 'pf.storage_key = v.storage_key' in files, (
        'the key is matched exactly, never by a prefix'
    )


@pytest.mark.asyncio
async def test_no_photos_clear_no_motion_rows() -> None:
    session = _Session()

    await repo.clear_derived_motion(_db(session), {}, project_key=12)

    assert session.calls == []
