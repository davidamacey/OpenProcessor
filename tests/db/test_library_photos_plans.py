"""Plans of lane L-A2's reads (pending the wave run: needs PostgreSQL 18 and about 100,000 photos).

Each case runs the statement the repository sends (the module's own constant, so a changed query is the
one planned) against a library seeded by ``_library_photos_seed`` beside a neighbour's rows. The planner
keeps its defaults. Every detail statement loads by the photo's key, every summary count reads a summary
or the index named in the lane card, and no plan holds a sequential scan of ``photo_state``,
``analysis_ledger`` or another large table the statement reaches.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import _library_photos_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, app_plan_with_bodies
from _site_plan import capturing, check_captured, undone_session
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import library_photo_reads as reads, photo_provenance
from src.domain.client_names import CLIENT_NAME_KEY
from src.domain.tallies import UNDATED_BUCKET


pytestmark = pytest.mark.db

# (name of the statement constant, the constant, index the plan names or None for a tiny summary, tables never read by a sequential scan)
CASES: tuple[tuple[str, Any, str | None, tuple[str, ...]], ...] = (
    ('SHOWN_SQL', reads.SHOWN_SQL, 'sum_timeline', ('photo_state',)),
    ('STORED_SQL', reads.STORED_SQL, 'sum_photos', ('photo_state', 'photos')),
    ('VIDEO_TRACK_SQL', reads.VIDEO_TRACK_SQL, None, ('photo_state',)),
    ('FAVOURITES_SQL', reads.FAVOURITES_SQL, 'ix_photo_state_favourite', ('photo_state',)),
    ('ALBUMS_SQL', reads.ALBUMS_SQL, 'ix_entity_state_list', ('entity_state',)),
    ('PLACES_SQL', reads.PLACES_SQL, 'ix_photo_places_filter', ('photo_places',)),
    (
        'LEDGER_OPEN_SQL',
        reads.LEDGER_OPEN_SQL,
        'ix_analysis_ledger_open',
        ('analysis_ledger', 'photos'),
    ),
    ('VIDEO_ROWS_SQL', reads.VIDEO_ROWS_SQL, 'ix_library_videos_size', ('library_videos',)),
    ('BASE_SQL', reads.BASE_SQL, 'pk_photo_state', ('photos', 'photo_capture', 'photo_state')),
    ('OBJECTS_SQL', reads.OBJECTS_SQL, 'ix_item_state_photo_rank', ('item_state',)),
    ('TEXT_READ_SQL', reads.TEXT_READ_SQL, None, ('analysis_ledger',)),
    ('MOTION_REASON_SQL', reads.MOTION_REASON_SQL, None, ('analysis_ledger',)),
    (
        'COLLECTIONS_SQL',
        reads.COLLECTIONS_SQL,
        'ix_membership_state_subject',
        ('membership_state',),
    ),
    ('SIGNALS_SQL', reads.SIGNALS_SQL, None, ('photo_signals',)),
    ('TRACK_SQL', reads.TRACK_SQL, 'ix_media_tracks_span', ('media_tracks',)),
    ('PLACE_SQL', reads.PLACE_SQL, None, ('photo_places',)),
    ('FACES_SQL', reads.FACES_SQL, 'ix_faces_photo_key', ('faces',)),
    ('MERGE_ENDS_SQL', reads.MERGE_ENDS_SQL, None, ('entity_state',)),
    ('FILES_SQL', reads.FILES_SQL, None, ('photo_files',)),
    ('ROLE_FILES_SQL', reads.ROLE_FILES_SQL, None, ('photo_files',)),
    ('IMAGE_PRESENT_SQL', reads.IMAGE_PRESENT_SQL, 'uq_photos_image_id', ('photos',)),
    ('TEXT_LINES_SQL', reads.TEXT_LINES_SQL, 'ix_text_lines_photo_key', ('text_lines',)),
    (
        'IMAGE_PRESENT_UNLOCKED_SQL',
        reads.IMAGE_PRESENT_UNLOCKED_SQL,
        'uq_photos_image_id',
        ('photos', 'photo_state'),
    ),
)


def _psycopg(statement: Any) -> str:
    """The text of a bound ``text()`` statement with psycopg placeholders."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = seed.seed_library_photos(conn)
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s AND photo_key %% 4 = 0 '
            'ORDER BY photo_key DESC LIMIT 1',
            (project,),
        )
    ]
    image = conn.execute('SELECT image_id FROM photos WHERE photo_key = %s', (keys[0],)).fetchone()
    entities = [
        r[0]
        for r in conn.execute(
            'SELECT entity_key FROM entities WHERE project_id = %s ORDER BY entity_key LIMIT 3',
            (project,),
        )
    ]
    return {
        'project': str(project),
        'key': keys[0],
        'image_id': str(image[0]) if image else None,
        'entities': entities,
    }


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield (
            conn,
            {
                'project': uuid.UUID(handle['project']),
                'key': handle['key'],
                'image_id': uuid.UUID(handle['image_id']) if handle['image_id'] else uuid.uuid4(),
                'keys': handle['entities'],
                'kinds': ['face_detector', 'face_grouping'],
                'role': 'sidecar',
                'undated': UNDATED_BUCKET,
                'shown': 0,
                't': '2020-06-01T00:30:00',
                'max_depth': reads.MERGE_CHAIN_MAX,
                'cap': 200,
                'name_key': CLIENT_NAME_KEY,
            },
        )


def explain(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    plan = app_explain(conn, 'EXPLAIN ' + _psycopg(statement), params)
    return '\n'.join(r[0] for r in plan.fetchall())


@pytest.mark.parametrize(('name', 'statement', 'index', 'no_seq'), CASES, ids=[c[0] for c in CASES])
def test_each_read_uses_its_index_and_never_scans_its_large_table(
    planner, name: str, statement: Any, index: str | None, no_seq: tuple[str, ...]
) -> None:
    conn, params = planner
    if 'public.op_' in str(statement):
        # a definer function reads the index for the bound project: its body's plan is read too
        plan = app_plan_with_bodies(conn, _psycopg(statement), params, project=params['project'])
    else:
        plan = explain(conn, statement, params)
    if index is not None:
        assert index in plan, f'{index} is not used:\n{plan}'
    for table in no_seq:
        assert f'Seq Scan on {table}' not in plan, plan
        assert f'Parallel Seq Scan on {table}' not in plan, plan


def test_every_statement_of_the_module_has_a_case() -> None:
    constants = {n for n in dir(reads) if n.endswith('_SQL')}
    assert constants == {c[0] for c in CASES}, sorted(constants ^ {c[0] for c in CASES})


def test_the_id_the_presence_probe_derives_is_the_id_ingest_derives(planner) -> None:
    from src.services.near_duplicates.content_key import content_image_id

    conn, _ = planner
    digest = bytes(range(16))
    sql = f'SELECT {reads._id_of("imohash")} FROM (SELECT %s::bytea AS imohash) p'
    assert conn.execute(sql, (digest,)).fetchone()[0] == uuid.UUID(content_image_id(digest.hex()))


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_place_count_under_a_view_reads_the_places_index_and_the_state_key(
    planner,
) -> None:
    conn, params = planner
    with capturing() as recorder:
        async with undone_session(params['project']) as session:
            recorder.step(
                'places in a view', ('ix_photo_places_filter', 'ix_photo_places_project_id')
            )
            await reads.place_count_where(session, params['project'], ['s.hidden = false'], {})
    check_captured(conn, recorder, project=params['project'], large={'photo_places'})


@pytest.fixture(scope='module')
def imported(planner):
    """Twenty imports of a thousand photos each, beside the combine rows of the library."""
    conn, params = planner
    imports = [uuid.uuid4() for _ in range(20)]
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id) '
        "SELECT photo_key, project_id, 'import', (%s::uuid[])[1 + (n %% 20)] FROM ("
        'SELECT photo_key, project_id, row_number() OVER (ORDER BY photo_key) AS n FROM photos '
        'WHERE project_id = %s AND photo_key %% 5 = 1 LIMIT 20000) p',
        (imports, params['project']),
    )
    conn.execute('RESET session_replication_role')
    conn.execute('VACUUM ANALYZE photo_provenance')
    return conn, params, imports[0]


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_provenance_functions_write_by_the_source_key_and_undo_by_the_import(
    imported,
) -> None:
    conn, params, import_id = imported
    project = params['project']
    fresh = conn.execute(
        'SELECT p.photo_key FROM photos p WHERE p.project_id = %s AND p.photo_key %% 5 = 2 '
        'ORDER BY p.photo_key LIMIT 1',
        (project,),
    ).fetchone()
    assert fresh is not None
    with capturing() as capture:
        async with undone_session(project) as session:
            capture.step('a source is stored', None)
            await photo_provenance.insert_provenance(
                session,
                project,
                [photo_provenance.NewProvenance(photo_key=fresh[0], kind='combine')],
            )
            capture.step(
                'the rows of an import are undone',
                ('ix_photo_provenance_import_walk', 'ix_photo_provenance_import_id'),
            )
            await photo_provenance.delete_import_provenance(session, project, import_id)
    check_captured(conn, capture, project=project, large={'photo_provenance'})
