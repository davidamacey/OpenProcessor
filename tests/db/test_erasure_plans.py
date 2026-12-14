"""Plans of the erasure runner's statements (lane ER-a; pending the wave run: PostgreSQL 18, 200,000 photos).

Each case plans the statement the repository sends (read from ``src/db/repos/erasure.py``, so a changed
statement is the one planned) on lane GF's library (``_library_gf_seed``: 200,000 photos with their state,
claims, edges, memberships and files, beside a neighbour), plus the rows the runner reaches that the seed
lacks: source files of every photo (revision 0019b's ``ix_ingest_source_files_image``) and faces with a
person on one in five, and an import ledger with provenance for every photo. The planner keeps its
defaults (ruling 8). A chunk statement by subject key uses its index, never a sequential scan of its
large table.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import _library_gf_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _library_seed import unchecked_loading
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import erasure, erasure_purges


pytestmark = pytest.mark.db

FACES = 100_000
TEXT_LINES = 2_000
PERSON_EVERY = 5


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index that must appear, large table, statement)
CASES: tuple[tuple[str, str, str, str], ...] = (
    ('trash page', 'ix_photo_state_trashed', 'photo_state', _psycopg(erasure._TRASHED_PAGE)),
    ('still trashed', 'ix_photo_state_trashed', 'photo_state', _psycopg(erasure._STILL_TRASHED)),
    ('lock photos', 'pk_photos', 'photos', _psycopg(erasure._LOCK_PHOTOS)),
    ('chunk rows', 'pk_photo_files', 'photo_files', _psycopg(erasure._CHUNK_ROWS)),
    ('edges of the chunk', 'ix_entity_edges_subject', 'entity_edges', _psycopg(erasure._EXPLICIT['entity_edges'])),
    ('source files of the chunk', 'ix_ingest_source_files_image', 'ingest_source_files', _psycopg(erasure._EXPLICIT['ingest_source_files'])),
    ('duplicate verdicts', 'ix_claims_dup_verdict', 'claims', _psycopg(erasure._EXPLICIT['claims'])),
    ('rows naming an original (photos)', 'uq_photos_sha256', 'photos', _psycopg(erasure._ROWS_NAMING_ORIGINAL)),
    ('rows naming an original (files)', 'ix_photo_files_sha256', 'photo_files', _psycopg(erasure._ROWS_NAMING_ORIGINAL)),
    ('faces of the person set', 'ix_face_state_person_entity_key', 'face_state', _psycopg(erasure._PERSON_FACE_PAGE)),
    ('a face still names the set', 'ix_face_state_person_entity_key', 'face_state', _psycopg(erasure._SET_HAS_FACES)),
    ('claims on the faces', 'ix_claims_photo', 'claims', _psycopg(erasure._FACE_CLAIMS)),
    ('person operations', 'ix_claims_entity', 'claims', _psycopg(erasure._PERSON_OPERATIONS)),
    ('first faces of a purge', 'uq_faces_face_id', 'faces', _psycopg(erasure_purges._LOCK_FIRST_FACES)),
    ('person page of a purge', 'ix_entity_state_list', 'entity_state', _psycopg(erasure_purges._PERSON_PAGE)),
    ('text lines of a purge', 'ix_text_lines_project_id', 'text_lines', _psycopg(erasure_purges._DELETE_TEXT_LINES)),
    ('text-read rows of a purge', 'pk_analysis_ledger', 'analysis_ledger', _psycopg(erasure_purges._CLEAR_TEXT_READ)),
    ('photos an undo erases (ledger)', 'ix_dataset_import_images_photo_key', 'dataset_import_images', _psycopg(erasure._IMPORT_PHOTOS_TO_ERASE)),
    ('photos an undo erases (provenance)', 'uq_photo_provenance_source', 'photo_provenance', _psycopg(erasure._IMPORT_PHOTOS_TO_ERASE)),
    ('photos an undo erases (claims)', 'ix_claims_photo', 'claims', _psycopg(erasure._IMPORT_PHOTOS_TO_ERASE)),
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    gallery = seed.seed_gallery(conn)
    project = gallery.project
    with unchecked_loading(conn):
        # one folder source per project that holds photos (this library and its neighbour), a file
        # row for every photo
        conn.execute(
            'INSERT INTO ingest_sources (project_id, name, kind, config, schedule) '
            "SELECT DISTINCT project_id, 'folder', 'directory', '{}'::jsonb, '{}'::jsonb FROM photos "
            'ON CONFLICT DO NOTHING'
        )
        conn.execute(
            'INSERT INTO ingest_source_files (source_id, file_key, status, image_id) '
            "SELECT s.id, 'f/' || p.photo_key, 'done', replace(p.image_id::text, '-', '') "
            "FROM photos p JOIN ingest_sources s ON s.project_id = p.project_id AND s.name = 'folder' "
            'ON CONFLICT DO NOTHING'
        )
        det = conn.execute('SELECT min(analyser_id) FROM analysers').fetchone()
        conn.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
            "det_score) SELECT %s, photo_key, gen_random_uuid(), %s, '{0.1,0.2,0.3,0.4}', "
            "'{0,0,0,0,0,0,0,0,0,0}', 0.9 FROM photos WHERE project_id = %s "
            'ORDER BY photo_key LIMIT %s',
            (project, det[0] if det else None, project, FACES),
        )
        # a few lines in this library, many in its neighbour: the purge's read must pick the library's
        # rows by the project index, not scan the table
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            "SELECT project_id, photo_key, %s, 0, 'line', '{0.1,0.1,0.5,0.2}' FROM photos "
            'WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (det[0] if det else None, project, TEXT_LINES),
        )
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            "SELECT project_id, photo_key, %s, 0, 'line', '{0.1,0.1,0.5,0.2}' FROM photos "
            'WHERE project_id <> %s ORDER BY photo_key LIMIT %s',
            (det[0] if det else None, project, FACES),
        )
        persons = [
            r[0]
            for r in conn.execute(
                "INSERT INTO entities (project_id, kind) SELECT %s, 'person' "
                'FROM generate_series(1, 200) RETURNING entity_key',
                (project,),
            )
        ]
        conn.execute(
            'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
            'SELECT face_key, project_id, CASE WHEN face_key %% %s = 0 '
            'THEN (%s::bigint[])[1 + face_key %% 200] END, CASE WHEN face_key %% %s = 0 '
            "THEN 'assigned' ELSE 'unassigned' END FROM faces WHERE project_id = %s",
            (PERSON_EVERY, persons, PERSON_EVERY, project),
        )
        # an import that brought in every photo of the library: its ledger and provenance rows
        created = conn.execute(
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src', 'yolo', '[]', '{}') RETURNING id",
            (project,),
        ).fetchone()
        assert created is not None
        import_id = created[0]
        conn.execute(
            'INSERT INTO dataset_import_images (import_id, image_key, photo_key, status, detail) '
            "SELECT %s, 'k' || photo_key, photo_key, 'written', jsonb_build_object('image_created', true) "
            'FROM photos WHERE project_id = %s',
            (import_id, project),
        )
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id) '
            "SELECT photo_key, project_id, 'import', %s FROM photos WHERE project_id = %s",
            (import_id, project),
        )
    conn.execute(
        'ANALYZE ingest_sources, ingest_source_files, text_lines, faces, face_state, entities, '
        'photos, photo_files, photo_state, claims, entity_edges, dataset_import_images, '
        'photo_provenance'
    )
    return {
        'project': str(project),
        'photos': gallery.photo_keys[:1000],
        'persons': persons[:2],
        'import': str(import_id),
    }


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    project = uuid.UUID(handle['project'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        photos = handle['photos']
        rows = conn.execute(
            'SELECT image_id FROM photos WHERE photo_key = ANY(%s)', (photos,)
        ).fetchall()
        hexes = [
            r[0].hex()
            for r in conn.execute(
                'SELECT content_sha256 FROM photo_files WHERE project_id = %s '
                'AND content_sha256 IS NOT NULL LIMIT 512',
                (project,),
            )
        ]
        face_ids = [
            r[0]
            for r in conn.execute(
                'SELECT face_id FROM faces WHERE photo_key = ANY(%s) LIMIT 1000', (photos,)
            )
        ]
        yield (
            conn,
            {
                'p': project,
                'photos': photos,
                'keys': photos,
                'items': [],
                'faces': [],
                'watermark': '2100-01-01T00:00:00+00:00',
                'n': 1000,
                'wire_texts': [r[0].hex for r in rows],
                'wires': [r[0] for r in rows],
                'hexes': hexes,
                'shas': [bytes.fromhex(h) for h in hexes],
                'set': handle['persons'],
                'face_ids': face_ids,
                'only': None,
                'kinds': list(erasure.PERSON_OPERATION_KINDS),
                'import': uuid.UUID(handle['import']),
            },
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, params).fetchall())


@pytest.mark.parametrize(('case', 'index', 'table', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_erasure_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, table: str, statement: str
) -> None:
    conn, params = planner
    plan = explain(conn, statement, params)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    assert f'Seq Scan on {table}' not in plan, plan


def test_the_person_set_reads_the_projects_persons_by_their_list_index(planner) -> None:
    conn, params = planner
    key = conn.execute(
        "SELECT min(entity_key) FROM entities WHERE project_id = %s AND kind = 'person'",
        (params['p'],),
    ).fetchone()[0]
    plan = explain(conn, _psycopg(erasure._PERSON_SET), {'p': params['p'], 'k': key})
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Seq Scan on entities' not in plan, plan
    assert uuid.UUID(str(params['p']))
