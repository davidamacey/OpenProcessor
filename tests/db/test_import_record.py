"""Plans of the reads import and combine make on the record (pending the wave run: needs PostgreSQL 18).

Each read names the index it uses and holds no sequential scan of ``photos``, ``photo_provenance`` or
``claims`` in a project of 30,000 photos (``ANALYZE`` after the seed; no planner option is set):

- an import's lookup of a photo by its content key: ``uq_photos_image_id`` (``project_id, image_id``);
- the preview's lookup of the bytes the project already holds: `uq_photos_sha256`;
- the ledger resume and the undo walk over an import's provenance rows: ``ix_photo_provenance_import_id``;
- the combine copy's duplicate check over a set of photos: ``uq_photo_provenance_source``;
- the item wire's read of a page's sources (split, negative frame): ``uq_photo_provenance_source``;
- the reconcile and undo read of an import's claims by its operation: ``uq_claims_op_subject``.

The behaviour tests (an import never overrides a person; undo leaves items a person claimed) are owed
by the steps of the lane that write the import as claims: see the lane's checkpoint.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_project
from _storage_seed import analyser, detection, item, photo, scalar, wire
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql

from src.db.models.photos import Photo
from src.db.repos.claims import _LIVE_OF_OPERATION
from src.db.repos.photo_provenance import (
    import_provenance_statement,
    item_wire_provenance_statement,
    provenance_of_photos_statement,
)
from src.db.repos.photos import photos_by_sha256_statement
from src.db.repos.upserts import any_of
from src.db.session import async_session_factory, project_tx
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.curation.dataset_import.record_write import RegionTarget, write_image
from src.services.curation.dataset_import.scan import LabelBox
from src.services.curation.label_ops.record import builder_for, write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.record.human import HUMAN_LABEL_WRITER


pytest_plugins = ['_records_world']
pytestmark = pytest.mark.db

PHOTOS = 30_000
OPERATIONS = 30


@pytest.fixture(scope='module')
def plan_world(pg):
    """A project of 30,000 photos; 3,000 of them imported (one import) and 9,000 combined, spread
    through the key order; one claim per photo spread over 30 operations."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'imp-{uuid.uuid4().hex[:8]}')
        row = conn.execute(
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src', 'yolo', '[]', '{}') RETURNING id",
            (project,),
        ).fetchone()
        assert row is not None
        import_id = row[0]
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, content_sha256, storage_key, '
            'size_bytes, width, height, frame, decode_route, source) '
            "SELECT %s, gen_random_uuid(), decode(md5(n::text), 'hex'), "
            "decode(md5(n::text) || md5(n::text || 'x'), 'hex'), 'source/' || n || '.jpg', "
            "10, 640, 480, 1, 'gpu', 'test' FROM generate_series(1, %s) AS n",
            (project, PHOTOS),
        )
        # one photo in ten belongs to this import, three in ten to a combine, the rest to neither:
        # the rows of a long-lived project's many imports interleave (a contiguous block would let
        # a primary-key scan win)
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id, label_state, '
            'origin_project_slug, origin_image_id) '
            "SELECT photo_key, project_id, CASE WHEN photo_key %% 10 = 0 THEN 'import' "
            "ELSE 'combine' END, CASE WHEN photo_key %% 10 = 0 THEN %s::uuid END, "
            "CASE WHEN photo_key %% 10 = 0 THEN 'labeled' END, "
            "CASE WHEN photo_key %% 10 <> 0 THEN 'other' END, "
            'CASE WHEN photo_key %% 10 <> 0 THEN gen_random_uuid() END '
            'FROM photos WHERE project_id = %s AND photo_key %% 10 < 4 ORDER BY photo_key',
            (import_id, project),
        )
        ops = [uuid.uuid4() for _ in range(OPERATIONS)]
        for op in ops:
            conn.execute(
                'INSERT INTO label_operations (id, project_id, kind, status, params, created_by, '
                "dataset_import_id) VALUES (%s, %s, 'import', 'written', '{}', 'test', %s)",
                (op, project, import_id),
            )
        conn.execute(
            'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, '
            'photo_key, subject_crop_id, subject_bbox, subject_frame, payload) '
            "SELECT project_id, 'import', 'import:' || %s::text, (%s::uuid[])[1 + photo_key %% %s], "
            "'class_set', 'item', photo_key, gen_random_uuid(), '{0.1,0.1,0.5,0.5}'::real[], 1, "
            '\'{"class_name": "car", "label_source": "import", "via": "import", '
            '"labeler": "import"}\'::jsonb FROM photos WHERE project_id = %s',
            (import_id, ops, OPERATIONS, project),
        )
        conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) '
            'SELECT project_id, photo_key, subject_crop_id FROM claims WHERE project_id = %s',
            (project,),
        )
        conn.execute('ANALYZE')
        yield conn, project, import_id, ops


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    plan = app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params)
    return '\n'.join(r[0] for r in plan.fetchall())


def _assert_indexed(plan: str, index: str, *, scanned: str | None = None) -> None:
    """The plan uses ``index`` and reads no table in full (``scanned`` limits the check to one table,
    for a join whose other side is small at this seed and is read in full by any plan)."""
    assert index in plan, plan
    assert ('Seq Scan' if scanned is None else f'Seq Scan on {scanned}') not in plan, plan


def test_an_imports_lookup_of_a_photo_by_content_key_reads_the_unique_index(plan_world) -> None:
    conn, project, _import_id, _ops = plan_world
    wanted = [uuid.uuid4() for _ in range(500)]
    statement = select(Photo.image_id, Photo.photo_key).where(
        Photo.project_id == project, any_of(Photo.image_id, wanted)
    )
    _assert_indexed(_explain(conn, statement), 'uq_photos_image_id')


def test_the_previews_lookup_of_stored_bytes_reads_the_sha256_index(plan_world) -> None:
    conn, project, _import_id, _ops = plan_world
    wanted = [bytes.fromhex(uuid.uuid4().hex * 2) for _ in range(500)]
    _assert_indexed(_explain(conn, photos_by_sha256_statement(project, wanted)), 'uq_photos_sha256')


def test_the_ledger_resume_reads_an_imports_provenance_by_its_partial_index(plan_world) -> None:
    conn, project, import_id, _ops = plan_world
    plan = _explain(conn, import_provenance_statement(project, import_id, 0))
    _assert_indexed(plan, 'ix_photo_provenance_import_walk')


def test_the_combine_duplicate_check_reads_the_provenance_of_a_set_by_photo_key(plan_world) -> None:
    conn, project, _import_id, _ops = plan_world
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s LIMIT 500', (project,)
        )
    ]
    plan = _explain(conn, provenance_of_photos_statement(project, keys, kinds=('combine',)))
    _assert_indexed(plan, 'uq_photo_provenance_source')


def test_the_item_wires_read_of_a_pages_sources_uses_the_provenance_key_index(plan_world) -> None:
    conn, _project, _import_id, _ops = plan_world
    keys = [r[0] for r in conn.execute('SELECT photo_key FROM photos LIMIT 500')]
    plan = _explain(conn, item_wire_provenance_statement(keys))
    _assert_indexed(plan, 'uq_photo_provenance_source')


def test_the_reconcile_read_of_an_imports_claims_uses_the_operation_index(plan_world) -> None:
    conn, _project, _import_id, ops = plan_world
    plan = app_explain(
        conn,
        'EXPLAIN '
        + str(_LIVE_OF_OPERATION.text)
        .replace(':op', '%(op)s')
        .replace(':after', '%(after)s')
        .replace(':n', '%(n)s'),
        {'op': ops[0], 'after': 0, 'n': 1000},
    ).fetchall()
    text = '\n'.join(r[0] for r in plan)
    # the 30,000 items joined to the 1,000 claims of a page are cheaper to hash than to probe; at
    # the product's size the planner probes ``items`` by its unique key, so only claims is checked
    _assert_indexed(text, 'uq_claims_op_subject', scanned='claims')


# ---- behaviour: an import on the record (needs the records world; pending the wave run) ----

CAR = MapTarget(kind='item', class_id=0, class_name='car')
TRUCK = {'class_id': 1, 'class_name': 'truck'}


class _Imported:
    """A bound project with a registry (car, truck), two photos of one detected item each (folded)
    and a dataset import row; ``ctx`` is the little of an ImportContext the writer reads."""

    def __init__(self, pg: Any, project: uuid.UUID, items: list[int], import_id: uuid.UUID) -> None:
        self.pg = pg
        self.project = project
        self.items = items
        self.crops = [wire(project, f'i{n}').hex for n in range(len(items))]
        self.images = [wire(project, f'p{n}').hex for n in range(len(items))]
        self.entry: Any = SimpleNamespace(
            split='train', source_stem='a', stratum=None, hard_negative=False
        )
        self.ctx: Any = SimpleNamespace(
            import_id=str(import_id),
            writer=f'import:{import_id}',
            options=SimpleNamespace(label_trust='validated'),
            negative_for=['car'],
            operation_id=None,
        )

    def state(self, n: int) -> tuple[Any, ...]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT class_id, class_source, class_validated FROM item_state '
                'WHERE item_key = %s',
                (self.items[n],),
            ).fetchone()
        assert row is not None
        return tuple(row)

    def scalar(self, sql: str, *params: Any) -> Any:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            return conn.execute(sql, params).fetchone()


@pytest.fixture
def imported(pg_env: Any, world: uuid.UUID) -> _Imported:
    from src.services.record.apply import apply
    from src.services.record.context import fold_context

    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 2)', (world,)
        )
        for entry in ({'class_id': 0, 'class_name': 'car'}, TRUCK):
            conn.execute(
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                'VALUES (%s, %s, %s, %s)',
                (world, entry['class_id'], entry['class_name'], entry['class_name']),
            )
        det = analyser(conn, name='primary')
        keys = []
        for n in range(2):
            ph = photo(conn, world, f'p{n}')
            it = item(conn, world, ph, f'i{n}')
            detection(conn, world, ph, it, det)
            keys.append(it)
        import_id = scalar(
            conn,
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src', 'yolo', '[]', '{}') RETURNING id",
            (world,),
        )

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, world):
            await apply(session, world, item_keys=keys, context=await fold_context(session, world))

    asyncio.run(fold())
    return _Imported(pg_env, world, keys, import_id)


def _person_labels(crops: list[str]) -> None:
    spec = {
        'kind': 'label',
        'class_id': TRUCK['class_id'],
        'class_name': TRUCK['class_name'],
        'label_source': 'human',
        'writer': HUMAN_LABEL_WRITER,
    }
    op = NewLabelOp(
        kind='label',
        writer=HUMAN_LABEL_WRITER,
        class_name='truck',
        class_id=1,
        label_source='human',
        target='crop_ids',
        selected=len(crops),
    )
    asyncio.run(write_recorded(crops, op=op, build_for=builder_for(spec), job_id=None))


def _import_labels(w: _Imported, *numbers: int) -> Any:
    return asyncio.run(
        write_image(
            w.ctx,
            w.entry,
            'labeled',
            w.images[numbers[0]],
            classes={w.crops[n]: CAR for n in numbers},
            regions={},
            merge_plan=None,
        )
    )


@pytest.mark.usefixtures('bound_async_engine')
def test_an_import_never_overrides_a_person(imported: _Imported) -> None:
    """A person says truck on the first item; the import says car on both. The second takes the
    import's class; the first keeps the person's and is reported as a conflict."""
    _person_labels([imported.crops[0]])

    written = _import_labels(imported, 0)
    assert written.conflicts == {imported.crops[0]}
    assert imported.state(0)[:3] == (1, 'human', True)
    both = _import_labels(imported, 1)
    assert both.conflicts == set()
    assert imported.state(1)[:3] == (0, 'external_label', True)


@pytest.mark.usefixtures('bound_async_engine')
def test_a_pose_box_over_an_import_validated_item_joins_it_and_leaves_its_class_and_box(
    imported: _Imported,
) -> None:
    """Plan 13 section 4.6: a pose box that pairs by overlap with an item the import validated joins that item (no
    second person item) and its key points land on the item; the fold keeps the import's class and box, the pose
    model's class opinion (``person``) is only an opinion."""
    from src.services.record.attach import FoundObject, attach
    from src.services.record.context import fold_context

    _import_labels(imported, 0)
    box_sql = 'SELECT bbox FROM item_state WHERE item_key = %s'
    before = (imported.state(0), imported.scalar(box_sql, imported.items[0]))
    assert before[0][:3] == (0, 'external_label', True)
    photo_key = imported.scalar(
        'SELECT photo_key FROM items WHERE item_key = %s', imported.items[0]
    )[0]
    with psycopg.connect(imported.pg.conninfo('super'), autocommit=True) as conn:
        pose = analyser(conn, name='pose_model')
    box = (0.1, 0.1, 0.5, 0.5)
    found = FoundObject(
        uuid.uuid4().hex,
        box,
        {
            'analyser_id': pose,
            'bbox': list(box),
            'class_name': 'person',
            'class_id': None,
            'confidence': 0.8,
            'proposal_name': 'person',
            'blur_lap_var': None,
            'blur_lap_ratio': None,
            'blur_full_var': None,
            'prompt': None,
            'mask_polygon': None,
            'keypoints': [0.2, 0.2, 1.0],
        },
    )

    async def run() -> Any:
        async with async_session_factory()() as session, project_tx(session, imported.project):
            lock_key = (
                await session.execute(
                    text('SELECT lock_key FROM projects WHERE id = :p'), {'p': imported.project}
                )
            ).scalar_one()
            return await attach(
                session,
                imported.project,
                [photo_key],
                {photo_key: [found]},
                await fold_context(session, imported.project),
                lock_key=lock_key,
            )

    outcome = asyncio.run(run())
    assert outcome.created == ()
    assert imported.scalar('SELECT count(*) FROM items WHERE photo_key = %s', photo_key)[0] == 1
    on_item = 'SELECT count(*) FROM detections WHERE item_key = %s AND keypoints IS NOT NULL'
    assert imported.scalar(on_item, imported.items[0])[0] == 1
    assert (imported.state(0), imported.scalar(box_sql, imported.items[0])) == before


@pytest.mark.usefixtures('bound_async_engine')
def test_undo_keeps_the_items_a_person_claimed(imported: _Imported) -> None:
    """Undo withdraws the import's claims: the item only the import labelled is unlabelled again,
    the item a person labelled keeps the person's class (lane step 3, ``undo_record``)."""
    from src.services.curation.dataset_import import undo

    _person_labels([imported.crops[0]])
    _import_labels(imported, 0)  # one image per call: each item sits on its own photo
    _import_labels(imported, 1)

    asyncio.run(undo.undo_record(imported.ctx.import_id))

    assert imported.state(0)[:3] == (1, 'human', True)
    assert imported.state(1)[0] is None


@pytest.mark.usefixtures('bound_async_engine')
def test_an_import_holds_a_test_frame_item_out_by_a_claim_its_undo_withdraws(
    imported: _Imported,
) -> None:
    """The import's freeze is a ``holdout_frozen`` claim under its operation: the item is held
    out and keeps the class the import gave it; undo withdraws it with the import's other claims."""
    from src.services.curation.dataset_import import undo

    asyncio.run(
        write_image(
            imported.ctx,
            imported.entry,
            'labeled',
            imported.images[1],
            classes={imported.crops[1]: CAR},
            regions={},
            merge_plan=None,
            frozen=frozenset({imported.crops[1]}),
        )
    )
    row = imported.scalar(
        'SELECT holdout, class_id FROM item_state WHERE item_key = %s', imported.items[1]
    )
    assert tuple(row) == (True, 0)
    claim = imported.scalar(
        'SELECT c.actor_kind, c.actor, c.op_id::text FROM claims c '
        "WHERE c.subject_crop_id = %s::uuid AND c.kind = 'holdout_frozen' "
        'AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)',
        imported.crops[1],
    )
    assert tuple(claim) == ('import', f'import:{imported.ctx.import_id}', imported.ctx.import_id)

    asyncio.run(undo.undo_record(imported.ctx.import_id))

    after = imported.scalar('SELECT holdout FROM item_state WHERE item_key = %s', imported.items[1])
    assert after is None or after[0] is False  # the item the import created is gone, or released


@pytest.mark.usefixtures('bound_async_engine')
def test_an_imported_proposed_box_stays_out_of_the_region_queue(imported: _Imported) -> None:
    """Under ``label_trust: suggestion`` the dataset's region box is a ``proposed`` row with the
    import's id; the region worker's poll of the item shows none of it and the item's own region
    result is as it was."""
    from src.db.repos.region_results import pending_region_statement

    imported.ctx.options.label_trust = 'suggestion'
    item_key = imported.items[0]
    with psycopg.connect(imported.pg.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        conn.execute(
            'INSERT INTO item_region_results (item_key, project_id, analyser_id, status) '
            "VALUES (%s, %s, %s, 'pending_detection')",
            (item_key, imported.project, det),
        )
    before = imported.scalar(
        'SELECT status, detected_at, analyser_id FROM item_region_results WHERE item_key = %s',
        item_key,
    )

    asyncio.run(
        write_image(
            imported.ctx,
            imported.entry,
            'labeled',
            imported.images[0],
            classes={},
            regions={imported.crops[0]: RegionTarget([LabelBox('wheel', (0.1, 0.1, 0.2, 0.2))])},
            merge_plan=None,
        )
    )

    state, source = imported.scalar(
        'SELECT state, source FROM region_boxes WHERE item_key = %s AND import_id = %s',
        item_key,
        imported.ctx.import_id,
    )
    assert (state, source) == ('proposed', 'import')
    assert (
        imported.scalar(
            'SELECT status, detected_at, analyser_id FROM item_region_results WHERE item_key = %s',
            item_key,
        )
        == before
    )

    async def polled() -> list[Any]:
        async with async_session_factory()() as session, project_tx(session, imported.project):
            rows = await session.execute(pending_region_statement(imported.project, limit=64))
            return [r for r in rows if r.item_key == item_key]

    [row] = asyncio.run(polled())
    assert row.boxes == []


def _newer_import(w: _Imported) -> Any:
    """A second import of the same project: its row, and the little of its context the writer reads."""
    with psycopg.connect(w.pg.conninfo('super'), autocommit=True) as conn:
        newer = scalar(
            conn,
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src2', 'yolo', '[]', '{}') RETURNING id",
            (w.project,),
        )
    ctx = SimpleNamespace(**vars(w.ctx))
    ctx.import_id, ctx.writer, ctx.operation_id = str(newer), f'import:{newer}', None
    return ctx


@pytest.mark.usefixtures('bound_async_engine')
def test_a_newer_import_removes_an_item_by_a_claim_and_its_undo_puts_it_back(
    imported: _Imported,
) -> None:
    """Ruling 6: the reconcile of a newer import writes an exclusion under its own operation and
    deletes nothing of the earlier import; the undo of the newer import withdraws it."""
    from src.services.curation.dataset_import import reconcile, undo

    _import_labels(imported, 0, 1)
    newer = _newer_import(imported)
    asyncio.run(
        write_image(
            newer,
            imported.entry,
            'labeled',
            imported.images[1],
            classes={},
            regions={},
            merge_plan=None,
        )
    )

    gone = asyncio.run(
        reconcile.remove_dropped(newer, [{'crop_id': imported.crops[1], 'action': 'reconciled'}])
    )

    assert gone == 1
    excluded, validated = imported.scalar(
        'SELECT excluded, class_validated FROM item_state WHERE item_key = %s', imported.items[1]
    )
    assert (excluded, validated) == (True, False)
    assert imported.state(0)[:3] == (0, 'external_label', True)  # the other item is untouched
    # the earlier import's claim is still live, the exclusion is the newer import's
    live = imported.scalar(
        "SELECT count(*) FILTER (WHERE actor = %s AND kind = 'class_set'), "
        "count(*) FILTER (WHERE actor = %s AND kind = 'excluded' AND op_id = %s) "
        'FROM claims WHERE photo_key = (SELECT photo_key FROM items WHERE item_key = %s)',
        imported.ctx.writer,
        newer.writer,
        uuid.UUID(newer.import_id),
        imported.items[1],
    )
    assert live == (1, 1)

    report = asyncio.run(undo.undo_record(newer.import_id))

    assert report.items_reinstated == 1
    assert imported.scalar(
        'SELECT excluded, class_validated FROM item_state WHERE item_key = %s', imported.items[1]
    ) == (False, True)
