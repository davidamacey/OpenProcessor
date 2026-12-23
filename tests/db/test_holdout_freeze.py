"""The holdout freeze on the record, against a real PostgreSQL (pending the wave run).

``POST /test_holdout/freeze`` reads its cohort from ``item_state``, stores the selected set with the
freeze row, and writes one ``holdout_frozen`` claim per item as a bulk human act. The tests cover the
statements (plans, keyset pages, the cohort's rules), the crash and resume, the refusal of a second
writer, the lock order, and the lock rule (a machine writer never changes a frozen item). The service's
own decisions run offline in ``tests/curation/test_holdout_freeze_errors.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import fill_item_summary, new_project, seed_item_rows, seed_photos
from _site_plan import plan_of
from fastapi.testclient import TestClient
from fixtures.seed_cache import Seed, seed_handle
from test_audit_reads import _machine_label
from test_label_writes import CARS, TRUCKS, Seeded, _label

from src.db.repos import near_dup_holdout as holdout_repo
from src.db.repos.export_reads import export_cohort
from src.db.repos.items import lock_items
from src.db.session import async_session_factory, project_tx
from src.services.curation import holdout_freeze as svc
from src.services.near_duplicates.holdout import FREEZE_OP_KIND, FREEZE_WRITER, freeze_builder
from src.services.record import human


if TYPE_CHECKING:
    from collections.abc import Iterator


pytest_plugins = ['_records_world', 'test_label_writes']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

URL = '/curation/projects/default/test_holdout/freeze'


@pytest.fixture
def cohort(seeded: Seeded) -> Seeded:
    """Items 0 and 1 are a person's ``car``, item 2 a person's ``truck``, item 3 is not labelled."""
    _label(CARS, seeded.crops[:2])
    _label(TRUCKS, seeded.crops[2:3])
    return seeded


@pytest.fixture
def client(world: uuid.UUID) -> Iterator[TestClient]:
    from _curation_app import shared_curation_app

    from src.routers.curation import router as curation_router
    from src.routers.curation.near_dup_gate import require_near_dup_freezable

    app = shared_curation_app(curation_router)
    # a fresh near-duplicate state (the refusal itself is covered in tests/near_duplicates)
    app.dependency_overrides[require_near_dup_freezable] = lambda: None
    with TestClient(app) as test_client:
        yield test_client


def _connect(seeded: Seeded) -> psycopg.Connection[Any]:
    return psycopg.connect(seeded.pg.conninfo('super'), autocommit=True)


def _one(seeded: Seeded, sql: str, *params: Any) -> Any:
    with _connect(seeded) as conn:
        row = conn.execute(sql, params).fetchone()
    assert row is not None
    return row[0]


def _frozen_claims(seeded: Seeded) -> int:
    return _one(
        seeded,
        "SELECT count(*) FROM claims WHERE project_id = %s AND kind = 'holdout_frozen'",
        seeded.project,
    )


def _held(seeded: Seeded) -> list[int]:
    return [n for n in range(4) if seeded.state(n)['holdout']]


def _freeze_rows(seeded: Seeded) -> list[tuple[Any, ...]]:
    with _connect(seeded) as conn:
        return conn.execute(
            'SELECT id, is_current, item_count FROM holdout_freezes WHERE project_id = %s '
            'ORDER BY frozen_at, id',
            (seeded.project,),
        ).fetchall()


def _operations(seeded: Seeded) -> list[tuple[Any, ...]]:
    with _connect(seeded) as conn:
        return conn.execute(
            'SELECT id, kind, status, created_by FROM label_operations '
            "WHERE project_id = %s AND kind = 'holdout_freeze'",
            (seeded.project,),
        ).fetchall()


def _freeze(*, force: bool = False, percent: float = 20) -> svc.FreezeResult:
    async def run() -> svc.FreezeResult:
        async with async_session_factory()() as session:
            return await svc.freeze_test_holdout(session, percent=percent, force=force)

    return asyncio.run(run())


def _crash_after(monkeypatch: pytest.MonkeyPatch, pages: int) -> None:
    """The act writes one item per page and the process dies after ``pages`` pages."""
    real = human.write_page
    done = {'pages': 0}

    async def flaky(*args: Any, **kwargs: Any) -> Any:
        if done['pages'] >= pages:
            msg = 'the process died'
            raise RuntimeError(msg)
        done['pages'] += 1
        return await real(*args, **kwargs)

    monkeypatch.setattr(human, 'CHUNK', 1)
    monkeypatch.setattr(human, 'write_page', flaky)


def test_a_freeze_holds_out_the_selected_items_and_keeps_their_classes(cohort: Seeded) -> None:
    before = {n: cohort.state(n) for n in range(4)}

    result = _freeze()

    assert (result.n_frozen, result.per_class_counts) == (3, {'0': 2, '1': 1})
    assert _held(cohort) == [0, 1, 2]
    keep = ('class_id', 'class_validated', 'class_source')
    for n in range(3):
        assert {k: cohort.state(n)[k] for k in keep} == {k: before[n][k] for k in keep}, (
            'a frozen item keeps the class a person gave it'
        )
    assert _frozen_claims(cohort) == 3
    [(freeze_id, is_current, item_count)] = _freeze_rows(cohort)
    assert (is_current, item_count) == (True, 3)
    [(op_id, kind, status, writer)] = _operations(cohort)
    assert (op_id, kind, status, writer) == (freeze_id, FREEZE_OP_KIND, 'written', FREEZE_WRITER)


def test_the_route_freezes_refuses_a_second_freeze_and_a_force_rerun_selects_the_same_set(
    cohort: Seeded, client: TestClient
) -> None:
    first = client.post(URL, json={'percent': 20})
    again = client.post(URL, json={'percent': 20})
    forced = client.post(f'{URL}?force=true', json={'percent': 20})

    assert first.status_code == 200, first.text
    assert again.status_code == 409, again.text
    assert forced.status_code == 200, forced.text
    assert first.json()['test_holdout_sha'] == forced.json()['test_holdout_sha']
    assert first.json()['n_frozen'] == forced.json()['n_frozen'] == 3
    assert [row[1] for row in _freeze_rows(cohort)] == [False, True], 'one current freeze'
    assert _held(cohort) == [0, 1, 2]


def test_the_preview_counts_whole_photos_and_writes_nothing(
    cohort: Seeded, client: TestClient
) -> None:
    """An export files a photo under ``test`` with all its objects, so the preview counts photos: here
    every object of a photo moves with the first one held out."""
    photos = {
        _one(cohort, 'SELECT photo_key FROM item_state WHERE item_key = %s', cohort.items[n])
        for n in range(3)
    }

    r = client.get(f'{URL}/preview', params={'percent': 20})

    assert r.status_code == 200, r.text
    body = r.json()
    assert (body['n_frozen'], body['moved_by_near_dup']) == (3, 0)
    assert (body['n_photos_moved'], body['n_photos_total']) == (len(photos), len(photos))
    assert (_freeze_rows(cohort), _frozen_claims(cohort), _held(cohort)) == ([], 0, [])

    _freeze()
    assert client.get(f'{URL}/preview').status_code == 409
    again = client.get(f'{URL}/preview', params={'percent': 20, 'force': 'true'}).json()
    assert (again['n_photos_moved'], again['n_photos_total']) == (0, len(photos)), (
        'photos already in the test set do not move again'
    )


def test_a_photo_moves_once_however_many_of_its_objects_are_held_out(cohort: Seeded) -> None:
    async def reach(keys: set[int]) -> holdout_repo.PhotoReach:
        async with async_session_factory()() as session, project_tx(session, cohort.project):
            rows = await export_cohort(session, cohort.project, excluded_detector_ids=())
            return await holdout_repo.photo_reach(session, rows, keys)

    with _connect(cohort) as conn:
        conn.execute(
            'UPDATE item_state SET photo_key = (SELECT photo_key FROM item_state WHERE item_key = %s) '
            'WHERE item_key = %s',
            (cohort.items[0], cohort.items[1]),
        )
    total = _one(
        cohort,
        'SELECT count(DISTINCT photo_key) FROM item_state WHERE item_key = ANY(%s)',
        cohort.items[:3],
    )

    assert asyncio.run(reach(set())) == holdout_repo.PhotoReach(0, total)
    assert asyncio.run(reach({cohort.items[0]})).n_photos_moved == 1
    assert asyncio.run(reach({cohort.items[0], cohort.items[1]})).n_photos_moved == 1


def test_a_freeze_of_an_empty_cohort_writes_nothing(seeded: Seeded, client: TestClient) -> None:
    r = client.post(URL, json={'percent': 20})
    assert r.status_code == 422, r.text
    assert (_freeze_rows(seeded), _frozen_claims(seeded)) == ([], 0)


def test_a_crash_mid_freeze_then_post_resumes_to_the_same_claim_count(
    cohort: Seeded, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as crashing:
        _crash_after(crashing, pages=1)
        with pytest.raises(RuntimeError, match='the process died'):
            _freeze()
    assert _frozen_claims(cohort) == 1
    assert [row[2] for row in _operations(cohort)] == ['writing']
    [(freeze_id, _, _)] = _freeze_rows(cohort)

    resumed = client.post(URL, json={'percent': 20})

    assert resumed.status_code == 200, resumed.text
    assert resumed.json()['n_frozen'] == 3
    assert _frozen_claims(cohort) == 3, 'the same count an uninterrupted freeze writes'
    assert _freeze_rows(cohort) == [(freeze_id, True, 3)], 'no second freeze row'
    assert [(row[0], row[2]) for row in _operations(cohort)] == [(freeze_id, 'written')]
    assert _held(cohort) == [0, 1, 2]


def test_a_resume_works_from_the_stored_set_even_when_the_cohort_changed(
    cohort: Seeded, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The selected set is stored with the freeze and never selected again."""
    with monkeypatch.context() as crashing:
        _crash_after(crashing, pages=1)
        with pytest.raises(RuntimeError, match='the process died'):
            _freeze()
    _label(TRUCKS, cohort.crops[3:4])  # a new person-validated item joins the cohort meanwhile

    resumed = client.post(URL, json={'percent': 20})

    assert resumed.json()['n_frozen'] == 3
    assert _held(cohort) == [0, 1, 2], 'the item labeled after the freeze began is not held out'


def test_a_concurrent_post_is_refused_while_the_first_holds_the_freeze(
    cohort: Seeded, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as crashing:
        _crash_after(crashing, pages=1)
        with pytest.raises(RuntimeError, match='the process died'):
            _freeze()
    [(freeze_id, _, _)] = _freeze_rows(cohort)

    with _connect(cohort) as other, other.transaction():
        other.execute(
            'SELECT id FROM holdout_freezes WHERE id = %s FOR NO KEY UPDATE', (freeze_id,)
        )
        busy = client.post(URL, json={'percent': 20})
        assert busy.status_code == 409, busy.text
        assert busy.json()['detail'] == 'freeze in progress'
        assert _frozen_claims(cohort) == 1, 'the refused request wrote nothing'

    done = client.post(URL, json={'percent': 20})
    assert done.status_code == 200, done.text
    assert _frozen_claims(cohort) == 3


def test_a_finished_freeze_is_not_continued_by_a_second_post(
    cohort: Seeded, client: TestClient
) -> None:
    client.post(URL, json={'percent': 20})
    claims = _frozen_claims(cohort)

    again = client.post(URL, json={'percent': 20})

    assert again.status_code == 409, again.text
    assert _frozen_claims(cohort) == claims
    assert len(_freeze_rows(cohort)) == 1


def test_running_a_chunk_again_appends_no_claim(cohort: Seeded) -> None:
    _freeze()
    [(freeze_id, _, _)] = _freeze_rows(cohort)
    crops = cohort.crops[:3]

    async def again() -> human.ActResult:
        return await human.write_act(
            cohort.project, freeze_id, crops, freeze_builder(cohort.project, freeze_id), params={}
        )

    asyncio.run(again())
    asyncio.run(again())

    assert _frozen_claims(cohort) == 3


def test_two_writers_over_the_same_items_in_opposite_order_do_not_deadlock(
    cohort: Seeded,
) -> None:
    """One writer holds the lowest item and then takes the highest; the freeze's page, named in
    descending order, waits for the lowest. The page locks in ascending key order, so it holds
    nothing while it waits and the first writer is never blocked by it (a descending page would
    hold the highest item and PostgreSQL would break the cycle with a deadlock error)."""
    low, high = cohort.items[0], cohort.items[2]
    freeze_id = uuid.uuid4()

    async def blocked_on_a_lock() -> None:
        for _ in range(200):
            waiting = _one(
                cohort,
                "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                'AND datname = current_database()',
            )
            if waiting:
                return
            await asyncio.sleep(0.05)
        msg = 'the page never waited for the held item'
        raise AssertionError(msg)

    async def run() -> human.PageOutcome:
        async with async_session_factory()() as session, project_tx(session, cohort.project):
            op_id = await human.open_operation(
                session, cohort.project, kind=FREEZE_OP_KIND, created_by=FREEZE_WRITER, params={}
            )
        async with async_session_factory()() as hold, project_tx(hold, cohort.project):
            await lock_items(hold, [low])
            page = asyncio.create_task(
                human.write_page(
                    cohort.project,
                    str(op_id),
                    freeze_builder(cohort.project, freeze_id),
                    list(reversed(cohort.crops[:3])),
                )
            )
            await blocked_on_a_lock()
            await lock_items(hold, [high])
        return await asyncio.wait_for(page, timeout=30)

    outcome = asyncio.run(run())

    assert sorted(outcome.written) == sorted(cohort.crops[:3])


def test_a_machine_writer_never_changes_a_frozen_item(cohort: Seeded) -> None:
    """The lock rule on the record: after the freeze, a machine opinion changes the class of an
    item that is not frozen (the control) and of no frozen one."""
    _freeze()
    before = {n: cohort.state(n) for n in range(4)}

    _machine_label(cohort, {0: 'truck', 1: 'truck', 2: 'car', 3: 'truck'})

    for n in range(3):
        assert cohort.state(n) == before[n], f'frozen item {n} changed'
    assert cohort.state(3)['class_id'] == 1, 'the control: an unfrozen item takes the opinion'


def test_an_item_frozen_with_no_class_gets_none_from_later_opinions(cohort: Seeded) -> None:
    cohort.set_holdout(3)
    before = cohort.state(3)
    assert before['class_id'] is None or not before['class_validated']

    _machine_label(cohort, {3: 'truck'})

    assert cohort.state(3)['class_id'] == before['class_id']
    assert cohort.state(3)['holdout'] is True


def test_the_cohort_is_validated_items_whoever_validated_them_and_no_class_is_its_own_stratum(
    cohort: Seeded,
) -> None:
    with _connect(cohort) as conn:
        conn.execute(
            "UPDATE item_state SET class_source = 'import' WHERE item_key = %s", (cohort.items[2],)
        )
        conn.execute(
            "UPDATE item_state SET class_id = NULL, class_validated = true, class_source = 'human' "
            'WHERE item_key = %s',
            (cohort.items[3],),
        )

    async def read() -> list[holdout_repo.CohortRow]:
        async with async_session_factory()() as session, project_tx(session, cohort.project):
            return await holdout_repo.cohort_page(session, cohort.project, after=0)

    rows = asyncio.run(read())

    assert [(r.item_key, r.class_id) for r in rows] == [
        (cohort.items[0], 0),
        (cohort.items[1], 0),
        (cohort.items[2], 1),
        (cohort.items[3], holdout_repo.NO_CLASS_STRATUM),
    ]
    assert [r.crop_id for r in rows] == [
        cohort.crops[0],
        cohort.crops[1],
        cohort.crops[2],
        cohort.crops[3],
    ], 'the wire id, as the freeze writes it'


def test_a_workspace_of_imported_labels_only_can_freeze(cohort: Seeded) -> None:
    """C11-8: no item was labelled by a person, every validated class came from an import."""
    with _connect(cohort) as conn:
        conn.execute(
            "UPDATE item_state SET class_source = 'import' WHERE project_id = %s", (cohort.project,)
        )

    result = _freeze()

    assert (result.n_frozen, result.per_class_counts) == (3, {'0': 2, '1': 1})
    assert _held(cohort) == [0, 1, 2]


def test_the_cohort_is_read_in_key_pages_that_cover_it_once(cohort: Seeded) -> None:
    async def read(limit: int, after: int) -> list[holdout_repo.CohortRow]:
        async with async_session_factory()() as session, project_tx(session, cohort.project):
            return await holdout_repo.cohort_page(session, cohort.project, after=after, limit=limit)

    async def paged() -> list[int]:
        keys: list[int] = []
        while page := await read(2, keys[-1] if keys else 0):
            keys += [r.item_key for r in page]
        return keys

    everything = [r.item_key for r in asyncio.run(read(100, 0))]
    assert everything == sorted(everything)
    assert len(everything) == 3
    assert asyncio.run(paged()) == everything, 'two keys a page cover the cohort once, in key order'


def test_the_freeze_total_counts_the_items_held_out_now(cohort: Seeded) -> None:
    async def total() -> int:
        async with async_session_factory()() as session, project_tx(session, cohort.project):
            return await holdout_repo.holdout_total(session, cohort.project)

    assert asyncio.run(total()) == 0
    _freeze()
    assert asyncio.run(total()) == 3


# --- plan tests: the statements this lane added ----------------------------------------------


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    """A project of 100,000 objects beside two others' of 100,000 each, their keys mixed as a deployment that
    ingests into several projects at once leaves them (module-wide: one seed). Seeded one project after the
    other the project's keys are one contiguous run and the primary key walk is as cheap as its own index."""
    neighbours = [new_project(conn), new_project(conn)]
    project = new_project(conn)
    seed_photos(conn, [*neighbours, project], 100_000)
    for one in (*neighbours, project):
        seed_item_rows(conn, one)
    conn.execute(
        "UPDATE item_state SET class_source = 'human' WHERE project_id = %s AND class_validated",
        (project,),
    )
    # a deployment of 5,000 projects, each with a past freeze, for the two lock lookups
    conn.execute(
        "INSERT INTO project_slugs (slug) SELECT 'bulk-' || g FROM generate_series(1, 5000) g"
    )
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) SELECT gen_random_uuid(), 'bulk-' || g, "
        "'bulk-' || g, 'active', 'projects/bulk-' || g, "
        "'bulk-' || g || '__', 'bulk-' || g, 'test' FROM generate_series(1, 5000) g"
    )
    conn.execute(
        'INSERT INTO holdout_freezes (project_id, is_current, source, item_count, frozen_by) '
        "SELECT id, false, 'draw', 1, 'test' FROM projects WHERE slug LIKE 'bulk-%'"
    )
    # the item summary of the project, beside four rows for each of the 5,000 others
    fill_item_summary(conn, project)
    conn.execute(
        'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
        "class_validated, excluded, holdout, n) SELECT p.id, 'camera', c, '', '', false, "
        "false, false, 10 FROM projects p, generate_series(0, 3) c WHERE p.slug LIKE 'bulk-%'"
    )
    conn.execute('VACUUM ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'sum_items',
        'projects',
        'holdout_freezes',
    ),
)


@pytest.fixture(scope='module')
def big_project(pg: Any) -> uuid.UUID:
    return uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def test_the_cohort_page_walks_the_projects_item_state_keys_in_order(
    pg: Any, big_project: uuid.UUID
) -> None:
    # the planner's own choice, no setting touched, at a size where a scan of the table would show
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        sql = str(holdout_repo._COHORT_SQL).replace(':project', f"'{big_project}'")
        sql = sql.replace(':after', '0').replace(':limit', str(holdout_repo.COHORT_PAGE))
        plan = plan_of(conn, sql.replace(':no_class', '-1'))
    assert 'Seq Scan' not in plan, plan
    # ``ix_item_state_project_key`` (revision 0055): the project's own keys in order, where the primary key
    # walked every project's keys and filtered the others away
    assert 'ix_item_state_project_key' in plan, plan
    assert 'Sort' not in plan, 'the page is in key order from the index, not sorted'


def test_the_holdout_total_and_the_freeze_locks_use_their_keys(
    cohort: Seeded, big_project: uuid.UUID
) -> None:
    with psycopg.connect(
        cohort.pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        # a pending backlog between compactions (15b section 6: the M2 cell measured 10,000), spread
        # over the deployment's projects with this one a twentieth of it; n = 0 rows change no total,
        # so the module's other tests read the same sums
        conn.execute(
            'INSERT INTO sum_deltas (project_id, kind, n) '
            'SELECT CASE WHEN g %% 20 = 0 THEN %s::uuid ELSE %s::uuid END, 1, 0 '
            'FROM generate_series(1, 20000) g',
            (big_project, cohort.project),
        )
        conn.execute('ANALYZE sum_deltas')
        total = plan_of(
            conn, str(holdout_repo._HOLDOUT_TOTAL_SQL).replace(':project', f"'{big_project}'")
        )
        freeze = plan_of(
            conn,
            f"SELECT id FROM holdout_freezes WHERE id = '{uuid.uuid4()}' FOR NO KEY UPDATE",
        )
        project = plan_of(
            conn, f"SELECT id FROM projects WHERE id = '{cohort.project}' FOR KEY SHARE"
        )
    assert 'pk_sum_items' in total, total
    assert 'pk_sum_deltas' in total, total
    assert 'Seq Scan' not in total, total
    assert 'pk_holdout_freezes' in freeze, freeze
    assert 'pk_projects' in project, project
