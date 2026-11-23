"""Copies kept for models (lane ER-b, step 6).

Offline: the served sentence. ``db`` tests: a copy a trained model of its project saw stays whole and
only loses the link; a copy no model used goes; the answer, the audit row and the resumed job agree; the
preview returns the run's answer and writes nothing.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import pytest
from _copy_world import add_copy, job, library_world, rows, slug_of, trash, workspace
from test_training_protection_record import _export, _run_and_model

from src.schemas.curation.library_organise import KeptProject
from src.services.erasure import copies, kept, runner


pytest_plugins = ['_copy_world']
TIMEOUT_S = 120


def _projects(*pairs: tuple[str, int]) -> list[KeptProject]:
    return [KeptProject(project=p, n_photos=n) for p, n in pairs]


@pytest.mark.parametrize(
    ('projects', 'sentence'),
    [
        ([], ''),
        ([('cars', 1)], '1 photo stays as training data of the models of cars.'),
        (
            [('cars', 3), ('vans', 2)],
            '5 photos stay as training data of the models of cars and vans.',
        ),
        (
            [('a', 1), ('b', 1), ('c', 1)],
            '3 photos stay as training data of the models of a, b and c.',
        ),
        (
            [('a', 1), ('b', 1), ('c', 1), ('d', 2)],
            '5 photos stay as training data of the models of a, b, c and 1 more project.',
        ),
        (
            [('a', 1), ('b', 1), ('c', 1), ('d', 1), ('e', 1)],
            '5 photos stay as training data of the models of a, b, c and 2 more projects.',
        ),
    ],
)
def test_the_sentence_names_at_most_three_projects(
    projects: list[tuple[str, int]], sentence: str
) -> None:
    assert kept.kept_sentence(_projects(*projects)) == sentence


def test_the_answer_lists_projects_by_slug_and_leaves_out_empty_ones() -> None:
    answer = kept.kept_answer({'vans': 2, 'cars': 3, 'none': 0})
    assert [(p.project, p.n_photos) for p in answer.projects] == [('cars', 3), ('vans', 2)]
    assert answer.n_photos == 5
    assert kept.kept_answer({}).model_dump() == {'n_photos': 0, 'projects': [], 'sentence': ''}


class _World:
    """A library of three trashed photos; workspace A holds copies of all three and a model trained on
    the first, B holds a copy of the second, C a copy of A's kept copy."""

    def __init__(self, pg: Any) -> None:
        self.pg = pg
        library, self.keys, self.ids = asyncio.run(library_world(pg, 3))
        self.library = library
        asyncio.run(trash(library, self.keys))
        self.lib = slug_of(pg, library)
        self.a, self.b, self.c = (workspace(pg, n) for n in 'abc')
        self.sa = slug_of(pg, self.a)
        self.a0 = add_copy(pg, self.a, self.ids[0], (self.lib, self.ids[0]))
        self.a1 = add_copy(pg, self.a, self.ids[1], (self.lib, self.ids[1]))
        self.a2 = add_copy(pg, self.a, self.ids[2], (self.lib, self.ids[2]))
        self.b1 = add_copy(pg, self.b, self.ids[1], (self.lib, self.ids[1]))
        self.c0 = add_copy(pg, self.c, self.ids[0], (self.sa, self.ids[0]))
        export = asyncio.run(_export(self.a, [self.a0]))
        asyncio.run(_run_and_model(pg, self.a, export, 'cars_v1'))

    def counts(self) -> dict[str, int]:
        sql = {
            'photos': 'SELECT count(*) FROM photos',
            'provenance': 'SELECT count(*) FROM photo_provenance',
            'erasure_jobs': 'SELECT count(*) FROM erasure_jobs',
            'purges': 'SELECT count(*) FROM privacy_purges',
        }
        return {name: rows(self.pg, q, ())[0][0] for name, q in sql.items()}

    def run(self) -> runner.ErasureResult:
        async def go() -> runner.ErasureResult:
            subject = runner.TrashedBefore(dt.datetime.now(dt.UTC))
            async with asyncio.timeout(TIMEOUT_S):
                job_id = job(self.pg, self.library)
                return await runner.erase_photos(job_id, self.library, subject, reach_copies=True)

        return asyncio.run(go())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_copy_a_trained_model_saw_stays_whole_and_the_others_go(pg: Any) -> None:
    world = _World(pg)
    result = world.run()

    left = {
        r[0]
        for r in rows(
            pg,
            'SELECT photo_key FROM photos WHERE photo_key = ANY(%s)',
            ([world.a0, world.a1, world.a2, world.b1, world.c0],),
        )
    }
    assert left == {world.a0, world.c0}
    assert rows(pg, 'SELECT count(*) FROM items WHERE photo_key = %s', (world.a0,)) == [(1,)]
    assert rows(
        pg, "SELECT name FROM models WHERE project_id = %s AND origin = 'trained'", (world.a,)
    ) == [('cars_v1',)]
    answer = result.kept_for_models
    assert [(p.project, p.n_photos) for p in answer.projects] == [(world.sa, 1)]
    assert answer.n_photos == 1
    assert answer.sentence == f'1 photo stays as training data of the models of {world.sa}.'
    assert rows(
        pg,
        'SELECT origin_project_slug, origin_image_id FROM photo_provenance WHERE photo_key = %s',
        (world.a0,),
    ) == [(None, None)]
    # a copy of a kept copy is left alone: it names the kept copy's project, and that photo exists
    assert rows(
        pg,
        'SELECT origin_project_slug, origin_image_id FROM photo_provenance WHERE photo_key = %s',
        (world.c0,),
    ) == [(world.sa, world.ids[0])]
    # the audit row holds numbers only, the number kept among them
    purge = rows(
        pg, "SELECT counts FROM privacy_purges WHERE kind = 'photos' ORDER BY at DESC LIMIT 1", ()
    )
    assert purge[0][0]['kept'] == 1
    assert all(isinstance(v, int) for v in purge[0][0].values())
    kept_counts = rows(pg, 'SELECT counts FROM erasure_jobs WHERE project_id = %s', (world.a,))
    assert kept_counts[0][0]['kept'] == 1


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_kept_copy_that_already_holds_a_cleared_row_is_cleared_again_without_a_collision(
    pg: Any,
) -> None:
    world = _World(pg)
    # an earlier erase left a cleared row on the kept copy; a second photo it came from goes now too
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO photo_provenance (photo_key, project_id, kind) VALUES (%s, %s, 'combine')",
            (world.a0, world.a),
        )
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, '
            "origin_image_id) VALUES (%s, %s, 'combine', %s, %s)",
            (world.a0, world.a, world.lib, world.ids[1]),
        )
    world.run()
    assert rows(
        pg,
        'SELECT origin_project_slug, origin_image_id FROM photo_provenance WHERE photo_key = %s',
        (world.a0,),
    ) == [(None, None)]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_the_preview_returns_the_runs_answer_and_writes_nothing(pg: Any) -> None:
    world = _World(pg)
    subject = runner.TrashedBefore(dt.datetime.now(dt.UTC))
    before = world.counts()
    preview = asyncio.run(kept.kept_preview(world.library, subject))
    assert world.counts() == before
    explicit = asyncio.run(
        kept.kept_preview(world.library, runner.PhotoKeys(tuple(world.keys[:1])))
    )
    assert world.counts() == before
    assert explicit.n_photos == 1
    assert preview == world.run().kept_for_models


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_job_killed_after_a_copy_project_chunk_reports_the_same_kept_answer_after_resume(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = _World(pg)
    real = runner._photo_chunk
    copy_chunks = 0

    async def kill_second_copy_chunk(
        project: Any, row: Any, subject: Any, after_lock: Any = None
    ) -> Any:
        nonlocal copy_chunks
        if project.id != world.library:
            copy_chunks += 1
            if copy_chunks == 2:
                raise RuntimeError('worker killed')
        return await real(project, row, subject, after_lock)

    async def go() -> tuple[runner.ErasureResult, runner.ErasureResult]:
        subject = runner.TrashedBefore(dt.datetime.now(dt.UTC))
        job_id = job(pg, world.library)
        monkeypatch.setattr(runner, '_photo_chunk', kill_second_copy_chunk)
        with pytest.raises(RuntimeError, match='killed'):
            await runner.erase_photos(job_id, world.library, subject, reach_copies=True)
        async with asyncio.timeout(TIMEOUT_S):
            first = await runner.erase_photos(job_id, world.library, subject, reach_copies=True)
            again = await runner.erase_photos(job_id, world.library, subject, reach_copies=True)
        return first, again

    first, again = asyncio.run(go())
    assert copy_chunks > 2  # the killed call, then the resumed ones
    assert first == again
    assert first.kept_for_models.n_photos == 1
    assert [p.project for p in first.kept_for_models.projects] == [world.sa]
    left = rows(
        pg,
        'SELECT photo_key FROM photos WHERE photo_key = ANY(%s)',
        ([world.a0, world.a1, world.a2, world.b1, world.c0],),
    )
    assert {r[0] for r in left} == {world.a0, world.c0}


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_model_recorded_after_the_plan_was_read_still_keeps_its_copy(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = _World(pg)
    real = copies.plan_copies

    async def plan_then_train(*args: Any, **kwargs: Any) -> Any:
        layers = await real(*args, **kwargs)
        export = await _export(world.a, [world.a1])
        await _run_and_model(pg, world.a, export, 'late_model')
        return layers

    monkeypatch.setattr(copies, 'plan_copies', plan_then_train)
    result = world.run()

    left = rows(
        pg,
        'SELECT photo_key FROM photos WHERE photo_key = ANY(%s)',
        ([world.a0, world.a1, world.a2],),
    )
    assert {r[0] for r in left} == {world.a0, world.a1}
    assert [(p.project, p.n_photos) for p in result.kept_for_models.projects] == [(world.sa, 2)]
    assert rows(
        pg,
        'SELECT origin_project_slug FROM photo_provenance WHERE photo_key = %s',
        (world.a1,),
    ) == [(None,)]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_an_export_that_arrives_while_the_chunk_holds_its_photos_cannot_record_them(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other order: the chunk's lock on a photo comes first. The export's insert of the photo
    waits on it through the foreign key and then fails on the missing photo, so no export (and no
    model) can ever name a photo that was erased."""
    import threading

    import psycopg

    world = _World(pg)
    outcome: list[BaseException | None] = []

    def export_a1() -> None:
        try:
            with psycopg.connect(pg.conninfo('super')) as conn:
                export = conn.execute(
                    'INSERT INTO dataset_exports (project_id, kind, class_names, manifest_sha256, '
                    "artifact_prefix, split_seed) VALUES (%s, 'yolo', '{car}', 'x', 'exports/late', 1) "
                    'RETURNING id',
                    (world.a,),
                ).fetchone()
                assert export is not None
                conn.execute(
                    'INSERT INTO dataset_export_photos (export_id, project_id, photo_key) '
                    'VALUES (%s, %s, %s)',
                    (export[0], world.a, world.a1),
                )
            outcome.append(None)
        except psycopg.errors.ForeignKeyViolation as exc:
            outcome.append(exc)

    exporter = threading.Thread(target=export_a1)
    real = copies._late_protection

    def start_export_when_locked(project_id: Any, layer: Any) -> Any:
        step = real(project_id, layer)

        async def locked(session: Any, project: Any, keys: list[int]) -> Any:
            if world.a1 in keys and not exporter.is_alive() and not outcome:
                exporter.start()
            return await step(session, project, keys)

        return locked

    monkeypatch.setattr(copies, '_late_protection', start_export_when_locked)
    world.run()
    exporter.join(timeout=TIMEOUT_S)

    assert not exporter.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], psycopg.errors.ForeignKeyViolation)
    assert rows(
        pg, 'SELECT count(*) FROM dataset_export_photos WHERE photo_key = %s', (world.a1,)
    ) == [(0,)]
    assert rows(pg, 'SELECT count(*) FROM photos WHERE photo_key = %s', (world.a1,)) == [(0,)]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_photo_taken_out_of_the_trash_keeps_its_copies(pg: Any) -> None:
    """The library photos are deleted before their copies are looked for, so a photo restored from the
    trash is never one whose copies go: a restored photo is not in the chunk and its copies stay."""
    from _library_gf_seed import builder_for

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claim_payloads import Empty
    from src.services.record import human

    world = _World(pg)
    asyncio.run(
        human.run_gallery_act(
            world.library,
            kind='restore',
            params={},
            photo_keys=[world.keys[1]],
            build_for=builder_for(ClaimKind.UNTRASHED, Empty()),
        )
    )
    world.run()

    left = rows(
        pg, 'SELECT photo_key FROM photos WHERE photo_key = ANY(%s)', ([world.a1, world.b1],)
    )
    assert {r[0] for r in left} == {world.a1, world.b1}
    assert rows(pg, 'SELECT count(*) FROM photos WHERE photo_key = %s', (world.keys[1],)) == [(1,)]
