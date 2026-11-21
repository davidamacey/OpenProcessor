"""The training-set choice on PostgreSQL (pending the wave run): read, save and the detector list."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _config_fixtures import make_project
from _item_read_support import seed_items

from src.db.repos import settings as settings_repo, training_set as repo
from src.db.repos.config import RevisionConflictError
from src.db.session import async_session_factory, project_tx
from src.domain.training_choice import (
    TrainingChoice,
    TrainingChoiceInvalidError,
    choice_document,
    detector_ref,
)
from src.services.curation import training_set as service


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def project(pg) -> uuid.UUID:
    return make_project(pg, f'ts-{uuid.uuid4().hex[:12]}')


@pytest.fixture
def project_without_settings(pg) -> uuid.UUID:
    project = make_project(pg, f'ts-{uuid.uuid4().hex[:12]}')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM project_settings WHERE project_id = %s', (project,))
    return project


async def _read(project: uuid.UUID) -> TrainingChoice:
    async with async_session_factory()() as session, project_tx(session, project):
        return await repo.read_choice(session, project)


async def _put(project: uuid.UUID, expected: int, document: object) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await settings_repo.put_settings(
            session, project, expected_revision=expected, changes={'training_set': document}
        )


@pytest.mark.asyncio
async def test_a_project_that_never_chose_has_every_detector_in(pg_env, project) -> None:
    assert await _read(project) == TrainingChoice(1, ())


@pytest.mark.asyncio
async def test_a_project_with_no_settings_row_reads_revision_zero_and_inserts_on_save(
    pg_env, project_without_settings
) -> None:
    assert await _read(project_without_settings) == TrainingChoice(0, ())
    await _put(project_without_settings, 0, choice_document([detector_ref('a@1')]))
    assert await _read(project_without_settings) == TrainingChoice(1, (detector_ref('a@1'),))


@pytest.mark.asyncio
async def test_the_choice_is_the_same_in_a_new_session_and_keeps_name_and_version(
    pg_env, project, pg
) -> None:
    refs = [detector_ref('a'), detector_ref('b@2')]
    await _put(project, 1, choice_document(refs))
    assert await _read(project) == TrainingChoice(2, tuple(refs))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT training_set FROM project_settings WHERE project_id = %s', (project,)
        ).fetchone()
    assert row is not None
    stored = row[0]
    assert stored['excluded_detectors'][1] == {'id': 'b@2', 'name': 'b', 'version': '2'}


@pytest.mark.asyncio
async def test_a_detector_with_no_version_is_switched_off_and_stays_off(pg_env, project) -> None:
    await _put(project, 1, choice_document([detector_ref('plain')]))
    choice = await _read(project)
    assert [(ref.name, ref.version) for ref in choice.excluded] == [('plain', '')]


@pytest.mark.asyncio
async def test_a_stored_document_that_does_not_parse_is_refused(pg_env, project) -> None:
    await _put(project, 1, {'excluded_detectors': 'everything'})
    with pytest.raises(TrainingChoiceInvalidError):
        await _read(project)


# ---- the detector list -------------------------------------------------------------------------


def _seed(pg, project: uuid.UUID, rows: int) -> tuple[Any, list[int]]:
    """``rows`` objects with no detector, no label and nothing left out; the connection and the keys."""
    conn = psycopg.connect(pg.conninfo('super'), autocommit=True)
    seed_items(conn, project, rows)
    conn.execute(
        'UPDATE item_state SET detector_analyser_id = NULL, class_validated = false, '
        'excluded = false, excluded_reason = NULL WHERE project_id = %s',
        (project,),
    )
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key', (project,)
        )
    ]
    return conn, keys


def _assign(conn: Any, keys: list[int], analyser_id: int, *, validated: int = 0, left_out: int = 0):
    """Give ``keys`` to a detector; the first ``validated`` are labelled, the next ``left_out``
    labelled and left out."""
    conn.execute(
        'UPDATE item_state SET detector_analyser_id = %s WHERE item_key = ANY(%s)',
        (analyser_id, keys),
    )
    conn.execute(
        'UPDATE item_state SET class_validated = true WHERE item_key = ANY(%s)',
        (keys[: validated + left_out],),
    )
    conn.execute(
        "UPDATE item_state SET excluded = true, excluded_reason = 'left_out_of_training' "
        'WHERE item_key = ANY(%s)',
        (keys[validated : validated + left_out],),
    )


async def _list(project: uuid.UUID, cap: int = 10_000) -> list[repo.DetectorCount]:
    async with async_session_factory()() as session, project_tx(session, project):
        return await repo.detectors_with_counts(session, project, cap)


@pytest.mark.asyncio
async def test_the_list_counts_each_detectors_objects_and_its_labelled_ones(pg_env, project, pg):
    conn, keys = _seed(pg, project, 7)
    plain = seed.analyser(conn, name='plain', version='')
    _assign(conn, keys[:5], plain, validated=2, left_out=1)  # 5 objects, 2 labelled (1 left out)
    rows = await _list(project)
    assert rows == [repo.DetectorCount('plain', '', 5, 2, False)]


@pytest.mark.asyncio
async def test_two_versions_of_one_model_are_two_rows_and_two_config_hashes_are_one(
    pg_env, project, pg
):
    conn, keys = _seed(pg, project, 9)
    v1 = seed.analyser(conn, name='m', version='1')
    v2 = seed.analyser(conn, name='m', version='2')
    conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('detector', 'm', '2', %s)",
        ('d' * 64,),
    )
    v2b = conn.execute(
        "SELECT analyser_id FROM analysers WHERE name = 'm' AND version = '2' AND config_sha256 = %s",
        ('d' * 64,),
    ).fetchone()[0]
    _assign(conn, keys[:2], v1)
    _assign(conn, keys[2:5], v2)
    _assign(conn, keys[5:9], v2b, validated=4)
    rows = await _list(project)
    assert [tuple(r) for r in rows] == [('m', '1', 2, 0, False), ('m', '2', 7, 4, False)]


@pytest.mark.asyncio
async def test_other_projects_objects_and_other_analyser_kinds_are_not_listed(pg_env, project, pg):
    conn, keys = _seed(pg, project, 4)
    other = make_project(pg, f'ts-{uuid.uuid4().hex[:12]}')
    other_keys = _seed(pg, other, 3)[1]
    mine, theirs = seed.analyser(conn, name='mine'), seed.analyser(conn, name='theirs')
    vlm = seed.analyser(conn, kind='vlm', name='reader')
    _assign(conn, keys[:2], mine)
    _assign(conn, keys[2:], vlm)
    _assign(conn, other_keys, theirs)
    assert [tuple(r) for r in await _list(project)] == [('mine', '1', 2, 0, False)]


@pytest.mark.asyncio
async def test_a_count_stops_at_the_cap_and_says_so(pg_env, project, pg):
    conn, keys = _seed(pg, project, 9)
    big, small = seed.analyser(conn, name='big'), seed.analyser(conn, name='small')
    _assign(conn, keys[:6], big, validated=6)
    _assign(conn, keys[6:8], small)
    rows = {r.name: r for r in await _list(project, cap=3)}
    assert tuple(rows['big']) == ('big', '1', 3, 3, True)
    assert tuple(rows['small']) == ('small', '1', 2, 0, False)


@pytest.mark.asyncio
async def test_a_redetected_item_counts_for_its_current_detector_only(pg_env, project, pg):
    from tests.domain.fold_support import detection, folded, inputs

    conn, keys = _seed(pg, project, 2)
    old, new = (
        seed.analyser(conn, name='m', version='1'),
        seed.analyser(conn, name='m', version='2'),
    )
    state = folded(
        inputs(detections=[detection(at=0, analyser_id=old), detection(at=9, analyser_id=new)])
    ).state
    assert state.detector_analyser_id == new
    _assign(conn, keys[:1], old)
    conn.execute(
        'UPDATE item_state SET detector_analyser_id = %s WHERE item_key = %s',
        (state.detector_analyser_id, keys[0]),
    )
    assert [tuple(r) for r in await _list(project)] == [('m', '2', 1, 0, False)]


# ---- the service on the database ----------------------------------------------------------------


@pytest.fixture
def profile(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """The active profile's detectors, ``(model, version)``; empty unless a test fills it."""
    detectors: list[tuple[str, str | None]] = []

    async def profiles() -> Any:
        return SimpleNamespace(
            detectors=[
                SimpleNamespace(detector_model=name, detector_version=version, name='item')
                for name, version in detectors
            ]
        )

    monkeypatch.setattr(service, 'refreshed_ingest_profiles', profiles)
    return detectors


async def _save(project: uuid.UUID, ids: list[str], expected: int) -> TrainingChoice:
    async with async_session_factory()() as session:
        return await service.save_choice(session, project, ids, expected_revision=expected)


async def _view(project: uuid.UUID) -> Any:
    async with async_session_factory()() as session:
        return await service.read_training_set(session, project)


@pytest.mark.asyncio
async def test_a_profile_detector_with_no_object_is_listed_with_zero(pg_env, project, pg, profile):
    conn, keys = _seed(pg, project, 2)
    _assign(conn, keys, seed.analyser(conn, name='m', version='1'))
    profile.extend([('m', '1'), ('idle', None)])
    view = await _view(project)
    assert [(d.id, d.n_objects, d.n_labelled) for d in view.detectors] == [
        ('idle', 0, 0),
        ('m@1', 2, 0),
    ]
    assert all(d.in_training_set for d in view.detectors)


@pytest.mark.asyncio
async def test_a_save_on_a_project_with_no_settings_row_inserts_it_and_survives_a_new_session(
    pg_env, project_without_settings, pg, profile
):
    project = project_without_settings
    conn, keys = _seed(pg, project, 2)
    _assign(conn, keys, seed.analyser(conn, name='m', version='2'))
    assert (await _view(project)).revision == 0
    saved = await _save(project, ['m@2'], 0)
    assert saved.revision == 1
    view = await _view(project)
    assert (view.revision, [d.in_training_set for d in view.detectors]) == (1, [False])


@pytest.mark.asyncio
async def test_a_detector_with_no_version_is_switched_off_through_the_service_and_stays_off(
    pg_env, project, pg, profile
):
    conn, keys = _seed(pg, project, 2)
    _assign(conn, keys, seed.analyser(conn, name='plain', version=''))
    await _save(project, ['plain'], 1)
    view = await _view(project)
    assert [(d.id, d.version, d.in_training_set) for d in view.detectors] == [('plain', '', False)]


@pytest.mark.asyncio
async def test_a_save_of_another_setting_makes_the_choice_save_stale(pg_env, project, pg, profile):
    conn, keys = _seed(pg, project, 2)
    _assign(conn, keys, seed.analyser(conn, name='m', version='1'))
    async with async_session_factory()() as session, project_tx(session, project):
        await settings_repo.put_settings(
            session, project, expected_revision=1, changes={'location_policy': 'drop'}
        )
    with pytest.raises(RevisionConflictError):
        await _save(project, ['m@1'], 1)
    assert (await _read(project)).excluded == ()
