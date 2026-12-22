"""A restore of a point taken before the settings moved into the app (schema older than ``0104``).

The upgrade imported the ``.env`` values of 0.7.0 into the live database once and deleted the import file, so the
point's dump holds none of them: the prepare carries what the importer wrote and the copy lacks, and replaces nothing
the copy holds.

Offline: the rules run over rows, and the prepare's seed step over fake sessions. Against PostgreSQL (``-m db``,
pending the wave run): the values the real importer wrote land on a copy made before the import.
"""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from fixtures.job_rows import make_project
from fixtures.postgres import point_settings_at
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.db.repos.server_settings import Stored
from src.db.session import sync_deployment_tx, sync_session_factory
from src.domain import backup_words
from src.services.backup import restore, restore_settings as settings


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fixtures.postgres import PgDatabase

PROJECT = uuid.UUID('11111111-1111-4111-8111-111111111111')
GONE_PROJECT = uuid.UUID('22222222-2222-4222-8222-222222222222')
PROFILE = uuid.UUID('33333333-3333-4333-8333-333333333333')
PACK = uuid.UUID('44444444-4444-4444-8444-444444444444')
AXIS = 'detection_profile'


@pytest.mark.parametrize(
    ('revision', 'older'),
    [
        ('0070_transcript_link_key', True),
        ('0103_server_settings_key', True),
        ('0104_project_features', False),
        ('0106_face_traits_stage', False),
    ],
)
def test_only_a_point_older_than_the_moved_settings_carries_them(
    revision: str, older: bool
) -> None:
    assert settings.predates_settings(revision) is older


def _document(config_id: uuid.UUID, name: str, current: int, **over: Any) -> dict[str, Any]:
    return {
        'id': config_id,
        'project_id': PROJECT,
        'kind': 'region_profile',
        'name': name,
        'current_revision': current,
    } | over


def _revision(config_id: uuid.UUID, number: int, body: dict[str, Any]) -> dict[str, Any]:
    return {'config_id': config_id, 'revision': number, 'body': body}


def _activation(
    config_id: uuid.UUID, revision: int, *, project: uuid.UUID = PROJECT, axis: str = AXIS
) -> dict[str, Any]:
    return {
        'project_id': project,
        'axis': axis,
        'to_config_id': config_id,
        'to_revision': revision,
        'reason': 'activate',
    }


def _imported(**over: Any) -> settings.Imported:
    values: dict[str, Any] = {
        'server': None,
        'features': {},
        'documents': [],
        'revisions': [],
        'importer_revisions': set(),
        'activations': [],
    }
    return settings.Imported(**(values | over))


def _held(**over: Any) -> settings.Held:
    values: dict[str, Any] = {
        'server': None,
        'projects': {PROJECT},
        'documents': [],
        'revisions': [],
        'active': {},
        'touched': set(),
    }
    return settings.Held(**(values | over))


def test_an_imported_profile_the_copy_lacks_is_brought_over_and_activated() -> None:
    writes = settings.plan(
        _imported(
            documents=[_document(PROFILE, 'region', 2)],
            revisions=[
                _revision(PROFILE, 1, {'a': 1}),
                _revision(PROFILE, 2, {'a': 2}),
            ],
            importer_revisions={(PROFILE, 1)},
            activations=[_activation(PROFILE, 1)],
        ),
        _held(),
    )
    # A revision a person made after the import is not the importer's: it stays behind.
    assert [(d['id'], d['current_revision']) for d in writes.documents] == [(PROFILE, 1)]
    assert [(r['config_id'], r['revision']) for r in writes.revisions] == [(PROFILE, 1)]
    assert writes.activations == [_activation(PROFILE, 1)]
    assert writes.current_revisions == {}


def test_a_name_the_copy_already_holds_is_not_replaced() -> None:
    other = uuid.uuid4()
    writes = settings.plan(
        _imported(
            documents=[_document(PROFILE, 'region', 1)],
            revisions=[_revision(PROFILE, 1, {'a': 1})],
            importer_revisions={(PROFILE, 1)},
            activations=[_activation(PROFILE, 1)],
        ),
        _held(
            documents=[_document(other, 'region', 1)],
            revisions=[_revision(other, 1, {'a': 9})],
        ),
    )
    assert (writes.documents, writes.revisions, writes.activations) == ([], [], [])


@pytest.mark.parametrize(
    ('held_axis', 'touched'),
    [
        ({(PROJECT, AXIS): (PACK, 1)}, {(PROJECT, AXIS)}),  # another document is active
        ({}, {(PROJECT, AXIS)}),  # switched off
    ],
)
def test_the_copys_choice_on_an_axis_stands(
    held_axis: dict[tuple[uuid.UUID, str], tuple[uuid.UUID, int]],
    touched: set[tuple[uuid.UUID, str]],
) -> None:
    writes = settings.plan(
        _imported(
            documents=[_document(PROFILE, 'region', 1)],
            revisions=[_revision(PROFILE, 1, {'a': 1})],
            importer_revisions={(PROFILE, 1)},
            activations=[_activation(PROFILE, 1)],
        ),
        _held(active=held_axis, touched=touched),
    )
    assert writes.activations == []


@pytest.mark.parametrize(
    ('body', 'moves'), [({'a': 1, 'item_text_enabled': False}, True), ({'a': 2}, False)]
)
def test_an_imported_revision_of_an_active_profile_is_taken_only_when_it_only_adds(
    body: dict[str, Any], moves: bool
) -> None:
    writes = settings.plan(
        _imported(
            documents=[_document(PROFILE, 'plates', 2)],
            revisions=[_revision(PROFILE, 1, {'a': 1}), _revision(PROFILE, 2, body)],
            importer_revisions={(PROFILE, 2)},
            activations=[_activation(PROFILE, 2)],
        ),
        _held(
            documents=[_document(PROFILE, 'plates', 1)],
            revisions=[_revision(PROFILE, 1, {'a': 1})],
            active={(PROJECT, AXIS): (PROFILE, 1)},
            touched={(PROJECT, AXIS)},
        ),
    )
    assert writes.documents == []
    assert writes.current_revisions == ({PROFILE: 2} if moves else {})
    assert [r['revision'] for r in writes.revisions] == ([2] if moves else [])
    assert [a['to_revision'] for a in writes.activations] == ([2] if moves else [])


def test_a_project_the_copy_lacks_takes_nothing() -> None:
    writes = settings.plan(
        _imported(
            features={GONE_PROJECT: {'scores': 'on'}},
            documents=[_document(PROFILE, 'region', 1, project_id=GONE_PROJECT)],
            revisions=[_revision(PROFILE, 1, {})],
            importer_revisions={(PROFILE, 1)},
            activations=[_activation(PROFILE, 1, project=GONE_PROJECT)],
        ),
        _held(),
    )
    assert (writes.documents, writes.activations, writes.features) == ([], [], {})


def test_features_a_person_saved_since_the_copy_are_counted_as_not_carried() -> None:
    writes = settings.plan(_imported(features_edited={PROJECT, GONE_PROJECT}), _held())

    assert writes.features_not_carried == 1


def test_the_restore_says_which_settings_and_originals_did_not_come_over() -> None:
    said = backup_words.restore_left_out(
        {'originals_not_in_copy': 1, 'settings': {'features_not_carried': 2}}
    )

    assert said is not None
    assert '1 original file could not be put back' in said
    assert 'The features of 2 projects' in said
    assert backup_words.restore_left_out({'settings': {'features_not_carried': 0}}) is None
    trashed = backup_words.restore_left_out({'accounts': {'photos_in_trash': 2}})
    assert trashed is not None
    assert '2 photos that had been erased' in trashed
    assert 'unhide and unarchive' in trashed
    assert '30 days' in trashed


def test_server_sections_the_copy_holds_are_kept_and_the_others_added() -> None:
    writes = settings.plan(
        _imported(server={'email': {'host': 'live'}, 'sign_in': {'oidc_issuer': 'live'}}),
        _held(server=Stored({'email': {'host': 'dump'}}, 4)),
    )
    assert writes.server == {'email': {'host': 'dump'}, 'sign_in': {'oidc_issuer': 'live'}}
    nothing_new = settings.plan(
        _imported(server={'email': {'host': 'live'}}),
        _held(server=Stored({'email': {'host': 'dump'}}, 4)),
    )
    assert nothing_new.server is None


@pytest.mark.parametrize(
    ('revision', 'carried'), [('0070_transcript_link_key', True), ('0106_face_traits_stage', False)]
)
def test_the_prepare_carries_the_settings_for_an_old_point_only(
    revision: str, carried: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.backup.test_restore_prepare import REQUEST, TARGET

    written: list[dict[str, Any]] = []
    asked: list[tuple[Any, Any]] = []

    class FakeSession:
        def __init__(self, engine: Any) -> None:
            self.engine = engine

        def __enter__(self) -> FakeSession:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def connection(self, **_: Any) -> None:
            return None

        def begin(self) -> Any:
            return contextlib.nullcontext()

    def copy(live: Any, restored: Any) -> dict[str, int]:
        asked.append((live.engine.name, restored.engine.name))
        return {'documents': 1}

    monkeypatch.setattr(restore, 'Session', FakeSession)
    monkeypatch.setattr(
        restore.swap,
        'super_engine',
        lambda _s, name, **_k: SimpleNamespace(name=name, dispose=lambda: None),
    )
    monkeypatch.setattr(restore.runs_repo, 'copy_targets', lambda *_a: None)
    monkeypatch.setattr(
        restore.restore_accounts,
        'copy_live_security_state',
        lambda *_a: SimpleNamespace(as_detail=dict),
    )
    monkeypatch.setattr(restore.restore_settings, 'copy_imported_settings', copy)

    def insert(_session: Any, **kwargs: Any) -> bool:
        written.append(kwargs['detail'])
        return True

    monkeypatch.setattr(restore.runs_repo, 'insert_restore_running', insert)
    request = replace(REQUEST, point=replace(REQUEST.point, schema_revision=revision))
    settings: Any = SimpleNamespace(name='live')
    restore.LiveDeps(settings, TARGET, tmp_path).seed(request)
    if carried:
        assert asked == [('live', request.restore_db)]
        assert written[0]['settings'] == {'documents': 1}
    else:
        assert asked == []
        assert 'settings' not in written[0]


# --- against PostgreSQL (pending the wave run) -------------------------------------------------------------

VALUES = {
    'OP_SMTP_HOST': 'mail.example.test',
    'OP_SMTP_FROM': 'library@example.test',
    'OP_REGION_DETECTION_DETECTOR_MODEL': 'label_detector',
    'OP_SEMANTIC_SEARCH_ENABLED': 'false',
}


@pytest.fixture
def copy_db(
    pg_own: PgDatabase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[tuple[PgDatabase, str]]:
    """The live database, with one project, and a copy of it made before the import: what a 0.7.0 dump brought to
    head holds, which is none of the imported values."""
    live = pg_own.settings.name
    name = f'{live}_restore_old'
    make_project(pg_own)
    with psycopg.connect(pg_own.server.conninfo(), autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}" TEMPLATE "{live}"')  # nosec B608
    try:
        for bound in point_settings_at(pg_own, monkeypatch, tmp_path):
            yield bound, name
    finally:
        with psycopg.connect(pg_own.server.conninfo(), autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')  # nosec B608


def _carry(pg: PgDatabase, restored_name: str) -> dict[str, int]:
    live_engine = create_engine(pg.url('super'))
    engine = create_engine(pg.url('super').set(database=restored_name))
    try:
        with Session(live_engine) as live, Session(engine) as restored, restored.begin():
            return settings.copy_imported_settings(live, restored)
    finally:
        live_engine.dispose()
        engine.dispose()


def _rows(pg: PgDatabase, name: str, statement: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.server.conninfo(name), autocommit=True) as conn:
        return conn.execute(statement).fetchall()


IMPORTED_STATE = (
    "SELECT value FROM deployment_settings WHERE key = 'server_settings'",
    'SELECT project_id, features FROM project_settings WHERE features IS NOT NULL ORDER BY 1',
    (
        'SELECT d.project_id, d.name, r.revision, r.body FROM config_documents d '
        'JOIN config_revisions r ON r.config_id = d.id ORDER BY 1, 2, 3'
    ),
    'SELECT project_id, axis, config_id, revision FROM config_activations ORDER BY 1, 2',
)


@pytest.mark.db
def test_what_the_importer_wrote_lands_on_a_copy_made_before_it(
    copy_db: tuple[PgDatabase, str],
) -> None:
    from src.services.settings_import import importer

    pg, copy_name = copy_db
    with sync_session_factory()() as session, sync_deployment_tx(session, 'test: the upgrade'):
        importer.import_values(session, VALUES)
    live = [_rows(pg, pg.settings.name, statement) for statement in IMPORTED_STATE]
    assert all(live), 'the importer wrote all four kinds'

    first = _carry(pg, copy_name)
    assert [_rows(pg, copy_name, statement) for statement in IMPORTED_STATE] == live
    assert first['documents'] >= 1
    assert _carry(pg, copy_name) == {
        'server': 0,
        'features': 0,
        'documents': 0,
        'activations': 0,
        'features_not_carried': 0,
    }
