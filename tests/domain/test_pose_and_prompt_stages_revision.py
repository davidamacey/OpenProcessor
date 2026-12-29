"""Revision 0078_pose_and_prompt_stages with no database: the frozen lists, the body rewrites, the order of the
statements and the model the column must match.

The expectations are written here from the plan (``docs/design/v080_rust/13_video_stage_choice_plan.md`` sections
4.6, 4.7 and 4.13). What needs a server (the column and the check created, the stored documents and the set bodies
moved, the downgrade) is ``tests/db/test_pose_and_prompt_stages_migration.py``, pending the wave run.
"""

from __future__ import annotations

import json
import re
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from _switch_sets import faces_switch
from sqlalchemy import CheckConstraint

from src.db.base import Base
from src.db.migrations.schema_0078 import apply, changes
from src.db.models.items import Detection
from src.db.repos.config_base import body_sha256
from src.domain.processing_choice import resolve_choice, stored_form


if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest

    from src.domain.processing_choice import ChoiceKind


class _Conn:
    """A connection that answers the three reads of the revision and records every statement."""

    def __init__(self, bodies: list[tuple[Any, ...]], active_on: set[tuple[Any, Any]]) -> None:
        self.bodies, self.active_on = bodies, active_on
        self.calls: list[tuple[str, Any]] = []

    def execute(self, statement: Any, params: Any = None) -> Any:
        text = str(statement)
        self.calls.append((text, params))
        if text == changes.ACTIVE_ON:
            return list(self.active_on)
        if text in (changes.BODIES_WITH_KEY, changes.ALL_BODIES):
            if text == changes.BODIES_WITH_KEY:
                return [b for b in self.bodies if changes.RUN_ON_INGEST in b[2]]
            return list(self.bodies)
        return []


AUTOCOMMIT_BEGIN = '<autocommit block>'
AUTOCOMMIT_END = '</autocommit block>'


class _Context:
    """Alembic's ``MigrationContext`` as far as the revision uses it: ``autocommit_block`` commits the open
    transaction, runs its statements outside any, and begins a new one."""

    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    @contextmanager
    def autocommit_block(self) -> Iterator[None]:
        self.conn.calls.append((AUTOCOMMIT_BEGIN, None))
        yield
        self.conn.calls.append((AUTOCOMMIT_END, None))


class _Op:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    def get_context(self) -> _Context:
        return _Context(self.conn)

    def get_bind(self) -> _Conn:
        return self.conn

    def execute(self, statement: str) -> None:
        self.conn.calls.append((statement, None))


def _run(
    monkeypatch: pytest.MonkeyPatch,
    run: Any,
    bodies: list[tuple[Any, ...]],
    active_on: set[tuple[Any, Any]] | None = None,
) -> list[tuple[str, Any]]:
    conn = _Conn(bodies, active_on or set())
    monkeypatch.setattr(apply, 'op', _Op(conn))
    run()
    return conn.calls


def _sql(calls: list[tuple[str, Any]]) -> list[str]:
    return [text for text, _ in calls]


CONFIG = uuid.uuid4()


def test_the_frozen_full_documents_are_what_the_live_full_preset_stores() -> None:
    """The two literals are a copy; this pins them to today's preset (a later revision that changes the preset
    writes its own literal and changes this expectation with it)."""
    kinds: tuple[ChoiceKind, ...] = ('library', 'workspace')
    for kind in kinds:
        live = resolve_choice(kind, preset='full', allowed=faces_switch(False))
        # ``expressions`` (plan 17), ``face_traits`` (card F7a) and ``classify`` (card J5) came after this revision:
        # their own revisions add the keys
        later = {'obb', 'classify', 'expressions', 'face_traits'}
        stored = {k: v for k, v in stored_form(live)['stages'].items() if k not in later}
        assert json.loads(changes.FULL_STAGES[kind]) == stored, kind


def test_the_column_and_the_check_are_the_ones_of_the_model() -> None:
    table = Base.metadata.tables[Detection.__tablename__]
    assert str(table.c.keypoints.type).startswith('ARRAY')
    assert table.c.keypoints.nullable
    checks = {c.name: str(c.sqltext) for c in table.constraints if isinstance(c, CheckConstraint)}
    assert changes.KEYPOINTS_CHECK in checks
    assert checks[changes.KEYPOINTS_CHECK] == 'keypoints IS NULL OR cardinality(keypoints) % 3 = 0'
    add = next(s for s in changes.ADD_KEYPOINTS if 'ADD CONSTRAINT' in s)
    assert f'CHECK ({checks[changes.KEYPOINTS_CHECK]})' in add


def test_the_check_is_added_not_valid_then_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``ADD CONSTRAINT`` holds ``ACCESS EXCLUSIVE`` until its transaction ends, so the validation scan runs in
    an autocommit block after the DDL committed, under the lock it needs (reads and writes go on), and every wait
    is bounded by ``lock_timeout``."""
    statements = changes.ADD_KEYPOINTS
    assert statements[0].startswith(
        'ALTER TABLE detections ADD COLUMN IF NOT EXISTS keypoints real[]'
    )
    assert 'NOT VALID' in statements[2]
    assert (
        f'ALTER TABLE detections VALIDATE CONSTRAINT {changes.KEYPOINTS_CHECK}'
    ) == changes.VALIDATE_KEYPOINTS
    assert changes.VALIDATE_KEYPOINTS not in statements
    sql = _sql(_run(monkeypatch, apply.upgrade_all, []))
    bound = f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'"
    assert sql[0] == bound
    assert sql[1 : 1 + len(statements)] == list(statements)
    begin, end = sql.index(AUTOCOMMIT_BEGIN), sql.index(AUTOCOMMIT_END)
    assert sql[begin + 1 : end] == [
        f"SET lock_timeout = '{changes.LOCK_TIMEOUT}'",
        changes.VALIDATE_KEYPOINTS,
        'RESET lock_timeout',
    ]
    assert sql.index(statements[2]) < begin < end < sql.index(changes.STAGES_UP)


def test_the_stored_documents_move_in_one_statement_over_project_settings() -> None:
    sql = changes.STAGES_UP
    assert sql.count('UPDATE project_settings') == 1
    assert "'pose'" in sql
    assert "'open_vocab'" in sql
    # a document that already holds both keys is not matched again
    assert re.search(
        r"NOT \(s\.processing -> 'stages' \? 'pose' AND s\.processing -> 'stages' \? 'open_vocab'\)",
        sql,
    )
    # the project with no stored choice is written only when its active set ran on ingest
    assert 's.processing IS NULL AND a.project_id IS NOT NULL' in sql


def test_a_key_that_is_there_leaves_the_body_and_nothing_else_changes() -> None:
    body = {'display_name': 'street', 'targets': [], 'run_on_ingest': True, 'dedup_iou': 0.5}
    assert changes.without_run_on_ingest(body) == {
        'display_name': 'street',
        'targets': [],
        'dedup_iou': 0.5,
    }


def test_a_body_with_nothing_to_remove_is_left_alone_so_a_rerun_changes_nothing() -> None:
    assert changes.without_run_on_ingest({'targets': []}) is None
    assert changes.without_run_on_ingest('not a body') is None


def test_the_key_comes_back_only_where_the_value_differs() -> None:
    assert changes.with_run_on_ingest({'targets': []}, False) == {
        'targets': [],
        'run_on_ingest': False,
    }
    assert changes.with_run_on_ingest({'run_on_ingest': True}, True) is None
    assert changes.with_run_on_ingest({'run_on_ingest': True}, False) == {'run_on_ingest': False}


def test_the_upgrade_rewrites_each_body_with_the_trigger_off_and_the_hash_recomputed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keep = {'targets': [], 'run_on_ingest': False}
    calls = _run(monkeypatch, apply.upgrade_all, [(CONFIG, 3, keep), (CONFIG, 4, {'targets': []})])
    sql = _sql(calls)
    assert sql.index(changes.ADD_KEYPOINTS[0]) < sql.index(changes.STAGES_UP)
    # the settings read the bodies' flag, so they move before the bodies lose it
    assert sql.index(changes.STAGES_UP) < sql.index(changes.BODIES_WITH_KEY)
    off = sql.index('ALTER TABLE config_revisions DISABLE TRIGGER config_revisions_immutable')
    update = sql.index(changes.UPDATE_BODY)
    on = sql.index('ALTER TABLE config_revisions ENABLE TRIGGER config_revisions_immutable')
    assert off < update < on
    [(_, params)] = [c for c in calls if c[0] == changes.UPDATE_BODY]
    assert params == [
        {
            'config_id': CONFIG,
            'revision': 3,
            'body': json.dumps({'targets': []}),
            'sha': body_sha256({'targets': []}),
        }
    ]


def test_the_upgrade_leaves_the_trigger_alone_when_no_body_holds_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _run(monkeypatch, apply.upgrade_all, [(CONFIG, 1, {'targets': []})])
    assert not [s for s in _sql(calls) if 'config_revisions_immutable' in s]
    assert changes.UPDATE_BODY not in _sql(calls)


def test_the_downgrade_says_run_on_ingest_on_the_active_revision_of_a_project_that_had_the_stage_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = uuid.uuid4()
    bodies = [(CONFIG, 1, {'targets': []}), (CONFIG, 2, {'targets': []}), (other, 1, {'t': 1})]
    calls = _run(monkeypatch, apply.downgrade_all, bodies, active_on={(CONFIG, 2)})
    [(_, params)] = [c for c in calls if c[0] == changes.UPDATE_BODY]
    said = {(p['config_id'], p['revision']): json.loads(p['body'])['run_on_ingest'] for p in params}
    assert said == {(CONFIG, 1): False, (CONFIG, 2): True, (other, 1): False}
    for p in params:
        assert p['sha'] == body_sha256(json.loads(p['body']))
    sql = _sql(calls)
    assert sql.index(changes.ACTIVE_ON) < sql.index(changes.UPDATE_BODY)
    # the settings keep their two keys until the bodies were rewritten from them
    assert sql.index(changes.UPDATE_BODY) < sql.index(changes.STAGES_DOWN)
    assert sql[-len(changes.DROP_KEYPOINTS) :] == list(changes.DROP_KEYPOINTS)
    assert sql.index(changes.STAGES_DOWN) < sql.index(changes.DROP_KEYPOINTS[0])


def test_the_downgrade_drops_the_check_before_the_column() -> None:
    assert changes.DROP_KEYPOINTS[0].startswith('ALTER TABLE detections DROP CONSTRAINT IF EXISTS')
    assert changes.DROP_KEYPOINTS[1].endswith('DROP COLUMN IF EXISTS keypoints')


def test_the_downgrade_removes_both_keys_and_moves_the_revision() -> None:
    sql = changes.STAGES_DOWN
    assert "- 'pose' - 'open_vocab'" in sql
    assert 'revision = revision + 1' in sql
