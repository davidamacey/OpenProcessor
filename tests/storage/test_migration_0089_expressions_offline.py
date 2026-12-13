"""Revision 0089_expressions_stage adds the stored key of the ``expressions`` stage (SQL checked with no database).

Pending the wave run: ``tests/db/test_expressions_stage_migration.py`` on a PostgreSQL 18 with stored documents.
"""

from __future__ import annotations

import importlib

from src.domain.processing_choice import FAMILIES, STAGES


MODULE = importlib.import_module('src.db.migrations.versions.0089_expressions_stage')


def test_the_revision_follows_0088() -> None:
    assert MODULE.revision == '0089_expressions_stage'
    assert MODULE.down_revision == '0088_camera_clocks'


def test_the_up_statement_adds_the_key_once_and_raises_the_revision() -> None:
    sql = str(MODULE.ADD_KEY)
    assert "'{stages,expressions}'" in sql
    assert "NOT (s.processing -> 'stages' ? 'expressions')" in sql
    assert 's.revision + 1' in sql


def test_only_a_stored_full_library_gets_the_stage_on() -> None:
    sql = str(MODULE.ADD_KEY)
    assert "p.kind = 'library' AND s.processing ->> 'preset' = 'full'" in sql


def test_the_down_statement_drops_the_key_and_raises_the_revision() -> None:
    sql = str(MODULE.DROP_KEY)
    assert "- 'expressions'" in sql
    assert 'revision = revision + 1' in sql


def test_the_stage_it_adds_is_a_stored_key_of_the_live_choice() -> None:
    assert 'expressions' in STAGES
    assert 'expressions' not in FAMILIES['library'].switched
