"""Revision 0113_classify_stage adds the stored key of the ``classify`` stage (SQL checked with no database).

The run on a PostgreSQL 18 with stored documents is pending the wave run.
"""

from __future__ import annotations

import importlib

from src.domain.processing_choice import FAMILIES, STAGES


MODULE = importlib.import_module('src.db.migrations.versions.0113_classify_stage')


def test_the_revision_follows_0112_and_fits_the_version_column() -> None:
    assert MODULE.revision == '0113_classify_stage'
    assert len(MODULE.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert MODULE.down_revision == '0112_class_former_names'


def test_the_up_statement_adds_the_key_off_once_and_raises_the_revision() -> None:
    sql = str(MODULE.ADD_KEY)
    assert "'{stages,classify}', 'false'::jsonb" in sql
    assert "NOT (processing -> 'stages' ? 'classify')" in sql
    assert 'revision = revision + 1' in sql


def test_the_down_statement_drops_the_key_and_raises_the_revision() -> None:
    sql = str(MODULE.DROP_KEY)
    assert "- 'classify'" in sql
    assert 'revision = revision + 1' in sql


def test_the_stage_it_adds_is_a_stored_key_of_the_live_choice_and_in_no_preset() -> None:
    assert 'classify' in STAGES
    assert all('classify' not in family.switched for family in FAMILIES.values())
