"""Revision 0106_face_traits_stage adds the stored key of the ``face_traits`` stage (SQL checked with no database).

Pending the wave run: ``tests/db/test_face_traits_stage_migration.py`` on a PostgreSQL 18 with stored documents.
"""

from __future__ import annotations

import importlib

from src.domain.processing_choice import FAMILIES, STAGES


MODULE = importlib.import_module('src.db.migrations.versions.0106_face_traits_stage')


def test_the_revision_follows_0102_and_fits_the_version_column() -> None:
    assert MODULE.revision == '0106_face_traits_stage'
    assert len(MODULE.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert MODULE.down_revision == '0102_photo_machine_captions'


def test_the_up_statement_adds_the_key_off_once_and_raises_the_revision() -> None:
    sql = str(MODULE.ADD_KEY)
    assert "'{stages,face_traits}', 'false'::jsonb" in sql
    assert "NOT (processing -> 'stages' ? 'face_traits')" in sql
    assert 'revision = revision + 1' in sql


def test_the_down_statement_drops_the_key_and_raises_the_revision() -> None:
    sql = str(MODULE.DROP_KEY)
    assert "- 'face_traits'" in sql
    assert 'revision = revision + 1' in sql


def test_the_stage_it_adds_is_a_stored_key_of_the_live_choice() -> None:
    assert 'face_traits' in STAGES
    assert all('face_traits' not in family.switched for family in FAMILIES.values())
