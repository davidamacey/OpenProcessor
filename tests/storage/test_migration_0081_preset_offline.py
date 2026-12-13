"""Revision 0081_photo_library_preset rewrites the stored preset name and back (SQL checked with no database).

Pending the wave run: the same on a PostgreSQL 18 with a stored ``like_immich`` document.
"""

from __future__ import annotations

import importlib

from src.domain.processing_choice import PRESET_STAGES


MODULE = importlib.import_module('src.db.migrations.versions.0081_photo_library_preset')


def test_the_revision_follows_0080() -> None:
    assert MODULE.revision == '0081_photo_library_preset'
    assert MODULE.down_revision == '0080_privacy_and_video_reads'


def test_the_statement_renames_the_preset_and_raises_the_revision() -> None:
    sql = str(MODULE.RENAME)
    assert "jsonb_set(processing, '{preset}'" in sql
    assert "processing ->> 'preset' = :old" in sql
    assert 'revision = revision + 1' in sql
    assert (MODULE.OLD, MODULE.NEW) == ('like_immich', 'photo_library')


def test_the_old_name_is_no_preset() -> None:
    assert 'photo_library' in PRESET_STAGES
    assert 'like_immich' not in PRESET_STAGES
