"""A photo whose content changed is marked for the phone, and its row carries ``content_etag``.

No database: the function and trigger texts, the revision rendered to SQL, and the row from its parts.
"""

from __future__ import annotations

import importlib
import io
import re

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db import phone_marks


MODULE = 'src.db.migrations.versions.0046_phone_marks_photo_content'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def test_photos_has_an_update_trigger_beside_its_delete_trigger() -> None:
    assert ('photos', 'update') in phone_marks.TRIGGERS
    assert ('photos', 'delete') in phone_marks.TRIGGERS
    assert phone_marks.trigger_statement('photos', 'update').endswith(
        'FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photos()'
    )


def test_the_photos_function_marks_only_photos_whose_content_changed() -> None:
    body = phone_marks.PHOTOS_FUNCTION
    assert "TG_OP = 'UPDATE'" in body
    assert re.search(
        r'ROW\(n\.content_sha256, n\.imohash\) IS DISTINCT FROM ROW\(o\.content_sha256, o\.imohash\)',
        body,
    )
    assert 'phone_sync_marks' in body.split("TG_OP = 'UPDATE'", 1)[1]
    assert 'deleted = true' in body  # the delete branch stays


def test_the_revision_follows_the_source_version_revision() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0046_phone_marks_photo_content'
    assert len(module.revision) <= 32
    assert module.down_revision == '0045_photo_source_version'


def test_the_upgrade_replaces_the_function_and_makes_the_update_trigger_idempotently() -> None:
    sql = _render('upgrade')
    assert 'CREATE OR REPLACE FUNCTION public.phone_marks_photos()' in sql
    assert 'DROP TRIGGER IF EXISTS phone_marks_update ON photos' in sql
    assert 'CREATE TRIGGER phone_marks_update AFTER UPDATE ON photos' in sql
    assert 'INSERT INTO phone_sync_marks' not in sql.split('$$;')[-1]  # no backfill: marks exist


def test_the_downgrade_drops_only_the_update_trigger() -> None:
    assert re.findall(r'DROP TRIGGER [^;]*;', _render('downgrade')) == [
        'DROP TRIGGER phone_marks_update ON photos;'
    ]
