"""A photo whose content changed is marked for the phone: the ``photos`` UPDATE marking trigger.

Revision ID: 0046_phone_marks_photo_content
Revises: 0045_photo_source_version

A photo edited in place keeps its id (``docs/design/changed_file_same_photo_plan.md``), so no tombstone and new
photo reach a phone; the ``photo.v1`` row's ``content_etag`` changes instead, and the app downloads the files
again. This revision replaces the ``phone_marks_photos`` function (it now also handles ``UPDATE``, marking a photo
whose ``content_sha256`` or ``imohash`` changed) and creates the ``phone_marks_update`` trigger on ``photos``.
Both steps are repeatable, because a fresh database already gets them from revision 0039, which renders the
current ``schema_0039/phone_marks.py``: ``CREATE OR REPLACE FUNCTION`` and ``DROP TRIGGER IF EXISTS`` then
``CREATE TRIGGER``. No backfill: every photo already has its mark, and the next change of content bumps it.

``CREATE TRIGGER`` takes a ``SHARE ROW EXCLUSIVE`` lock on ``photos`` for the statement, a catalogue change that
rewrites no row. The downgrade drops the trigger only; the function stays, as it marks nothing without it.

Official documentation read: PostgreSQL 18 CREATE TRIGGER (transition tables allow no column list; locks;
https://www.postgresql.org/docs/18/sql-createtrigger.html), CREATE FUNCTION (``OR REPLACE`` keeps owner and
privileges; https://www.postgresql.org/docs/18/sql-createfunction.html), ALTER TABLE
(https://www.postgresql.org/docs/18/sql-altertable.html), DROP TRIGGER
(https://www.postgresql.org/docs/18/sql-droptrigger.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0039 import phone_marks


revision = '0046_phone_marks_photo_content'
down_revision = '0045_photo_source_version'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        phone_marks.PHOTOS_FUNCTION.replace('CREATE FUNCTION', 'CREATE OR REPLACE FUNCTION', 1)
    )
    op.execute(f'DROP TRIGGER IF EXISTS {phone_marks.trigger_name("update")} ON photos')
    op.execute(phone_marks.trigger_statement('photos', 'update'))


def downgrade() -> None:
    op.execute(f'DROP TRIGGER {phone_marks.trigger_name("update")} ON photos')
