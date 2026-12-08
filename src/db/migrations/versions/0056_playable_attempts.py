"""How many times a prepared copy was tried, and for which file facts.

Revision ID: 0056_playable_attempts
Revises: 0055_query_indexes

Lane c-storyboard. A failed ``video_playables`` row is deleted and a new one inserted for each new attempt, so
nothing said how often a version of a video had been tried or whether the video's facts (duration, size, codec)
had changed since: the prepare-ahead pass could only skip every failed version, and a person had to ask for each
retry. Two columns on the row now carry both:

* ``attempts`` (smallint, default 1): the attempt this row is. The next attempt of the same facts inserts
  ``attempts + 1`` and the pass stops retrying after ``prepare_retry.MAX_ATTEMPTS``; attempts at other facts start at 1.
* ``facts_digest`` (text, NULL): a short digest of the stream facts the attempt was started with
  (``prepare_retry.facts_digest``). A failed row whose digest differs from the video's current one is retried at
  once, whatever its wait. NULL (rows made before this revision) differs from every digest, so each old failure is
  retried once.

Both are plain additions: a constant default is a catalogue change in PostgreSQL 18 and a nullable column with no
default rewrites nothing. No index, grant or policy changes: the rows are still read by ``(photo_key, mode)``.
The downgrade drops the columns.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, fast default,
https://www.postgresql.org/docs/18/sql-altertable.html).
"""

from __future__ import annotations

from alembic import op


revision = '0056_playable_attempts'
down_revision = '0055_query_indexes'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        'ALTER TABLE video_playables ADD COLUMN attempts smallint NOT NULL DEFAULT 1, '
        'ADD COLUMN facts_digest text'
    )


def downgrade() -> None:
    op.execute('ALTER TABLE video_playables DROP COLUMN facts_digest, DROP COLUMN attempts')
