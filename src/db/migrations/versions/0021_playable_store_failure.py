"""``video_playables.failure``: the closed reason ``store_unavailable``.

Revision ID: 0021_playable_store_failure
Revises: 0020a_utility_by_metadata

With the store on a bucket a preparation job (remux, HLS) can fail because the bucket could not be reached or
refused a transfer. The row used to stay ``preparing`` until it was reaped as ``job_lost``; it now ends
``failed`` with ``store_unavailable`` and a new attempt may be asked at once (``lifecycle.RETRYABLE``).

The closed list is a ``CHECK`` constraint, so the constraint is replaced: dropped and added again with
the eight words. ``video_playables`` holds at most two rows per video (a remux and a transcode), so
re-checking its rows under the ``ACCESS EXCLUSIVE`` lock of ``ALTER TABLE`` is short, and the owner role's
``lock_timeout`` (60 s, ``src/db/roles.py``) ends a wait behind a long transaction (PostgreSQL 18,
ALTER TABLE: https://www.postgresql.org/docs/18/sql-altertable.html). No index and no query changes.
A database made by revision 0019 after this change already has the eight words (``0019`` reads
``PLAYABLE_FAILURES``), so the drop is ``IF EXISTS`` and the add is the same in both cases.

The downgrade restores the seven words; a row that holds ``store_unavailable`` is first set to
``job_lost``, the reason it had before this revision.
"""

from __future__ import annotations

from alembic import op


revision = '0021_playable_store_failure'
down_revision = '0020a_utility_by_metadata'
branch_labels = None
depends_on = None

_BEFORE = (
    'source_unreadable',
    'unsupported_input',
    'out_of_space',
    'timeout',
    'encoder_unavailable',
    'cancelled',
    'job_lost',
)
_AFTER = (*_BEFORE, 'store_unavailable')


def _replace_check(words: tuple[str, ...]) -> None:
    listed = ', '.join(f"'{word}'" for word in words)
    op.execute('ALTER TABLE video_playables DROP CONSTRAINT IF EXISTS ck_video_playables_failure')
    op.execute(  # nosec B608  the closed list above
        'ALTER TABLE video_playables ADD CONSTRAINT ck_video_playables_failure '
        f'CHECK (failure IS NULL OR failure IN ({listed}))'
    )


def upgrade() -> None:
    _replace_check(_AFTER)


def downgrade() -> None:
    op.execute(
        "UPDATE video_playables SET failure = 'job_lost' WHERE failure = 'store_unavailable'"
    )
    _replace_check(_BEFORE)
