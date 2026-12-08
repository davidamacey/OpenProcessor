"""The locked folder and the uploaded-bytes counter: what chapter 13 adds to the library tables.

``photo_state.locked`` and ``locked_at`` are the fold output of the new claim kind ``locked_set`` (the person
moved a photo into, or out of, their locked folder). A locked photo is hidden too (``NOT locked OR hidden``,
decision D13), so every list that already leaves hidden photos out leaves it out. The column has a constant
default, so PostgreSQL changes the catalogue and rewrites nothing (PostgreSQL 18 ALTER TABLE, notes). The
partial index ``ix_photo_state_locked`` (statement A13, the locked list of a library on the timeline order)
holds only the locked rows, a few. It is built in the revision's transaction: the column it reads is added
by this revision, and ``CREATE INDEX CONCURRENTLY`` cannot run inside the transaction that adds it.

``locked_set`` is seeded into ``claim_kinds`` from the catalogue (``src/domain/claim_kinds.py``), the way
``schema_0010.security.seed_claim_kinds`` seeds the others. A claim is never deleted, so a lock cannot be
removed once made: the downgrade refuses, naming the count, while a ``locked_set`` claim exists, because
dropping the flag would turn locked photos into ordinary hidden ones without saying so.

The counted kind ``uploaded_originals`` (``src/db/size_counters.py``) puts the bytes of the stored originals
of a project, for a quota, on the same slot counters as ``items`` and ``text_lines``: the functions are
replaced by their kind-aware form, the four triggers go on ``photos`` and the first count runs in the same
transaction, so no row is missed or counted twice (the pattern of ``0019g_project_data_sizes``). Uploaded
videos are not counted: a video is scanned from a folder and has no stored original yet.
"""

from __future__ import annotations

from typing import Final

from src.db import size_counters
from src.domain.claim_kinds import KINDS, ClaimKind


PHOTO_STATE_STATEMENTS: Final[tuple[str, ...]] = (
    'ALTER TABLE photo_state ADD COLUMN locked boolean NOT NULL DEFAULT false',
    'ALTER TABLE photo_state ADD COLUMN locked_at timestamptz NULL',
    'ALTER TABLE photo_state ADD CONSTRAINT ck_photo_state_locked_hidden CHECK (NOT locked OR hidden)',
    # A13: the locked list of a library, on the timeline order (the columns of ix_photo_state_taken)
    (
        'CREATE INDEX ix_photo_state_locked ON photo_state '
        '(project_id, taken_local DESC NULLS LAST, photo_key DESC) WHERE locked'
    ),
)
DOWN_PHOTO_STATE_STATEMENTS: Final[tuple[str, ...]] = (
    'DROP INDEX ix_photo_state_locked',
    'ALTER TABLE photo_state DROP COLUMN locked_at',
    'ALTER TABLE photo_state DROP COLUMN locked',
)

REFUSE_WHILE_LOCKED: Final = """
DO $$
DECLARE
  n bigint;
BEGIN
  SELECT count(*) INTO n FROM claims WHERE kind = 'locked_set';
  IF n > 0 THEN
    RAISE EXCEPTION USING MESSAGE = 'downgrade refused: ' || n || ' locked_set claims exist. '
      'Claims are never deleted, so the lock cannot be removed: restore the backup taken before the upgrade instead',
      ERRCODE = 'feature_not_supported';
  END IF;
END $$
"""


def _quoted(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def claim_kind_statement() -> str:
    info = KINDS[ClaimKind.LOCKED_SET]
    return (
        'INSERT INTO claim_kinds (kind, subject_kind, layer, pins_geometry, asserts_object) VALUES '  # nosec B608  values of the closed domain catalogue, quoted by _quoted
        f'({_quoted(info.kind.value)}, {_quoted(info.subject_kind.value)}, {_quoted(info.layer.value)}, '
        f'{str(info.pins_geometry).lower()}, {str(info.asserts_object).lower()}) '
        'ON CONFLICT (kind) DO NOTHING'
    )


DOWN_CLAIM_KIND_STATEMENT: Final = (
    f'DELETE FROM claim_kinds WHERE kind = {_quoted(ClaimKind.LOCKED_SET.value)}'  # nosec B608  a constant of the closed domain catalogue
)

_FIRST_COUNT = (
    'INSERT INTO project_data_sizes (project_id, kind, slot, bytes, rows) '  # nosec B608  module constants of size_counters
    f"SELECT r.project_id, '{size_counters.UPLOADED_ORIGINALS}', 0, "
    f'sum({size_counters.UPLOADED_ROW_SIZE}), count(*) FROM {size_counters.UPLOADED_TABLE} r '
    f'WHERE {size_counters.ROW_KEEP_BY_CODE[size_counters.UPLOADED_ORIGINALS]} GROUP BY r.project_id'
)


def counter_statements() -> list[str]:
    """The kind-aware functions, the four triggers on ``photos`` and the first count."""
    return [
        *size_counters.FUNCTIONS,
        *size_counters.trigger_statements(
            size_counters.UPLOADED_TABLE, size_counters.UPLOADED_ORIGINALS
        ),
        _FIRST_COUNT,
    ]


def down_counter_statements() -> list[str]:
    """The triggers go and the kind's counter rows with them. The functions keep their kind-aware form,
    which counts the older kinds exactly as before."""
    return [
        *(
            f'DROP TRIGGER size_counter_{event} ON {size_counters.UPLOADED_TABLE}'
            for event in ('insert', 'update', 'delete', 'truncate')
        ),
        f"DELETE FROM project_data_sizes WHERE kind = '{size_counters.UPLOADED_ORIGINALS}'",  # nosec B608  a constant
    ]
