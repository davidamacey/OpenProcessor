"""``plate_text_policies`` becomes ``privacy_policies`` and gains the six display actions (plan 15 section 4.2).

The table, its constraints, trigger and row-level-security policy are renamed the way revision 0074 renamed them; the
column ``mode`` becomes ``plate_mode`` (its values ``off`` and ``raw`` and its check are unchanged); six columns
``<subject>_<surface>`` hold ``show``, ``blur`` or ``hide``, every one defaulting to ``show``, which is what a
project with no row reads. A constant default is a catalog-only change in PostgreSQL 18
(https://www.postgresql.org/docs/18/sql-altertable.html, "Notes"). Names are written out here, never imported from the
live code.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import closed_set


TABLE: Final = ('plate_text_policies', 'privacy_policies')
CONSTRAINTS: Final = (
    ('pk_plate_text_policies', 'pk_privacy_policies'),
    ('fk_plate_text_policies_project_id_projects', 'fk_privacy_policies_project_id_projects'),
    (
        'fk_plate_text_policies_updated_by_user_key_users',
        'fk_privacy_policies_updated_by_user_key_users',
    ),
    ('ck_plate_text_policies_mode', 'ck_privacy_policies_plate_mode'),
    (
        'ck_plate_text_policies_raw_retention_days',
        'ck_privacy_policies_raw_retention_days',
    ),
)
TRIGGER: Final = ('plate_text_policies_updated_by', 'privacy_policies_updated_by')
POLICY: Final = ('p_plate_text_policies_project', 'p_privacy_policies_project')
COLUMN: Final = ('mode', 'plate_mode')

ACTIONS: Final = ('show', 'blur', 'hide')
ACTION_COLUMNS: Final = (
    'face_in_app',
    'face_shares',
    'face_exports',
    'plate_in_app',
    'plate_shares',
    'plate_exports',
)


def _flip(pair: tuple[str, str], *, up: bool) -> tuple[str, str]:
    return pair if up else (pair[1], pair[0])


def rename_table_block(*, up: bool) -> str:
    """One guarded block (a rerun finds the old table gone and does nothing): the table, its constraints, its trigger
    and its policy move to their new names, or back with ``up=False``."""
    old, new = _flip(TABLE, up=up)
    lines = [f'ALTER TABLE {old} RENAME TO {new};']
    for pair in CONSTRAINTS:
        a, b = _flip(pair, up=up)
        lines.append(f'ALTER TABLE {new} RENAME CONSTRAINT {a} TO {b};')
    a, b = _flip(TRIGGER, up=up)
    lines.append(f'ALTER TRIGGER {a} ON {new} RENAME TO {b};')
    a, b = _flip(POLICY, up=up)
    lines.append(f'ALTER POLICY {a} ON {new} RENAME TO {b};')
    body = '\n    '.join(lines)
    return (
        f"DO $$\nBEGIN\n  IF to_regclass('{old}') IS NOT NULL THEN\n    {body}\n  END IF;\nEND $$"
    )


def rename_column_block(*, up: bool) -> str:
    """The column ``mode`` to ``plate_mode`` (or back), only when the table still has the other name."""
    old, new = _flip(COLUMN, up=up)
    table = TABLE[1]
    return (
        'DO $$\nBEGIN\n'  # nosec B608  module constants, no input
        f'  IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() '
        f"AND table_name = '{table}' AND column_name = '{old}') THEN\n"
        f'    ALTER TABLE {table} RENAME COLUMN {old} TO {new};\n'
        '  END IF;\nEND $$'
    )


def _check(column: str) -> str:
    return f'ck_privacy_policies_{column}'


ADD_ACTION_COLUMNS: Final = 'ALTER TABLE privacy_policies ' + ', '.join(
    f"ADD COLUMN IF NOT EXISTS {c} text NOT NULL DEFAULT 'show'" for c in ACTION_COLUMNS
)
ADD_ACTION_CHECKS: Final = tuple(
    f'ALTER TABLE privacy_policies DROP CONSTRAINT IF EXISTS {_check(c)}, '
    f'ADD CONSTRAINT {_check(c)} CHECK ({closed_set(c, ACTIONS)})'
    for c in ACTION_COLUMNS
)
DROP_ACTION_COLUMNS: Final = 'ALTER TABLE privacy_policies ' + ', '.join(
    f'DROP COLUMN IF EXISTS {c}' for c in ACTION_COLUMNS
)
