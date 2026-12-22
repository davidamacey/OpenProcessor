"""The old model server's name leaves the database: five columns, one settings key and the stored JSON keys.

Revision ID: 0110_served_names
Revises: 0109_music_analysis_attempted

Plan 32, section 7. A model's name as served is ``served_name``; the frame engine is the server.

* ``promotions.triton_model_name`` and ``.triton_version`` become ``served_name`` and ``served_version``,
  ``model_engines.triton_model_name`` becomes ``served_name``, and ``embedding_model_versions.triton_image_model``
  and ``.triton_text_model`` become ``image_model`` and ``text_model``. PostgreSQL keeps the indexes, unique
  constraints and check expressions of a renamed column.
* The ``deployment_settings`` key of the idle-unload markers becomes ``model_residency``: the closed list
  ``ck_deployment_settings_key`` is dropped, the row renamed, the new list added ``NOT VALID`` and validated.
* The stored JSON a job or a training run is read back from: the parameters and results of the ``model_export`` and
  ``promote`` jobs, the model list of a ``bakeoff`` job (its backend value ``triton`` is ``frame_engine``) and the
  ``promoted_to`` object of a training run's manifest. Result files of finished bake-offs are not rewritten.

The downgrade reverses every step. Every step finds the old name before it renames, so a revision that runs again over
what it made (the installed-database catch-up replays revisions) changes nothing.

Official documentation read: PostgreSQL 18 ALTER TABLE, ``RENAME COLUMN``, ``ADD CONSTRAINT
... NOT VALID`` and ``VALIDATE CONSTRAINT`` (https://www.postgresql.org/docs/18/sql-altertable.html); PostgreSQL 18
JSON operators ``-``, ``||``, ``?``, ``#>`` and ``jsonb_set``
(https://www.postgresql.org/docs/18/functions-json.html).
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op


revision = '0110_served_names'
down_revision = '0109_music_analysis_attempted'
branch_labels = None
depends_on = None

# Every list is written out, never imported from the live code: a released revision keeps doing what it did.

#: (table, old column, new column)
COLUMNS: Final = (
    ('promotions', 'triton_model_name', 'served_name'),
    ('promotions', 'triton_version', 'served_version'),
    ('model_engines', 'triton_model_name', 'served_name'),
    ('embedding_model_versions', 'triton_image_model', 'image_model'),
    ('embedding_model_versions', 'triton_text_model', 'text_model'),
)

OLD_SETTING: Final = 'triton_model_residency'
NEW_SETTING: Final = 'model_residency'
_KEPT_SETTINGS: Final = (
    'local_vlm_desired',
    'vlm_paused_for_training',
    'active_serving_profile',
    'upgrade_state',
    'opentranscribe_link',
    'server_settings',
)
_SETTINGS_CHECK: Final = 'ck_deployment_settings_key'

#: (table, column, job kind or None, path of the object that holds the key, old key, new key)
JSON_KEYS: Final = (
    ('jobs', 'params', 'model_export', (), 'triton_name', 'served_name'),
    ('jobs', 'result', 'model_export', (), 'triton_loaded', 'frame_engine_loaded'),
    ('jobs', 'params', 'promote', (), 'triton_name', 'served_name'),
    ('jobs', 'params', 'promote', ('request',), 'triton_name', 'served_name'),
    (
        'jobs',
        'params',
        'promote',
        ('job_status',),
        'suggested_triton_name',
        'suggested_served_name',
    ),
    ('jobs', 'result', 'promote', (), 'triton_name', 'served_name'),
    ('jobs', 'result', 'promote', (), 'triton_loaded', 'frame_engine_loaded'),
    ('training_runs', 'manifest', None, ('promoted_to',), 'triton_model_name', 'served_name'),
)

#: The model list of a bake-off job: the key of each entry, its backend value, and the two-stage backend's
#: stored option ``secondary_backend``.
_BAKEOFF_MODELS: Final = """
UPDATE jobs SET params = jsonb_set(params, '{models}', (
    SELECT coalesce(jsonb_agg(
        CASE WHEN backed.model #>> '{backend_options,secondary_backend}' = CAST(:old_backend AS text)
             THEN jsonb_set(backed.model, '{backend_options,secondary_backend}',
                            to_jsonb(CAST(:new_backend AS text)))
             ELSE backed.model END
        ORDER BY backed.position), '[]'::jsonb)
    FROM (
        SELECT renamed.position,
               CASE WHEN renamed.model ->> 'backend' = CAST(:old_backend AS text)
                    THEN jsonb_set(renamed.model, '{backend}', to_jsonb(CAST(:new_backend AS text)))
                    ELSE renamed.model END AS model
        FROM (
            SELECT position,
                   CASE WHEN entry ? CAST(:old AS text)
                        THEN (entry - CAST(:old AS text))
                             || jsonb_build_object(CAST(:new AS text), entry -> CAST(:old AS text))
                        ELSE entry END AS model
            FROM jsonb_array_elements(params -> 'models') WITH ORDINALITY AS listed (entry, position)
        ) AS renamed
    ) AS backed
))
WHERE kind = 'bakeoff' AND jsonb_typeof(params -> 'models') = 'array'
"""


def _rename_column(table: str, old: str, new: str) -> None:
    """``old`` becomes ``new``, only while the table still has ``old``."""
    op.execute(
        'DO $$\nBEGIN\n'  # nosec B608  this revision's own constants, no input
        '  IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() '
        f"AND table_name = '{table}' AND column_name = '{old}') THEN\n"
        f'    ALTER TABLE {table} RENAME COLUMN {old} TO {new};\n'
        '  END IF;\nEND $$'
    )


def _rename_json_key(
    table: str, column: str, kind: str | None, path: tuple[str, ...], old: str, new: str
) -> None:
    """``old`` becomes ``new`` in the object at ``path`` of every row's ``column`` that holds it."""
    holder = f'({column} #> CAST(:path AS text[]))' if path else column
    renamed = (
        f'(({holder}) - CAST(:old AS text)) '
        f'|| jsonb_build_object(CAST(:new AS text), ({holder}) -> CAST(:old AS text))'
    )
    value = f'jsonb_set({column}, CAST(:path AS text[]), {renamed})' if path else renamed
    where = f"jsonb_typeof({holder}) = 'object' AND ({holder}) ? CAST(:old AS text)"
    params: dict[str, object] = {'old': old, 'new': new}
    if path:
        params['path'] = list(path)
    if kind is not None:
        where += ' AND kind = CAST(:kind AS text)'
        params['kind'] = kind
    # The names are this revision's own constants; every value is bound.
    statement = f'UPDATE {table} SET {column} = {value} WHERE {where}'  # nosec B608
    op.get_bind().execute(sa.text(statement), params)


def _rename_setting(old: str, new: str) -> None:
    keys = ', '.join(f"'{key}'" for key in (*_KEPT_SETTINGS, new))
    op.drop_constraint(op.f(_SETTINGS_CHECK), 'deployment_settings', type_='check')
    op.get_bind().execute(
        sa.text('UPDATE deployment_settings SET key = :new WHERE key = :old'),
        {'old': old, 'new': new},
    )
    op.execute(
        f'ALTER TABLE deployment_settings ADD CONSTRAINT {_SETTINGS_CHECK} CHECK (key IN ({keys})) NOT VALID'
    )
    op.execute(f'ALTER TABLE deployment_settings VALIDATE CONSTRAINT {_SETTINGS_CHECK}')


def _rename_bakeoff_models(old: str, new: str, old_backend: str, new_backend: str) -> None:
    op.get_bind().execute(
        sa.text(_BAKEOFF_MODELS),
        {'old': old, 'new': new, 'old_backend': old_backend, 'new_backend': new_backend},
    )


def upgrade() -> None:
    for table, old, new in COLUMNS:
        _rename_column(table, old, new)
    _rename_setting(OLD_SETTING, NEW_SETTING)
    for table, column, kind, path, old, new in JSON_KEYS:
        _rename_json_key(table, column, kind, path, old, new)
    _rename_bakeoff_models('triton_model', 'served_model', 'triton', 'frame_engine')


def downgrade() -> None:
    for table, old, new in COLUMNS:
        _rename_column(table, new, old)
    _rename_setting(NEW_SETTING, OLD_SETTING)
    for table, column, kind, path, old, new in JSON_KEYS:
        _rename_json_key(table, column, kind, path, new, old)
    _rename_bakeoff_models('served_model', 'triton_model', 'frame_engine', 'triton')
