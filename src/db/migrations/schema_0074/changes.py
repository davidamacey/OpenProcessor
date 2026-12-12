"""The frozen literals and statements of revision 0074 (the revision file only calls :mod:`apply`).

The names and the three closed lists are written out here and never imported from the live code, whose values
may change again: a released revision must keep doing what it did. A statement that names an object binds or
spells the old and the new side once, so one function serves the upgrade and, with the pairs reversed, the
downgrade.

What moves (the plan is ``docs/design/v080_rust/plate_names_rename_plan.md`` section 4.2):

* the table ``identity_text_policies`` with its constraints, trigger and row-level-security policy (the primary-key
  index follows its constraint; the grants and ``FORCE ROW LEVEL SECURITY`` follow the table);
* three closed lists with their rows: ``analysers.kind``, ``privacy_purges.kind``, ``erasure_jobs.subject_kind``;
  the name of the reading analyser; the ledger rows of the two analyser kinds;
* ``jobs.kind`` of the two job kinds and the ``include_identity_text`` key of the export jobs' parameters;
* the keys of the stored region profiles.

Stored text that quotes a name in a finished record (``privacy_purges.counts``, ``jobs.result``,
``region_text_runs.params``, the ``idempotency_key`` of a finished job) is left as written.
"""

from __future__ import annotations

from typing import Any, Final

from src.db.migrations.schema_0051.changes import swap_check


TABLE: Final = ('identity_text_policies', 'plate_text_policies')
CONSTRAINTS: Final = (
    ('pk_identity_text_policies', 'pk_plate_text_policies'),
    (
        'fk_identity_text_policies_project_id_projects',
        'fk_plate_text_policies_project_id_projects',
    ),
    (
        'fk_identity_text_policies_updated_by_user_key_users',
        'fk_plate_text_policies_updated_by_user_key_users',
    ),
    ('ck_identity_text_policies_mode', 'ck_plate_text_policies_mode'),
    (
        'ck_identity_text_policies_raw_retention_days',
        'ck_plate_text_policies_raw_retention_days',
    ),
)
TRIGGER: Final = ('identity_text_policies_updated_by', 'plate_text_policies_updated_by')
POLICY: Final = ('p_identity_text_policies_project', 'p_plate_text_policies_project')

ANALYSER_KINDS_OLD: Final = (
    'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
    'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
    'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder',
    'events', 'memories', 'exclusion_sweep', 'text_vote', 'meanings', 'signals',
    'face_drawn', 'face_region_import', 'video_analysis', 'video_tracks', 'video_captions',
    'video_highlight', 'video_objects', 'video_transcript', 'graph', 'identity_text_boxes',
    'identity_text_read',
)  # fmt: skip
PURGE_KINDS_OLD: Final = ('faces', 'ocr', 'photos', 'person', 'project', 'identity_text')
ERASURE_SUBJECT_KINDS_OLD: Final = (
    'photo', 'person', 'project', 'identity_text', 'faces_all', 'text_all',
)  # fmt: skip

KIND_RENAMES: Final = (
    ('identity_text_boxes', 'plate_boxes'),
    ('identity_text_read', 'plate_read'),
)
SUBJECT_RENAMES: Final = (('identity_text', 'plate_text'),)
JOB_KIND_RENAMES: Final = (
    ('library_identity_text', 'library_plates'),
    ('identity_text_purge', 'plate_text_purge'),
)
READ_ANALYSER_NAME: Final = ('identity_text_read', 'plate_read')
PARAMS_KEY: Final = ('include_identity_text', 'include_plate_text')
PROFILE_KEYS: Final = (
    ('identity_text', 'plate_text'),
    ('_identity_text_comment', '_plate_text_comment'),
)


def renamed(values: tuple[str, ...], pairs: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """``values`` with each name of ``pairs`` replaced by its partner, in place."""
    mapping = dict(pairs)
    return tuple(mapping.get(v, v) for v in values)


ANALYSER_KINDS_NEW: Final = renamed(ANALYSER_KINDS_OLD, KIND_RENAMES)
PURGE_KINDS_NEW: Final = renamed(PURGE_KINDS_OLD, SUBJECT_RENAMES)
ERASURE_SUBJECT_KINDS_NEW: Final = renamed(ERASURE_SUBJECT_KINDS_OLD, SUBJECT_RENAMES)

# (table, check name, column, old list, new list, the row renames of that column)
CLOSED_LISTS: Final[
    tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...], tuple[tuple[str, str], ...]], ...]
] = (
    ('analysers', 'kind', 'kind', ANALYSER_KINDS_OLD, ANALYSER_KINDS_NEW, KIND_RENAMES),
    ('privacy_purges', 'kind', 'kind', PURGE_KINDS_OLD, PURGE_KINDS_NEW, SUBJECT_RENAMES),
    (
        'erasure_jobs',
        'subject_kind',
        'subject_kind',
        ERASURE_SUBJECT_KINDS_OLD,
        ERASURE_SUBJECT_KINDS_NEW,
        SUBJECT_RENAMES,
    ),
)


def _flip(pair: tuple[str, str], up: bool) -> tuple[str, str]:
    return pair if up else (pair[1], pair[0])


def rename_table_block(*, up: bool) -> str:
    """One guarded block (a rerun finds the old table gone and does nothing): the table, its constraints, its
    trigger and its policy move to their new names, or back with ``up=False``."""
    old, new = _flip(TABLE, up)
    lines = [f'ALTER TABLE {old} RENAME TO {new};']
    for pair in CONSTRAINTS:
        a, b = _flip(pair, up)
        lines.append(f'ALTER TABLE {new} RENAME CONSTRAINT {a} TO {b};')
    a, b = _flip(TRIGGER, up)
    lines.append(f'ALTER TRIGGER {a} ON {new} RENAME TO {b};')
    a, b = _flip(POLICY, up)
    lines.append(f'ALTER POLICY {a} ON {new} RENAME TO {b};')
    body = '\n    '.join(lines)
    return (
        f"DO $$\nBEGIN\n  IF to_regclass('{old}') IS NOT NULL THEN\n    {body}\n  END IF;\nEND $$"
    )


def closed_list_statements(
    table: str,
    name: str,
    column: str,
    new_list: tuple[str, ...],
) -> tuple[str, ...]:
    """Drop the check, move the rows, add the new check ``NOT VALID``, validate it (PostgreSQL 18 ALTER TABLE:
    https://www.postgresql.org/docs/18/sql-altertable.html). The row update binds ``:old`` and ``:new`` per pair."""
    drop, add, validate = swap_check(table, name, column, new_list)
    update = f'UPDATE {table} SET {column} = :new WHERE {column} = :old'  # nosec B608  fixed names
    return (drop, update, add, validate)


ANALYSER_NAME = 'UPDATE analysers SET name = :new WHERE name = :old'
LEDGER_BOUNDS = 'SELECT min(photo_key), max(photo_key) FROM analysis_ledger WHERE kind = :old'
LEDGER_MOVE = (
    'UPDATE analysis_ledger SET kind = :new WHERE kind = :old AND photo_key BETWEEN :lo AND :hi'
)
JOB_KIND = 'UPDATE jobs SET kind = :new WHERE kind = :old'
JOB_PARAMS = (
    'UPDATE jobs SET params = (params - CAST(:old AS text)) || jsonb_build_object(CAST(:new AS text), '
    'params -> CAST(:old AS text)) WHERE params ? CAST(:old AS text)'
)
PROFILE_SELECT = (
    'SELECT r.config_id, r.revision, r.body FROM config_revisions r '
    "JOIN config_documents d ON d.id = r.config_id WHERE d.kind = 'region_profile'"
)
PROFILE_UPDATE = (
    'UPDATE config_revisions SET body = CAST(:body AS jsonb), body_sha256 = :sha '
    'WHERE config_id = :config_id AND revision = :revision'
)


def rename_keys(body: Any, pairs: tuple[tuple[str, str], ...]) -> dict[str, Any] | None:
    """``body`` with each top-level key of ``pairs`` replaced by its partner; ``None`` when nothing moved.

    A body that already holds the new key keeps its value (the old key is dropped), so a rerun changes nothing."""
    if not isinstance(body, dict):
        return None
    mapping: dict[str, str] = dict(pairs)
    if not any(key in mapping for key in body):
        return None
    out: dict[str, Any] = {}
    for key, value in body.items():
        new = mapping.get(str(key), str(key))
        if new in out or (new != key and new in body):
            continue
        out[new] = value
    return out
