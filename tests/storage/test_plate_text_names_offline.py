"""Revision 0076_plate_text_names with no database: the frozen lists, the renames and the statements.

The expectations are written here from the plan (``docs/design/v080_rust/plate_names_rename_plan.md`` section 4.2),
never read from the revision. What needs a server (the rows moved, the policy table's row-level security as the
application role, the drift check, the downgrade) is ``tests/db/test_plate_text_names_migration.py``, pending the
wave.
"""

from __future__ import annotations

import re

from src.db.base import Base
from src.db.migrations.schema_0076 import apply, changes
from src.db.migrations.schema_0082 import privacy
from src.db.models.analysis import ANALYSER_KINDS
from src.db.models.claims import ERASURE_SUBJECT_KINDS
from src.db.models.ops import PURGE_KINDS


def _statements() -> tuple[str, ...]:
    lists = tuple(
        s
        for t, n, c, _, new, _r in changes.CLOSED_LISTS
        for s in changes.closed_list_statements(t, n, c, new)
    )
    return (
        changes.rename_table_block(up=True),
        changes.rename_table_block(up=False),
        *lists,
        changes.ANALYSER_NAME,
        changes.LEDGER_BOUNDS,
        changes.LEDGER_MOVE,
        changes.JOB_KIND,
        changes.JOB_PARAMS,
        changes.PROFILE_SELECT,
        changes.PROFILE_UPDATE,
    )


TABLES = {
    'plate_text_policies',
    'identity_text_policies',
    'analysers',
    'privacy_purges',
    'erasure_jobs',
    'analysis_ledger',
    'jobs',
    'config_revisions',
    'config_documents',
}


def test_the_new_side_of_each_list_is_the_live_list() -> None:
    # revision 0082 appended the two kinds of the video follow-up passes and 0085 the two of the culling stages;
    # nothing else moved
    assert (
        *changes.ANALYSER_KINDS_NEW,
        'video_track_places',
        'video_object_reads',
        'face_expressions',
        'focus_grid',
    ) == ANALYSER_KINDS
    assert changes.PURGE_KINDS_NEW == PURGE_KINDS
    assert changes.ERASURE_SUBJECT_KINDS_NEW == ERASURE_SUBJECT_KINDS


def test_the_old_side_differs_from_the_new_only_in_the_renamed_values() -> None:
    old_only = set(changes.ANALYSER_KINDS_OLD) - set(changes.ANALYSER_KINDS_NEW)
    assert old_only == {'identity_text_boxes', 'identity_text_read'}
    assert set(changes.ANALYSER_KINDS_NEW) - set(changes.ANALYSER_KINDS_OLD) == {
        'plate_boxes',
        'plate_read',
    }
    assert set(changes.PURGE_KINDS_OLD) ^ set(changes.PURGE_KINDS_NEW) == {
        'identity_text',
        'plate_text',
    }
    assert set(changes.ERASURE_SUBJECT_KINDS_OLD) ^ set(changes.ERASURE_SUBJECT_KINDS_NEW) == {
        'identity_text',
        'plate_text',
    }
    for old, new in zip(changes.ANALYSER_KINDS_OLD, changes.ANALYSER_KINDS_NEW, strict=True):
        assert (old == new) or (old, new) in changes.KIND_RENAMES


def test_the_table_this_revision_made_is_the_one_0082_renames_to_the_names_of_the_model() -> None:
    assert changes.TABLE == ('identity_text_policies', 'plate_text_policies')
    assert (changes.TABLE[1], 'privacy_policies') == privacy.TABLE
    assert {new for _, new in changes.CONSTRAINTS} == {old for old, _ in privacy.CONSTRAINTS}
    live = {c.name for c in Base.metadata.tables['privacy_policies'].constraints}
    assert {new for _, new in privacy.CONSTRAINTS} <= live


def test_the_rename_block_is_guarded_and_the_downgrade_block_is_its_mirror() -> None:
    up = changes.rename_table_block(up=True)
    down = changes.rename_table_block(up=False)
    assert "IF to_regclass('identity_text_policies') IS NOT NULL" in up
    assert 'ALTER TABLE identity_text_policies RENAME TO plate_text_policies;' in up
    assert (
        'ALTER TABLE plate_text_policies RENAME CONSTRAINT pk_identity_text_policies '
        'TO pk_plate_text_policies;'
    ) in up
    assert (
        'ALTER TRIGGER identity_text_policies_updated_by ON plate_text_policies '
        'RENAME TO plate_text_policies_updated_by;'
    ) in up
    assert (
        'ALTER POLICY p_identity_text_policies_project ON plate_text_policies '
        'RENAME TO p_plate_text_policies_project;'
    ) in up
    assert "IF to_regclass('plate_text_policies') IS NOT NULL" in down
    assert 'ALTER TABLE plate_text_policies RENAME TO identity_text_policies;' in down
    assert (
        'ALTER TABLE identity_text_policies RENAME CONSTRAINT pk_plate_text_policies '
        'TO pk_identity_text_policies;'
    ) in down


def test_a_closed_list_is_dropped_then_moved_then_added_not_valid_then_validated() -> None:
    drop, update, add, validate = changes.closed_list_statements(
        'privacy_purges', 'kind', 'kind', changes.PURGE_KINDS_NEW
    )
    assert drop == 'ALTER TABLE privacy_purges DROP CONSTRAINT ck_privacy_purges_kind'
    assert update == 'UPDATE privacy_purges SET kind = :new WHERE kind = :old'
    assert 'NOT VALID' in add
    assert "'plate_text'" in add
    assert 'identity_text' not in add
    assert validate == 'ALTER TABLE privacy_purges VALIDATE CONSTRAINT ck_privacy_purges_kind'


def test_every_statement_touches_only_a_known_table() -> None:
    for sql in _statements():
        found = set(
            re.findall(
                r'\b(?:UPDATE|FROM|INTO|TABLE|JOIN|ONLY)\s+([a-z_]+)', sql.replace('RENAME TO', '')
            )
        )
        found -= {'to_regclass'}
        assert found <= TABLES, (sql, found - TABLES)


def test_the_renamed_pairs_are_the_ones_of_the_plan() -> None:
    assert changes.JOB_KIND_RENAMES == (
        ('library_identity_text', 'library_plates'),
        ('identity_text_purge', 'plate_text_purge'),
    )
    assert changes.PARAMS_KEY == ('include_identity_text', 'include_plate_text')
    assert changes.READ_ANALYSER_NAME == ('identity_text_read', 'plate_read')
    assert apply._flip(changes.KIND_RENAMES, 'down') == (
        ('plate_boxes', 'identity_text_boxes'),
        ('plate_read', 'identity_text_read'),
    )


def test_a_profile_body_has_its_keys_renamed_in_place_and_a_rerun_changes_nothing() -> None:
    body = {'name': 'p', '_identity_text_comment': 'c', 'identity_text': True, 'x': 1}
    moved = changes.rename_keys(body, changes.PROFILE_KEYS)
    assert moved == {'name': 'p', '_plate_text_comment': 'c', 'plate_text': True, 'x': 1}
    assert changes.rename_keys(moved, changes.PROFILE_KEYS) is None
    assert changes.rename_keys({'a': 1}, changes.PROFILE_KEYS) is None
    back = changes.rename_keys(moved, apply._flip(changes.PROFILE_KEYS, 'down'))
    assert back == body
