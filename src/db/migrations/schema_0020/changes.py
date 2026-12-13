"""What revision 0020 changes in tables that exist: columns, closed lists, the vote rename.

The project state keys and the analyser and config kinds are the lists v0.7.0 shipped, frozen here (a released
revision never reads a list later code widens; later revisions widen them); the other closed lists are still read
from the model constants. The ``PREVIOUS_*`` lists are what the revision before it left (``analysers.kind`` as 0019 set it, the
entity kinds of 0010, the vote trigger of 0007), for the downgrade.
"""

from __future__ import annotations

import importlib

from alembic import op

from src.db.migrations.schema_0010.ddl import closed_set
from src.db.migrations.schema_0010.record import ENTITY_KINDS as ENTITY_KINDS_0010
from src.db.migrations.schema_0010.security import PROJECT_EXPRESSION
from src.db.migrations.schema_0019.changes import ANALYSER_KINDS_0019
from src.db.models.boxes import READERS, TEXT_TIERS
from src.db.models.gallery import ENTITY_KINDS
from src.db.models.region_text import RUN_TRIGGERS


_REGION_TEXT_0007 = importlib.import_module('src.db.migrations.versions.0007_region_text')

PREVIOUS_CONFIG_KINDS = (
    'prompt_pack', 'region_profile', 'open_vocab_set', 'ingest_profile', 'vlm_endpoint',
    'serving_profile', 'cluster_profile', 'assist_loop_preset', 'near_dup_profile',
)  # fmt: skip
PREVIOUS_READERS = ('ocr', 'vlm')
# the closed list as 0020 made it; ``0026`` widens it (the model's list grows with the chapters)
CONFIG_KINDS_0020 = (*PREVIOUS_CONFIG_KINDS, 'culling_profile', 'memories_profile', 'meaning_set')
# the list v0.7.0 shipped, frozen here: a released revision never reads a list later code widens
PROJECT_STATE_KEYS_0020 = (
    'cluster_refresh', 'region_drain', 'region_dependency_health', 'vlm_external_ack',
    'open_vocab_gate', 'region_text_vote_marker',
)  # fmt: skip
OLD_MARKER = 'region_text_consensus_marker'
NEW_MARKER = 'region_text_vote_marker'
PREVIOUS_STATE_KEYS = tuple(OLD_MARKER if k == NEW_MARKER else k for k in PROJECT_STATE_KEYS_0020)
OLD_TRIGGER = 'consensus'
NEW_TRIGGER = 'vote'
# the closed list of ``analysers.kind`` as 0020 made it; ``0031`` widens it (the model's list grows)
ANALYSER_KINDS_0020 = (
    'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
    'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
    'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder',
    'events', 'memories', 'exclusion_sweep', 'text_vote', 'meanings', 'signals',
)  # fmt: skip
# the claim kinds 0020 adds; the downgrade removes their catalogue rows
NEW_CLAIM_KINDS = (
    'exclusion_forced',
    'exclusion_released',
    'stack_pick_set',
    'memory_state_set',
    'memory_timeline_set',
)

COLUMN_STATEMENTS: tuple[str, ...] = (
    (
        'ALTER TABLE box_texts ADD COLUMN tier text NULL, ADD COLUMN run_id uuid NULL, '
        'ADD COLUMN vote_id uuid NULL, ADD COLUMN n_frames smallint NULL, '
        'ADD COLUMN n_agree smallint NULL'
    ),
    (
        'ALTER TABLE box_texts ADD CONSTRAINT ck_box_texts_tier '
        f'CHECK (tier IS NULL OR {closed_set("tier", TEXT_TIERS)})'
    ),
    (
        'ALTER TABLE box_state ADD COLUMN text_frame text NULL, ADD COLUMN text_tier text NULL, '
        'ADD COLUMN text_reader text NULL, ADD COLUMN text_reader_version text NULL, '
        'ADD COLUMN text_conf_char_min real NULL, ADD COLUMN text_frames smallint NULL, '
        'ADD COLUMN text_frames_agree smallint NULL, ADD COLUMN text_vote_id uuid NULL'
    ),
    (
        'ALTER TABLE box_state ADD CONSTRAINT ck_box_state_text_tier '
        f'CHECK (text_tier IS NULL OR {closed_set("text_tier", TEXT_TIERS)})'
    ),
    'ALTER TABLE faces ADD COLUMN sharpness real NULL',
    "ALTER TABLE project_settings ADD COLUMN library jsonb NOT NULL DEFAULT '{}'",
    (
        'ALTER TABLE near_dup_groups ADD COLUMN auto_top_key bigint NULL '
        'CONSTRAINT fk_near_dup_groups_auto_top_key_photos '
        'REFERENCES photos(photo_key) ON DELETE SET NULL'
    ),
    'ALTER TABLE photo_signals DROP COLUMN aesthetic, DROP COLUMN utility_class',
)
# the dropped columns come back empty: what they held is not kept
DOWN_COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE photo_signals ADD COLUMN aesthetic real NULL, ADD COLUMN utility_class text NULL',
    'ALTER TABLE near_dup_groups DROP COLUMN auto_top_key',
    'ALTER TABLE project_settings DROP COLUMN library',
    'ALTER TABLE faces DROP COLUMN sharpness',
    (
        'ALTER TABLE box_state DROP COLUMN text_frame, DROP COLUMN text_tier, '
        'DROP COLUMN text_reader, DROP COLUMN text_reader_version, DROP COLUMN text_conf_char_min, '
        'DROP COLUMN text_frames, DROP COLUMN text_frames_agree, DROP COLUMN text_vote_id'
    ),
    (
        'ALTER TABLE box_texts DROP COLUMN tier, DROP COLUMN run_id, DROP COLUMN vote_id, '
        'DROP COLUMN n_frames, DROP COLUMN n_agree'
    ),
)


def swap_check(
    table: str, name: str, column: str, values: tuple[str, ...], suffix: str = ''
) -> tuple[str, str]:
    """A closed list dropped and made again with ``values`` (``ck_<table>_<name>``)."""
    full = f'ck_{table}_{name}'
    return (
        f'ALTER TABLE {table} DROP CONSTRAINT {full}',
        f'ALTER TABLE {table} ADD CONSTRAINT {full} CHECK ({closed_set(column, values)}){suffix}',
    )


# (table, constraint name, column, the new list, the previous list)
CLOSED_LISTS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ('box_texts', 'reader', 'reader', READERS, PREVIOUS_READERS),
    ('config_documents', 'kind', 'kind', CONFIG_KINDS_0020, PREVIOUS_CONFIG_KINDS),
    ('analysers', 'kind', 'kind', ANALYSER_KINDS_0020, ANALYSER_KINDS_0019),
    ('entities', 'kind', 'kind', ENTITY_KINDS, ENTITY_KINDS_0010),
)


def widen_statements() -> tuple[str, ...]:
    return tuple(s for t, n, c, new, _ in CLOSED_LISTS for s in swap_check(t, n, c, new))


# rows that hold a value of the new list are removed first where nothing else depends on them;
# otherwise the old check returns NOT VALID, so rows written since stay (ALTER TABLE, NOT VALID)
_REMOVE_BEFORE_NARROWING: dict[str, str] = {
    'box_texts': "DELETE FROM box_texts WHERE reader = 'vote'",
    'config_documents': (
        'DELETE FROM config_documents WHERE kind IN '
        "('culling_profile', 'memories_profile', 'meaning_set')"
    ),
}


def narrow_statements() -> tuple[str, ...]:
    out: list[str] = []
    for table, name, column, _new, old in CLOSED_LISTS:
        removal = _REMOVE_BEFORE_NARROWING.get(table)
        suffix = '' if removal else ' NOT VALID'
        if removal:
            out.append(removal)
        out.extend(swap_check(table, name, column, old, suffix))
    return tuple(out)


def _swap_trigger(frm: str, to: str, values: tuple[str, ...]) -> tuple[str, ...]:
    drop, add = swap_check('region_text_runs', 'trigger', 'trigger', values)
    return (
        drop,
        f"UPDATE region_text_runs SET trigger = '{to}' WHERE trigger = '{frm}'",  # nosec B608  constants
        add,
    )


def _swap_marker(frm: str, to: str, values: tuple[str, ...]) -> tuple[str, ...]:
    drop, add = swap_check('project_state', 'key', 'key', values)
    update = f"UPDATE project_state SET key = '{to}' WHERE key = '{frm}'"  # nosec B608  constants
    return (drop, update, add)


def vote_rename_statements() -> tuple[str, ...]:
    """The trigger ``consensus`` becomes ``vote`` and the marker key follows, in the checks and in the
    stored rows: the check is dropped first, the rows renamed, the new check added."""
    return (
        *_swap_trigger(OLD_TRIGGER, NEW_TRIGGER, RUN_TRIGGERS),
        *_swap_marker(OLD_MARKER, NEW_MARKER, PROJECT_STATE_KEYS_0020),
    )


def vote_restore_statements() -> tuple[str, ...]:
    """The downgrade: the rows are renamed back before the old check returns."""
    return (
        *_swap_trigger(NEW_TRIGGER, OLD_TRIGGER, _REGION_TEXT_0007.RUN_TRIGGERS_0007),
        *_swap_marker(NEW_MARKER, OLD_MARKER, PREVIOUS_STATE_KEYS),
    )


VOTE_TABLES = ('region_text_consensus_members', 'region_text_consensus_groups')
DROP_VOTE_TABLES = tuple(f'DROP TABLE {t}' for t in VOTE_TABLES)


def restore_vote_tables() -> None:
    """Make the two tables of ``0007`` again, empty, with their policies (the votes they held are
    ``box_texts`` rows now and are not converted back). ``0007`` stays the one definition of them."""
    _REGION_TEXT_0007._create_groups()
    _REGION_TEXT_0007._create_members()
    for table in reversed(VOTE_TABLES):
        op.execute(f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY')
        op.execute(f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY')
        op.execute(
            f'CREATE POLICY p_{table}_project ON {table} FOR ALL '
            f'USING ({PROJECT_EXPRESSION}) WITH CHECK ({PROJECT_EXPRESSION})'
        )
