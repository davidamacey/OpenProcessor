"""No unused schema: every table and column of the models is named by code outside its own declarations.

The rule (plan 24, card Q6): a table or column is used when its name (or, for a table, the name of its model) appears
in a tracked file of the code roots other than the files that only declare it: the models, the migrations, the
schema dump, :mod:`src.db.table_use`, and the erasure and refresh registries, which only delete a subject's rows. A
table or column named nowhere else has no reader and no writer, so it is dropped in a revision, not kept "for later".

``PENDING_FEATURE`` is the whole exception list: each entry names the planned feature that reads it. An entry that
code has started to use is refused too, so the list only shrinks. The check is by word, so a column whose name another
table's column also uses passes on that name; the table check and ``TABLE_USE`` cover the rest.

Offline: reads the tracked files and the model metadata; no database.
"""

from __future__ import annotations

import re
import subprocess
from functools import cache
from pathlib import Path

from sqlalchemy import Table

from src.db import models
from src.db.table_use import TABLE_USE


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOTS = ('src', 'engine', 'scripts', 'frontend', 'phone')
DECLARATIONS = (
    'src/db/models/',
    'src/db/migrations/',
    'src/db/table_use.py',
    'engine/crates/op_db/schema/head.sql',
    # delete-only registries: an erasure or a refresh removes rows here, which reads nothing
    'src/db/repos/erasure.py',
    'src/services/erasure/catalogue.py',
    'src/domain/photo_refresh.py',
)
TEXT_SUFFIXES = frozenset(
    {
        '.py',
        '.rs',
        '.sql',
        '.ts',
        '.svelte',
        '.js',
        '.mjs',
        '.sh',
        '.swift',
        '.kt',
        '.toml',
        '.json',
    }
)
_WORD = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')

# Each entry is on the drop list of plan 24 card Q6 that the coordinator confirms: kept until then, for the feature
# named.
_FOLLOWING = 'vehicle following (plan 15 section 4.8, card F10, on hold): the sweep and the routes'
_ASSIST_REVIEWS = 'assist-loop review queue and metrics (issue #512): the review routes'
_ASSIST_PRESETS = 'assist-loop presets (plan 09e): a run started from a stored preset'
_GPU_GATE = 'agreement-gated GPU clustering (owner decision, 0.6.0): the gpu cluster_run start'
_CLUSTER_NAMES = 'cluster naming and promotion to a class (plan 09b, 4F): the cluster routes'
_CALIBRATED_BANDS = 'calibrated assignment bands (plan 09b, 4F-5): cluster_run assign'
_WHO = 'the person who activated a config (revision 0066): no reader yet'
_WHEN = 'the time the row was written (a server default): no reader yet'
_PLATE_KEYS = 'look-alike plate search on video stills (plan 15 section 4.6, card PV5)'

PENDING_FEATURE: dict[str, str] = {
    'assist_loop_reviews': _ASSIST_REVIEWS,
    'assist_loop_runs.preset_config_id': _ASSIST_PRESETS,
    'assist_loop_runs.preset_revision': _ASSIST_PRESETS,
    'assist_loop_selections.selected_at': _WHEN,
    'cluster_backend_validations': _GPU_GATE,
    'cluster_calibrations.dev_metrics': _CALIBRATED_BANDS,
    'cluster_calibrations.fitted_on': _CALIBRATED_BANDS,
    'cluster_identities.anchored_by': _CLUSTER_NAMES,
    'cluster_identities.name_source': _CLUSTER_NAMES,
    'cluster_identities.promoted_class_id': _CLUSTER_NAMES,
    'config_activation_events.by_user_key': _WHO,
    'following_alerts.alert_id': _FOLLOWING,
    'following_alerts.cover_still_box_key': _FOLLOWING,
    'following_alerts.first_utc': _FOLLOWING,
    'following_alerts.last_utc': _FOLLOWING,
    'following_alerts.n_episodes': _FOLLOWING,
    'following_alerts.n_places': _FOLLOWING,
    'following_alerts.n_sightings': _FOLLOWING,
    'following_alerts.n_turns': _FOLLOWING,
    'following_alerts.reviewed_at': _FOLLOWING,
    'following_alerts.reviewed_by_user_key': _FOLLOWING,
    'following_alerts.rule_digest': _FOLLOWING,
    'following_known.added_by_user_key': _FOLLOWING,
    'gpu_reservations.reserved_at': _WHEN,
    'holdout_near_dup_moves.moved_at': _WHEN,
    'video_still_boxes.text_del_keys': _PLATE_KEYS,
}


def _declared(path: str) -> bool:
    return any(path == d or path.startswith(d) for d in DECLARATIONS)


@cache
def code_words() -> frozenset[str]:
    listed = subprocess.run(  # nosec B603 B607 - fixed argv, no shell
        ['git', 'ls-files', '-z', '--', *CODE_ROOTS],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    words: set[str] = set()
    for path in filter(None, listed.split('\0')):
        if _declared(path) or Path(path).suffix not in TEXT_SUFFIXES:
            continue
        file = REPO_ROOT / path
        if file.is_file():
            words.update(_WORD.findall(file.read_text(encoding='utf-8', errors='replace')))
    return frozenset(words)


def _model_names() -> dict[str, set[str]]:
    names: dict[str, set[str]] = {}
    for mapper in models.ClaimKindRow.registry.mappers:
        table = mapper.persist_selectable
        assert isinstance(table, Table)
        names.setdefault(table.name, set()).add(mapper.class_.__name__)
    return names


def unnamed_tables(words: frozenset[str]) -> set[str]:
    return {
        table
        for table, models in _model_names().items()
        if table not in words and not models & words
    }


def unnamed_columns(words: frozenset[str]) -> set[str]:
    return {
        f'{table.name}.{column.name}'
        for table in models.ClaimKindRow.metadata.sorted_tables
        for column in table.columns
        if column.name not in words
    }


def _unexplained(found: set[str]) -> set[str]:
    tables = {entry for entry in PENDING_FEATURE if '.' not in entry}
    return {f for f in found if f not in PENDING_FEATURE and f.split('.')[0] not in tables}


def test_every_table_is_named_by_code_outside_its_declarations() -> None:
    assert _unexplained(unnamed_tables(code_words())) == set()


def test_every_column_is_named_by_code_outside_its_declarations() -> None:
    assert _unexplained(unnamed_columns(code_words())) == set()


def test_a_pending_entry_that_code_now_names_leaves_the_list() -> None:
    words = code_words()
    unnamed = unnamed_tables(words) | unnamed_columns(words)
    assert set(PENDING_FEATURE) - unnamed == set()


def test_a_table_is_named_by_its_name_or_its_model() -> None:
    assert unnamed_tables(frozenset()) == set(_model_names())
    assert 'claims' not in unnamed_tables(frozenset({'claims'}))
    assert 'claims' not in unnamed_tables(frozenset({'Claim'}))
    assert 'claims.subject_kind' in unnamed_columns(frozenset())


AWAITING_DECISION: dict[str, str] = {
    'cluster_activation_events': 'written by every cluster activation; nothing reads it',
    'cluster_calibrations': 'read by the prototypes of a partition; nothing writes it',
    'embedding_evaluation_runs': 'read by the promote gate and the evaluations route; nothing writes it',
}
"""Tables code names but whose ``TABLE_USE`` entry has no writer or no reader: on the Q6 drop list as well."""


def _no_writer_or_reader(use: tuple[str, str, str]) -> bool:
    writer, reader, _ = use
    return writer.startswith('none') or reader.startswith('none') or 'schema-test' in reader


def test_a_table_use_entry_with_no_writer_or_reader_is_on_the_drop_list() -> None:
    missing = {table for table, use in TABLE_USE.items() if _no_writer_or_reader(use)}
    listed = {t for t in PENDING_FEATURE if '.' not in t and t in TABLE_USE} | set(
        AWAITING_DECISION
    )
    assert missing == listed


def test_every_table_use_entry_is_a_table_of_the_models() -> None:
    assert set(TABLE_USE) - set(_model_names()) == set()
