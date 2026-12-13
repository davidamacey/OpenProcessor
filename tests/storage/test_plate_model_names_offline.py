"""Revision 0075_plate_model_names with no database: the frozen literals, the hashes and the statements.

The expectations are written here from the plan (``docs/design/v080_rust/plate_names_rename_plan.md`` section 4.1),
never read from the revision. What needs a server (the rows moved, the analyser ids kept, the downgrade) is
``tests/db/test_plate_model_names_migration.py``, pending the wave.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

from src.db.migrations.schema_0075 import apply, changes


OLD_READ_SHA = '319a75911e2ca8c79a6ce8ad86430e90726c3c0435be07d50a6a40b9aa15639a'
NEW_READ_SHA = '2f4039fbfc1fa87beb6067f2a7cf2b58ee4ffccba9942441a0fe1e322bee81ef'
# What ``read_params(LIBRARY_PLATE_PROFILE, line_reader_installed=True)`` returned before the rename.
READ_PARAMS_OLD: dict[str, Any] = json.loads(
    '{"boxes_per_photo":16,"read_min_px":32,"readers":{"line":["identity_text_reader","1"],'
    '"ocr":["paddleocr_rec_trt_uint8","1"]},"rules":{"text_border_margin":0.08,"text_charset":"[A-Z0-9]",'
    '"text_confident_char_min":0.0,"text_confusables":{},"text_crop_margin":0.0,"text_crop_min_height":56,'
    '"text_format":"","text_hint_aspect_max":7.0,"text_hint_aspect_min":1.5,"text_hint_enabled":true,'
    '"text_hint_len_max":10,"text_hint_len_min":4,"text_hint_rec_floor":0.7,'
    '"text_hint_require_letters_and_digits":false,"text_join":"","text_len_max":10,"text_len_min":2,'
    '"text_min_confidence":0.6,"text_min_height_ratio":0.6,"text_pattern":"[A-Z0-9 -]{2,}",'
    '"text_placeholders":["NO PLATE","NOPLATE"],"text_reader":"ocr","text_recognizer":"pair",'
    '"text_reject_sequences":true,"text_stopwords":[],"text_uppercase":true,'
    '"text_vote_basis":"capture_window","text_vote_method":"off","text_vote_min_frames":2,'
    '"text_vote_window_s":5.0}}'
)

TABLES = {
    'analysers',
    'region_boxes',
    'box_state',
    'sum_box',
    'sum_deltas',
    'model_suppression_settings',
    'serving_reports',
    'config_revisions',
}


def _new_params() -> dict[str, Any]:
    new = copy.deepcopy(READ_PARAMS_OLD)
    new['readers']['line'][0] = 'plate_reader'
    return new


def _statements() -> tuple[str, ...]:
    return (
        changes.ANALYSER_NAMES,
        changes.ANALYSER_READ_HASH,
        changes.SETTINGS,
        changes.SERVING_UPDATE,
        changes.SERVING_DELETE,
        changes.SUM_BOX,
        changes.SUM_DELTAS,
        *(sql for _, sql in changes.RANGED),
        *(changes.RANGE_BOUNDS.format(table=table) for table, _ in changes.RANGED),
        changes.CONFIG_SELECT,
        changes.CONFIG_UPDATE,
    )


def _sha(params: object) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(canonical.encode('ascii')).hexdigest()


def test_the_pairs_are_the_two_plate_models() -> None:
    assert changes.RENAMED == (
        ('identity_text_detector', 'plate_detector'),
        ('identity_text_reader', 'plate_reader'),
    )


def test_the_frozen_read_parameters_hash_to_the_two_stored_values() -> None:
    assert _sha(READ_PARAMS_OLD) == OLD_READ_SHA
    assert _sha(_new_params()) == NEW_READ_SHA
    assert changes.OLD_READ_SHA == OLD_READ_SHA
    assert changes.NEW_READ_SHA == NEW_READ_SHA


def test_the_two_parameter_sets_differ_only_in_the_line_reader_name() -> None:
    old = READ_PARAMS_OLD
    new = _new_params()
    assert old['readers']['line'] == ['identity_text_reader', '1']
    assert new['readers']['line'] == ['plate_reader', '1']
    again = copy.deepcopy(new)
    again['readers']['line'][0] = 'identity_text_reader'
    assert again == old


def test_every_statement_touches_only_a_frozen_table() -> None:
    statements = _statements()
    assert statements
    for sql in statements:
        found = set(re.findall(r'\b(?:UPDATE|FROM|INTO|TABLE)\s+(?:ONLY\s+)?([a-z_]+)', sql))
        found -= set(re.findall(r'\bWITH\s+([a-z_]+)\s+AS', sql))
        assert found, sql
        assert found <= TABLES, (sql, found - TABLES)


def test_the_statements_bind_the_names_and_never_spell_them() -> None:
    for sql in _statements():
        assert 'identity_text' not in sql
        assert 'plate_' not in sql
    assert ':old' in ''.join(_statements())


def test_the_downgrade_is_the_mirror_of_the_upgrade() -> None:
    assert apply.pairs('up') == changes.RENAMED
    assert apply.pairs('down') == tuple((new, old) for old, new in changes.RENAMED)
    assert apply.hashes('up') == (OLD_READ_SHA, NEW_READ_SHA)
    assert apply.hashes('down') == (NEW_READ_SHA, OLD_READ_SHA)


def test_a_config_body_changes_string_values_only() -> None:
    body = {
        'detector_model': 'identity_text_detector',
        'identity_text_detector': 1,
        'nested': [{'m': 'identity_text_reader'}, 'x', 3, None],
        'other': 'my_identity_text_detector_copy',
    }
    renamed = changes.rename_values(body, changes.RENAMED)
    assert renamed == {
        'detector_model': 'plate_detector',
        'identity_text_detector': 1,
        'nested': [{'m': 'plate_reader'}, 'x', 3, None],
        'other': 'my_identity_text_detector_copy',
    }
    assert changes.rename_values({'a': 'x'}, changes.RENAMED) is None
