"""``0069_retire_detector_output`` removes ``"output": "fused"`` from a stored detector and leaves any other value
for the reader to refuse (offline: the body rewrite is a function)."""

from __future__ import annotations

import importlib


migration = importlib.import_module('src.db.migrations.versions.0069_retire_detector_output')


def test_a_fused_output_is_removed_and_nothing_else_changes() -> None:
    body = {
        'description': 'two',
        'detectors': [{'model': 'a', 'output': 'fused', 'input_size': 640}, {'model': 'b'}],
    }
    assert migration.without_fused_output(body) == {
        'description': 'two',
        'detectors': [{'model': 'a', 'input_size': 640}, {'model': 'b'}],
    }


def test_a_raw_output_is_kept_so_the_profile_is_refused_when_read() -> None:
    body = {'detectors': [{'model': 'a'}, {'model': 'b', 'output': 'raw'}]}
    assert migration.without_fused_output(body) is None
    mixed = {'detectors': [{'model': 'a', 'output': 'fused'}, {'model': 'b', 'output': 'raw'}]}
    assert migration.without_fused_output(mixed) == {
        'detectors': [{'model': 'a'}, {'model': 'b', 'output': 'raw'}]
    }


def test_a_body_with_nothing_to_remove_is_left_alone_so_a_rerun_changes_nothing() -> None:
    assert migration.without_fused_output({'detectors': [{'model': 'a'}]}) is None
    assert migration.without_fused_output({'primary': {'model': 'a'}}) is None
    assert migration.without_fused_output('not a body') is None
