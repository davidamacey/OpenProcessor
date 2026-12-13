"""``0094_raw_detector_output`` carries a 0.7.0 ingest profile whose detector said ``"output": "raw"`` over to 0.8.0
(offline: the body rewrite and the history note are functions; the database half is
``tests/db/test_raw_detector_output_migration.py``, pending the wave run)."""

from __future__ import annotations

import importlib

from src.db.repos.config_base import body_sha256
from src.schemas.curation.ingest_profile import IngestProfileBody


migration = importlib.import_module('src.db.migrations.versions.0094_raw_detector_output')


def test_a_raw_output_is_removed_and_the_profile_reads_again() -> None:
    body = {
        'detectors': [
            {'model': 'yolov11_small_trt_end2end'},
            {'model': 'second', 'output': 'raw', 'input_size': 640},
        ]
    }
    result = migration.without_raw_output(body)
    assert result is not None
    new, numbers = result
    assert new == {
        'detectors': [
            {'model': 'yolov11_small_trt_end2end'},
            {'model': 'second', 'input_size': 640},
        ]
    }
    assert numbers == [2]
    IngestProfileBody.model_validate(new)


def test_every_raw_detector_is_named_and_other_keys_are_kept() -> None:
    body = {
        'note': 'kept',
        'detectors': [
            {'model': 'a'},
            {'model': 'b', 'output': 'raw'},
            {'model': 'c', 'output': 'raw'},
        ],
    }
    result = migration.without_raw_output(body)
    assert result is not None
    new, numbers = result
    assert new['note'] == 'kept'
    assert numbers == [2, 3]
    assert all('output' not in d for d in new['detectors'])


def test_a_body_with_no_raw_output_is_left_alone_so_a_rerun_changes_nothing() -> None:
    assert migration.without_raw_output({'detectors': [{'model': 'a'}]}) is None
    assert migration.without_raw_output({'detectors': [{'model': 'a', 'output': 'other'}]}) is None
    assert migration.without_raw_output({'primary': {'model': 'a'}}) is None
    assert migration.without_raw_output('not a body') is None


def test_the_revision_history_says_what_the_upgrade_did() -> None:
    one = migration.noted('', [2])
    assert one.startswith('0.8.0 upgrade: "output": "raw" removed from detector 2;')
    assert migration.noted('my profile', [2, 3]).startswith(
        'my profile 0.8.0 upgrade: "output": "raw" removed from detectors 2 and 3;'
    )
    assert 'detectors 2, 3 and 4;' in migration.noted(None, [2, 3, 4])


def test_a_rewrite_binds_the_new_body_its_digest_and_the_noted_description() -> None:
    body = {'detectors': [{'model': 'a'}, {'model': 'b', 'output': 'raw'}]}
    row = migration.rewritten('id', 3, body, 'kept')
    assert row is not None
    assert row['revision'] == 3
    assert row['sha'] == body_sha256({'detectors': [{'model': 'a'}, {'model': 'b'}]})
    assert row['description'].startswith('kept 0.8.0 upgrade:')
    assert migration.rewritten('id', 1, {'detectors': [{'model': 'a'}]}, '') is None


def test_the_revision_is_forward_only_and_chains_on_the_base_head() -> None:
    assert migration.revision == '0094_raw_detector_output'
    assert len(migration.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert migration.down_revision == '0093_outbound_fallback_check'
    assert migration.downgrade() is None
