"""``--skip STAGE`` of the ingest clients: what they put in the request body of a run."""

from __future__ import annotations

import pytest

from scripts.curation import bulk_ingest, ingest_upload
from scripts.lib.skip_stages import skipped_stages


def test_a_bulk_run_sends_each_skipped_stage_as_false() -> None:
    args = bulk_ingest.build_parser().parse_args(
        ['--folder', '/data/a', '--skip', 'faces', '--skip', 'ocr']
    )
    assert bulk_ingest._start_body(args)['stages'] == {'faces': False, 'ocr': False}


def test_a_bulk_run_with_no_skip_leaves_the_field_out() -> None:
    args = bulk_ingest.build_parser().parse_args(['--folder', '/data/a'])
    assert 'stages' not in bulk_ingest._start_body(args)


def test_a_stage_that_does_not_exist_is_refused_by_the_parser() -> None:
    with pytest.raises(SystemExit):
        bulk_ingest.build_parser().parse_args(['--folder', '/data/a', '--skip', 'sharpen'])


def test_the_upload_client_takes_the_same_flag() -> None:
    args = ingest_upload.build_parser().parse_args(['--root', '/data', '--skip', 'detect'])
    assert skipped_stages(args) == {'detect': False}
