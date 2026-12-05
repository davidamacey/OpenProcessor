"""library_eval_video: the ingest row keeps what the library served for every crafted file."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_rows_intake as ve_rows_intake,
    _video_set_v_input as vin,
)
from tests.bench import _video_eval_fakes as fx


if TYPE_CHECKING:
    from pathlib import Path


def test_ingest_row_records_expected_and_served_for_every_crafted_file(tmp_path: Path) -> None:
    crafted = [
        fx.file_entry(n, kind='crafted_bad', refusal_code='video_unreadable')
        for n in ('ok', 'other', 'gone')
    ]
    set_v = vin.load_set_v(fx.manifest(tmp_path, crafted))
    gets = fx.library([fx.tile('i1'), fx.tile('i2')], {'i1': 'ok.mp4', 'i2': 'other.mp4'})
    gets['/library/videos/i1'] = fx.detail(
        'ok.mp4', analysis={'state': 'refused', 'refusal': 'video_unreadable'}
    )
    gets['/library/videos/i2'] = fx.detail(
        'other.mp4', analysis={'state': 'refused', 'refusal': 'video_corrupt'}
    )
    row = next(
        r
        for r in ve_rows_intake.row_ingest(fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ve_bars.INGEST_REFUSAL_CODE_WRONG.name
    )
    assert (row['verdict'], row['value'], row['files']) == ('fail', 2, ['other.mp4', 'gone.mp4'])
    assert row['crafted'] == {
        'ok.mp4': {
            'expected': 'video_unreadable',
            'served_status': 'refused',
            'served_code': 'video_unreadable',
        },
        'other.mp4': {
            'expected': 'video_unreadable',
            'served_status': 'refused',
            'served_code': 'video_corrupt',
        },
        'gone.mp4': {
            'expected': 'video_unreadable',
            'served_status': 'not_registered',
            'served_code': None,
        },
    }
