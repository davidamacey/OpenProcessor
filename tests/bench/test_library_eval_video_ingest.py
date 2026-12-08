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

    import pytest


HEALTH = '/library/health_report'
HEALTH_GETS = {'/jobs/h1': {'status': 'completed'}}
HEALTH_POSTS = {'/library/health_report/run': {'id': 'h1'}}
WORD = 'video_unreadable'


def _unknown(
    name: str, why: str = 'The file could not be read as a video.', refusal: str | None = WORD
) -> dict[str, str | None]:
    return {
        'kind': 'unknown_file',
        'path': f'Videos/{name}',
        'sentence': f'{name} was not imported. {why}',
        'refusal': refusal,
    }


def _crafted_row(tmp_path: Path, findings: list[dict[str, str | None]], names: list[str]) -> tuple:
    crafted = [fx.file_entry(n, kind='crafted_bad', refusal_code=WORD) for n in names]
    set_v = vin.load_set_v(fx.manifest(tmp_path, crafted))
    gets = fx.library([], {}) | HEALTH_GETS | {HEALTH: {'findings': findings, 'next_cursor': None}}
    api = fx.FakeApi(gets, HEALTH_POSTS)
    rows = ve_rows_intake.row_ingest(fx.make_ctx(api, set_v, tmp_path))
    row = next(r for r in rows if r['bar'] == ve_bars.INGEST_REFUSAL_CODE_WRONG.name)
    return row, api


def test_a_file_refused_at_registration_counts_when_the_health_report_names_it(
    tmp_path: Path,
) -> None:
    findings = [_unknown('a.mp4'), _unknown('b.mp4')]
    row, api = _crafted_row(tmp_path, findings, ['a', 'b', 'c'])
    assert (row['verdict'], row['value'], row['files']) == ('fail', 1, ['c.mp4'])
    assert row['crafted']['a.mp4'] == {
        'expected': WORD,
        'served_status': 'refused_at_registration',
        'served_code': WORD,
        'health_sentence': 'a.mp4 was not imported. The file could not be read as a video.',
    }
    assert row['crafted']['c.mp4']['served_status'] == 'not_registered'
    assert [c for c in api.calls if c[0] == 'POST'] == [('POST', HEALTH_POSTS_PATH, {})]


HEALTH_POSTS_PATH = '/library/health_report/run'


def test_a_not_registered_file_whose_finding_has_another_sentence_stays_a_miss(
    tmp_path: Path,
) -> None:
    row, _ = _crafted_row(tmp_path, [_unknown('a.mp4', 'Some other reason.', refusal=None)], ['a'])
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_the_refusal_word_is_read_from_the_field_not_the_sentence(tmp_path: Path) -> None:
    row, _ = _crafted_row(tmp_path, [_unknown('a.mp4', 'Some other reason.')], ['a'])
    assert (row['verdict'], row['value']) == ('pass', 0)
    assert row['crafted']['a.mp4']['served_code'] == WORD


def _one_crafted(tmp_path: Path, states: list[dict[str, str | None]]) -> tuple:
    set_v = vin.load_set_v(
        fx.manifest(tmp_path, [fx.file_entry('c', kind='crafted_bad', refusal_code=WORD)])
    )
    gets = fx.library([fx.tile('i1')], {'i1': 'c.mp4'}) | HEALTH_GETS
    gets['/library/videos/i1'] = [fx.detail('c.mp4', analysis=a) for a in states]
    gets[HEALTH] = {'findings': [], 'next_cursor': None}
    api = fx.FakeApi(gets, HEALTH_POSTS)
    rows = ve_rows_intake.row_ingest(fx.make_ctx(api, set_v, tmp_path))
    row = next(r for r in rows if r['bar'] == ve_bars.INGEST_REFUSAL_CODE_WRONG.name)
    return row, api


DONE: dict[str, str | None] = {'state': 'done', 'refusal': None}
PENDING: dict[str, str | None] = {'state': 'pending', 'refusal': None}
REFUSED: dict[str, str | None] = {'state': 'refused', 'refusal': WORD}


def test_the_health_run_comes_first_when_an_analysed_crafted_file_is_done(
    tmp_path: Path,
) -> None:
    row, api = _one_crafted(tmp_path, [DONE, REFUSED])
    assert (row['verdict'], row['value']) == ('pass', 0)
    assert [c[1] for c in api.calls if c[0] == 'POST'] == [HEALTH_POSTS_PATH]


def test_a_crafted_item_that_goes_pending_then_refused_counts_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('time.sleep', lambda _s: None)
    row, _ = _one_crafted(tmp_path, [DONE, PENDING, PENDING, REFUSED])
    assert (row['verdict'], row['value']) == ('pass', 0)
    assert row['crafted']['c.mp4']['served_status'] == 'refused'


def test_a_crafted_item_still_pending_at_the_bound_is_a_miss_with_its_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('time.sleep', lambda _s: None)
    monkeypatch.setattr(ve_rows_intake, 'SETTLE_TIMEOUT_S', 0.05)
    row, _ = _one_crafted(tmp_path, [PENDING])
    assert (row['verdict'], row['value']) == ('fail', 1)
    assert row['crafted']['c.mp4']['served_status'] == 'pending'


def test_the_health_run_is_not_started_when_every_crafted_file_is_registered(
    tmp_path: Path,
) -> None:
    crafted = fx.file_entry('c', kind='crafted_bad', refusal_code=WORD)
    set_v = vin.load_set_v(fx.manifest(tmp_path, [crafted]))
    gets = fx.library([fx.tile('i1')], {'i1': 'c.mp4'})
    gets['/library/videos/i1'] = fx.detail('c.mp4', analysis={'state': 'refused', 'refusal': WORD})
    api = fx.FakeApi(gets)
    ve_rows_intake.row_ingest(fx.make_ctx(api, set_v, tmp_path))
    assert not [c for c in api.calls if c[0] == 'POST']


def test_ingest_row_records_expected_and_served_for_every_crafted_file(tmp_path: Path) -> None:
    crafted = [
        fx.file_entry(n, kind='crafted_bad', refusal_code='video_unreadable')
        for n in ('ok', 'other', 'gone')
    ]
    set_v = vin.load_set_v(fx.manifest(tmp_path, crafted))
    gets = fx.library([fx.tile('i1'), fx.tile('i2')], {'i1': 'ok.mp4', 'i2': 'other.mp4'})
    gets.update(HEALTH_GETS)
    gets[HEALTH] = {'findings': [], 'next_cursor': None}
    gets['/library/videos/i1'] = fx.detail(
        'ok.mp4', analysis={'state': 'refused', 'refusal': 'video_unreadable'}
    )
    gets['/library/videos/i2'] = fx.detail(
        'other.mp4', analysis={'state': 'refused', 'refusal': 'video_corrupt'}
    )
    row = next(
        r
        for r in ve_rows_intake.row_ingest(
            fx.make_ctx(fx.FakeApi(gets, HEALTH_POSTS), set_v, tmp_path)
        )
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
