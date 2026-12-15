"""The verdict logic, parsers and row wiring of the batched live checks (fakes only; no stack)."""

from __future__ import annotations

import argparse
import json
from typing import Any

import httpx
import pytest

from scripts.bench._accounts_http import Reply
from scripts.bench.live_checks import rows_about, rows_vchord, verdict as v
from scripts.bench.live_checks.ctx import Api, Ctx
from tests._fake_args import fake_as


def _seq(rel: str) -> dict[str, Any]:
    return {'Node Type': 'Seq Scan', 'Relation Name': rel}


def test_seq_scan_above_threshold_is_found_below_is_not() -> None:
    big = v.plan_findings(_seq('claims'), {'claims': 50_000}, seq_min_rows=10_000, loops_max=1000)
    small = v.plan_findings(_seq('claims'), {'claims': 50}, seq_min_rows=10_000, loops_max=1000)
    assert big == ['seq scan of claims (50000 rows)']
    assert small == []


def test_nested_loop_uses_actual_loops_else_outer_estimate() -> None:
    analysed = {
        'Node Type': 'Nested Loop',
        'Plans': [{'Plan Rows': 5}, {'Actual Loops': 5000}],
    }
    generic = {'Node Type': 'Nested Loop', 'Plans': [{'Plan Rows': 2000}, {}]}
    quiet = {'Node Type': 'Nested Loop', 'Plans': [{'Plan Rows': 5}, {'Actual Loops': 5}]}
    assert v.plan_findings(analysed, {}, seq_min_rows=1, loops_max=1000) == [
        'nested loop with 5000 loops'
    ]
    assert v.plan_findings(generic, {}, seq_min_rows=1, loops_max=1000) == [
        'nested loop with 2000 loops'
    ]
    assert v.plan_findings(quiet, {}, seq_min_rows=1, loops_max=1000) == []


def test_findings_are_found_in_child_nodes() -> None:
    plan = {'Node Type': 'Limit', 'Plans': [_seq('events')]}
    assert v.plan_findings(plan, {'events': 99_999}, seq_min_rows=10, loops_max=1)


@pytest.mark.parametrize(
    ('query', 'ok'),
    [
        ('SELECT 1 FROM t WHERE a = $1', True),
        ('with x as (select 1) select * from x', True),
        ('SELECT op_bind_scope($1, $2)', False),
        ('SELECT set_config($1, $2, $3)', False),
        ('SET LOCAL ROLE x', False),
        ('BEGIN', False),
    ],
)
def test_explainable(query: str, ok: bool) -> None:
    assert v.explainable(query) is ok


def test_placeholder_count() -> None:
    assert v.placeholder_count('a = $1 and b = $3') == 3
    assert v.placeholder_count('select 1') == 0


def test_db_top_verdict() -> None:
    assert v.db_top_verdict({}, 0)[0] == 'info'
    assert v.db_top_verdict({'q': ['seq scan of x']}, 3)[0] == 'fail'
    assert v.db_top_verdict({'q': []}, 3)[0] == 'pass'


def test_since_reset_without_a_reset_is_not_a_pass() -> None:
    assert v.since_reset_verdict('pass', 'ok', None)[0] == 'info'
    assert v.since_reset_verdict('fail', 'bad', None)[0] == 'fail'
    assert v.since_reset_verdict('pass', 'ok', '2026-12-05')[0] == 'pass'


def test_recall() -> None:
    assert v.recall_at_k([1, 2, 3, 9], [1, 2, 3, 4]) == 0.75
    assert v.recall_at_k([], []) == 1.0
    assert v.mean_recall([([1], [1]), ([2], [3])]) == 0.5
    assert v.mean_recall([]) is None


def test_parse_captions_coco_and_lines_dedupe() -> None:
    coco = json.dumps({'annotations': [{'caption': ' A dog. '}, {'caption': 'A dog.'}, {'id': 1}]})
    assert v.parse_captions(coco) == ['A dog.']
    assert v.parse_captions('a\n\nb\na\n') == ['a', 'b']


def test_pick_queries_is_stable_and_bounded() -> None:
    caps = [f'c{i}' for i in range(20)]
    assert v.pick_queries(caps, 5, 1) == v.pick_queries(caps, 5, 1)
    assert len(v.pick_queries(caps, 50, 1)) == 20


def test_index_verdict() -> None:
    assert (
        v.index_verdict(has_index=True, valid=False, ready=True, table_rows=5, min_rows=100)[0]
        == 'fail'
    )
    assert (
        v.index_verdict(has_index=False, valid=False, ready=False, table_rows=500, min_rows=100)[0]
        == 'fail'
    )
    assert (
        v.index_verdict(has_index=False, valid=False, ready=False, table_rows=5, min_rows=100)[0]
        == 'info'
    )
    assert (
        v.index_verdict(has_index=True, valid=True, ready=True, table_rows=500, min_rows=100)[0]
        == 'pass'
    )


def test_search_verdict_bars() -> None:
    assert v.search_verdict(400, 0.99, p95_bar_ms=300, recall_bar=0.95)[0] == 'fail'
    assert v.search_verdict(100, 0.90, p95_bar_ms=300, recall_bar=0.95)[0] == 'fail'
    assert v.search_verdict(100, 0.99, p95_bar_ms=300, recall_bar=0.95)[0] == 'pass'
    assert v.search_verdict(None, None, p95_bar_ms=300, recall_bar=0.95)[0] == 'skip'


def _job(i: str, **fields: Any) -> dict[str, Any]:
    return {'id': i, 'result': fields, 'progress': {}}


def test_gpu_tally_accepts_hardware_and_codec_not_decodable() -> None:
    jobs = [
        _job('a', decoder='hardware', encoder='hardware'),
        _job('b', decoder='cpu', decoder_fallback='codec_not_decodable', encoder='hardware'),
    ]
    tally = v.gpu_tally(jobs)
    assert tally['violations'] == []
    assert v.gpu_verdict(tally)[0] == 'pass'


def test_gpu_tally_fails_an_unrecorded_or_avoidable_fallback() -> None:
    tally = v.gpu_tally(
        [
            _job('a', decoder='cpu'),
            _job('b', encoder='cpu', encoder_fallback='nvenc_open_failed'),
            _job('c', decoder='cpu', decoder_fallback='no_nvdec'),
        ]
    )
    assert len(tally['violations']) == 3
    assert v.gpu_verdict(tally)[0] == 'fail'


def test_gpu_tally_reads_progress_when_result_has_nothing_and_info_without_data() -> None:
    from_progress = v.gpu_tally([{'id': 'p', 'result': None, 'progress': {'decoder': 'hardware'}}])
    assert from_progress['jobs_with_media_fields'] == 1
    empty = v.gpu_tally([{'id': 'x', 'result': {}, 'progress': {}}])
    assert v.gpu_verdict(empty)[0] == 'info'


DMON = """# gpu    sm   mem   enc   dec   jpg   ofa
# Idx     %     %     %     %     %     %
    0    10     5    40    12     -     -
    2     0     0     0     0     -     -
    0    11     5    75     3     -     -
"""


def test_parse_dmon_and_peaks() -> None:
    samples = v.parse_dmon(DMON)
    assert len(samples) == 3
    assert v.peak_utilisation(samples) == {0: {'enc': 75, 'dec': 12}, 2: {'enc': 0, 'dec': 0}}


def _dup(**over: Any) -> tuple[v.Verdict, str]:
    base: dict[str, Any] = {
        'first_status': 202, 'other_key_status': 409, 'other_key_error': 'job_busy',
        'same_key_status': 202, 'same_key_job': 'j1', 'first_job': 'j1', 'served_state_running': True,
    }  # fmt: skip
    return v.dup_verdict(**{**base, **over})


def test_dup_verdict() -> None:
    assert _dup()[0] == 'pass'
    assert _dup(other_key_status=202, other_key_error=None)[0] == 'fail'
    assert _dup(same_key_job='j2')[0] == 'fail'
    assert _dup(served_state_running=False)[0] == 'fail'
    assert _dup(first_status=422, first_job=None)[0] == 'info'


@pytest.mark.parametrize(
    ('tag', 'release', 'commit', 'ok'),
    [
        ('repo/api:0.7.0', '0.7.0', None, True),
        ('repo/api:v0.7.0', '0.7.0', None, True),
        ('repo/api:0.7.0-rc1', '0.7.0-rc1', None, True),
        ('repo/api:0.7.0-1a2b3c4', '0.7.0', '1a2b3c4', True),
        ('repo/api:0.6.0', '0.7.0', 'abc1234', False),
        ('repo/api:latest', '0.7.0', None, False),
    ],
)
def test_tag_matches(tag: str, release: str, commit: str | None, ok: bool) -> None:
    assert v.tag_matches(tag, release, commit) is ok


def test_about_verdict() -> None:
    about = {'release_version': '0.7.0', 'build_date': '2026-12-05T10:00:00Z', 'commit': None}
    assert v.about_verdict(about, 200, 200, 'r:0.7.0')[0] == 'pass'
    assert v.about_verdict(about, 200, 200, None)[0] == 'info'
    assert v.about_verdict(about, 404, 200, 'r:0.7.0')[0] == 'fail'
    assert v.about_verdict({**about, 'build_date': None}, 200, 200, 'r:0.7.0')[0] == 'fail'
    assert v.about_verdict(about, 200, 200, 'r:0.6.0')[0] == 'fail'
    assert v.about_verdict(None, 200, 200, None)[0] == 'fail'


class _FakeApi:
    prefix = '/curation'

    def __init__(self, answers: dict[str, tuple[int, str]]) -> None:
        self._answers = answers

    def get(self, path: str, **_: Any) -> Reply:
        status, text = self._answers[path]
        return Reply(status, httpx.Headers(), text)


def test_about_row_reads_the_three_routes() -> None:
    body = json.dumps({'release_version': '0.7.0', 'build_date': 'd', 'commit': None})
    api = _FakeApi(
        {
            '/curation/about': (200, body),
            '/curation/about/license': (200, 'x'),
            '/curation/about/notices': (200, 'y'),
        }
    )
    ctx = Ctx(argparse.Namespace(image_tag='r:0.7.0'), fake_as(Api, api))
    row = rows_about.run(ctx)
    assert row.verdict == 'pass'
    assert json.loads(row.json_line())['row'] == 'about'


def test_vchord_route_timing_stops_on_a_refusal_and_drops_the_warm_up() -> None:
    class Timed:
        def __init__(self, status: int) -> None:
            self.status = status

        def get(self, path: str, **_: Any) -> Reply:
            return Reply(self.status, httpx.Headers(), '{}')

    ok = rows_vchord.time_route(
        Ctx(argparse.Namespace(), fake_as(Api, Timed(200))), '/p', ['q'] * 10
    )
    assert len(ok) == 10 - rows_vchord.WARM_UP
    with pytest.raises(RuntimeError, match='503'):
        rows_vchord.time_route(Ctx(argparse.Namespace(), fake_as(Api, Timed(503))), '/p', ['q'])


def test_worst() -> None:
    assert v.worst(['pass', 'info', 'fail']) == 'fail'
    assert v.worst(['pass', 'info']) == 'info'
    assert v.worst(['skip']) == 'skip'


def test_gpu_tally_fails_a_reason_the_card_does_not_force() -> None:
    tally = v.gpu_tally([_job('a', decoder='cpu', decoder_fallback='something_new')])
    assert tally['violations'] == ['a: decoder fell back (something_new)']


@pytest.mark.parametrize('gpus', ['1', '0,1', '0;rm', '', 'a'])
def test_check_gpus_refuses_gpu_one_and_junk(gpus: str) -> None:
    with pytest.raises(ValueError, match='--gpus'):
        v.check_gpus(gpus)


def test_check_gpus_accepts_the_default() -> None:
    assert v.check_gpus('0,2') == '0,2'
