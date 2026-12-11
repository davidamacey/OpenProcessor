"""Tests for the pure helpers in scripts/bench/baseline_suite.py."""

from __future__ import annotations

import json

from scripts.bench import baseline_suite as bs, run_baseline as rb, suite_probes
from scripts.bench.baseline_report import metrics_delta


def test_stage_table_joins_seconds_and_bytes() -> None:
    before: dict[str, float] = {}
    after = {
        'op_pipeline_stage_seconds_sum{stage=decode}': 4.0,
        'op_pipeline_stage_seconds_count{stage=decode}': 8.0,
        'op_pipeline_stage_bytes_total{stage=decode}': 800.0,
        'op_pipeline_stage_seconds_sum{stage=embed}': 3.0,
        'op_pipeline_stage_seconds_count{stage=embed}': 2.0,
    }
    table = suite_probes.stage_table(metrics_delta(before, after, ('op_',)))
    assert table['decode'] == {'calls': 8.0, 'seconds': 4.0, 'mean_ms': 500.0, 'bytes': 800.0}
    assert table['embed']['mean_ms'] == 1500.0


def test_chunks() -> None:
    assert [len(c) for c in suite_probes.chunks(list(range(10)), 4)] == [4, 4, 2]


def test_skip_flags_default_off_and_parse() -> None:
    base = [
        '--manifest', 'm.json', '--images', 'i', '--out', 'o.json', '--project', 'p',
        '--api-url', 'a', '--engine-metrics-url', 't',
    ]  # fmt: skip
    parser = bs.build_parser()
    off = parser.parse_args(base)
    assert off.skip_cluster is False
    on = parser.parse_args([*base, '--skip-cluster'])
    assert on.skip_cluster is True


def test_set_skipped_stages_puts_the_stage_set_at_the_current_revision() -> None:
    import httpx

    seen: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.content))
        if request.method == 'GET':
            return httpx.Response(
                200, json={'revision': 4, 'stages': {'detect': True, 'embed_crops': True}}
            )
        return httpx.Response(200, json={})

    url = 'http://api/curation/projects/p/processing'
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rb.set_skipped_stages(client, url, [])
        assert seen == []
        rb.set_skipped_stages(client, url, ['embed_crops'])
    assert [(m, p) for m, p, _ in seen] == [
        ('GET', '/curation/projects/p/processing'),
        ('PUT', '/curation/projects/p/processing'),
    ]
    body = json.loads(seen[1][2])
    assert body == {'stages': {'detect': True, 'embed_crops': False}, 'expected_revision': 4}


def test_metrics_url_is_the_python_app_not_the_public_port() -> None:
    from scripts.bench import run_baseline

    argv = ['--api-url', 'http://front:4603']
    suite = bs.build_parser().parse_args(
        ['--manifest', 'm', '--images', 'i', '--out', 'o', '--project', 'p',
         '--engine-metrics-url', 't', *argv]
    )  # fmt: skip
    assert suite.api_metrics_url == 'http://api-py:4613/metrics'
    base = run_baseline.build_parser().parse_args(
        [
            'm',
            *argv,
            '--out',
            'o',
            '--slug-prefix',
            's',
            '--policy',
            'all',
            '--api-metrics-url',
            'http://x/metrics',
        ]
    )
    assert base.api_metrics_url == 'http://x/metrics'
