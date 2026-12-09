"""Pin every metric name referenced by the Grafana dashboards and
Prometheus alert rules to a fixture of metrics this stack's frame engine,
DCGM-exporter and node-exporter actually export.

Bug this guards against: a panel or rule that queries a metric name the
stack never exposes is always empty and never fires (the retired model
server's dashboards had "Model Ready" and "GPU Temperature" panels and a
``ModelNotReady`` alert of that kind, and a ``histogram_quantile`` over a
counter that has no ``_bucket`` series). The frame engine exports sums and
counts, not histograms, so a quantile over its series is the same bug.

The engine's names are read from where the engine registers them
(``engine/crates/frame_engine/src``); the DCGM and node-exporter fixtures
were captured 2026-09-26 from a live stack's exposition endpoints:
- dcgm-exporter ``/metrics`` (``nvcr.io/nvidia/k8s/dcgm-exporter:3.3.5-3.4.0-ubuntu22.04``,
  the exact image pinned in docker-compose.yml's ``dcgm-exporter`` service);
- node-exporter ``/metrics`` (``prom/node-exporter:v1.10.2``, the exact
  image pinned in docker-compose.yml's ``node-exporter`` service).

Fixing a real drift here (a DCGM/node-exporter version bump adding
or renaming metrics) means re-capturing this fixture against the new
image, not just adding names to make the test pass.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATHS = tuple(sorted((REPO_ROOT / 'monitoring' / 'dashboards').glob('*.json')))
ALERT_PATH = REPO_ROOT / 'monitoring' / 'alerts' / 'engine-alerts.yml'

# The synthetic series Prometheus itself adds to every scrape.
_PROMETHEUS_METRICS = frozenset({'up'})

# The frame engine's pipeline series (engine/crates/frame_engine/src/metrics.rs), as its exposition
# names them: a counter gains `_total`, a gauge keeps its name. The model series are read from
# models/metrics.rs below. test_the_engine_stage_series_are_registered_by_the_engine pins each one
# to its registration.
_ENGINE_STAGE_METRICS = frozenset(
    {
        'op_frame_engine_stage_seconds_total',
        'op_frame_engine_stage_observations_total',
        'op_frame_engine_in_flight',
        'op_frame_engine_overloads_total',
        'op_frame_engine_request_deadlines_total',
    }
)

# Captured from dcgm-exporter:3.3.5-3.4.0-ubuntu22.04's /metrics.
_DCGM_METRICS = frozenset(
    {
        'DCGM_FI_DEV_MEMORY_TEMP',
        'DCGM_FI_DEV_GPU_TEMP',
        'DCGM_FI_DEV_POWER_USAGE',
        'DCGM_FI_DEV_GPU_UTIL',
        'DCGM_FI_DEV_MEM_COPY_UTIL',
        'DCGM_FI_DEV_ENC_UTIL',
        'DCGM_FI_DEV_DEC_UTIL',
        'DCGM_FI_DEV_VGPU_LICENSE_STATUS',
        'DCGM_FI_DEV_FB_USED',
        # Re-checked 2026-10-03 against the live dcgm-exporter /metrics.
        'DCGM_FI_DEV_FB_FREE',
        'DCGM_FI_DEV_SM_CLOCK',
        'DCGM_FI_DEV_XID_ERRORS',
        'DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION',
        # Profiling fields enabled by monitoring/dcgm-counters.csv (DCGM user guide, profiling
        # metrics); not yet re-captured from a live exporter.
        'DCGM_FI_PROF_SM_ACTIVE',
        'DCGM_FI_PROF_SM_OCCUPANCY',
        'DCGM_FI_PROF_PIPE_TENSOR_ACTIVE',
        'DCGM_FI_PROF_DRAM_ACTIVE',
        'DCGM_FI_PROF_PCIE_TX_BYTES',
        'DCGM_FI_PROF_PCIE_RX_BYTES',
    }
)

# Captured from node-exporter:v1.10.2's /metrics (a small, stable
# well-known subset -- only the ones this repo's dashboards actually use).
_NODE_EXPORTER_METRICS = frozenset(
    {
        'node_cpu_seconds_total',
        'node_load1',
        'node_memory_MemTotal_bytes',
        'node_memory_MemAvailable_bytes',
        'node_memory_Buffers_bytes',
        'node_memory_Cached_bytes',
    }
)

# Prometheus-side names for the API (op_* custom counters/histograms and the
# HTTP instrumentation histogram), the node-exporter extras and the synthetic
# ALERTS series. Captured 2026-10-03 from the live Prometheus label values.
_API_METRICS = frozenset(
    {
        # Defined in src/services/periodic/job_stats.py and src/core/metrics.py.
        'op_jobs',
        'op_jobs_oldest_queued_seconds',
        'op_jobs_failed_24h',
        'op_disk_free_ratio',
        # src/tasks/runtime/job_metrics.py (served by every Celery worker).
        'op_job_duration_seconds_bucket',
        'op_job_duration_seconds_count',
        'op_job_duration_seconds_sum',
        'op_jobs_failed_total',
        'http_request_duration_seconds_count',
        'http_request_duration_seconds_bucket',
        'op_pipeline_stage_seconds_count',
        'op_pipeline_stage_seconds_sum',
        'op_pipeline_stage_seconds_bucket',
        'op_pipeline_stage_bytes_total',
        'op_source_image_decode_count_total',
        'op_source_image_prefetch_hits_total',
        'op_source_image_prefetch_misses_total',
        'op_open_vocab_items_written_total',
        'op_vlm_call_combined_count_total',
        'op_vlm_call_separate_count_total',
        'op_vlm_combined_parse_failure_total',
        # Issue #94 series. Defined in src/services/curation/ops_metrics.py and
        # pinned there (tests/curation/test_ops_metrics.py); not yet captured
        # from a live Prometheus -- confirm on the next deploy.
        'op_ingest_images_total',
        'op_ingest_items_total',
        'op_queue_depth',
        'op_worker_last_heartbeat_timestamp_seconds',
        'op_worker_up',
        'op_region_segmenter_request_seconds_bucket',
        'op_region_segmenter_request_seconds_count',
        'op_region_segmenter_request_seconds_sum',
        'op_region_segmenter_requests_total',
        'op_detection_worker_items_total',
        'op_vlm_tokens_total',
        'op_vlm_request_seconds_bucket',
        'op_vlm_request_seconds_count',
        'op_vlm_request_seconds_sum',
        'node_load5',
        'node_load15',
        'ALERTS',
    }
)

ENGINE_METRICS_SOURCE = (
    REPO_ROOT / 'engine' / 'crates' / 'frame_engine' / 'src' / 'models' / 'metrics.rs'
)


def _engine_model_metrics() -> frozenset[str]:
    """The series of the models the frame engine runs itself, as its exposition names them: read
    from where the engine registers them (plan 6.5), because that registration is what they are. The
    exposition adds ``_total`` to a counter (``ModelMetrics::register``); a gauge keeps its name."""
    source = ENGINE_METRICS_SOURCE.read_text(encoding='utf-8')
    counters = {
        f'op_frame_engine_{name}_total' for name in re.findall(r'\(\s*"(model_\w+)",\s*"', source)
    }
    gauges = set(re.findall(r'register\(\s*"(op_frame_engine_\w+)"', source))
    return frozenset(counters | gauges)


_ENGINE_MODEL_METRICS = _engine_model_metrics()

REAL_METRIC_NAMES = (
    _PROMETHEUS_METRICS
    | _ENGINE_STAGE_METRICS
    | _ENGINE_MODEL_METRICS
    | _DCGM_METRICS
    | _NODE_EXPORTER_METRICS
    | _API_METRICS
)

# PromQL functions/aggregators/keywords that look like bare identifiers in
# an `expr` string but are never metric names.
_PROMQL_KEYWORDS = frozenset(
    {
        'rate',
        'irate',
        'sum',
        'avg',
        'min',
        'max',
        'count',
        'by',
        'without',
        'on',
        'group_left',
        'group_right',
        'histogram_quantile',
        'humanize',
        'humanizePercentage',
        'or',
        'vector',
        'clamp_min',
        'topk',
        'increase',
        'le',
        'mode',  # only ever a label key (node_cpu_seconds_total{mode=...}), never a metric
    }
)

_IDENTIFIER_RE = re.compile(r'[A-Za-z_:][A-Za-z0-9_:]*')
_LABEL_MATCHER_RE = re.compile(r'\{[^}]*\}')
_RANGE_VECTOR_RE = re.compile(r'\[[^\]]*\]')  # e.g. "[5m]" -- not an identifier
_AGGREGATION_CLAUSE_RE = re.compile(r'\b(?:by|without)\s*\([^)]*\)')


def _metric_names_in_expr(expr: str) -> set[str]:
    """Extract bare metric-name identifiers from a PromQL expression.

    Strips label-matcher blocks (`{model=~".*"}`), `by (...)`/`without
    (...)` aggregation clauses (label names, not metrics) and range-vector
    durations (`[5m]` -- the trailing `m`/`h`/`s` would otherwise look like
    a stray one-letter identifier) before tokenizing, then drops PromQL
    functions/keywords and anything immediately followed by `(` (a
    function call, not a metric).
    """
    stripped = _LABEL_MATCHER_RE.sub(' ', expr)
    stripped = _AGGREGATION_CLAUSE_RE.sub(' ', stripped)
    stripped = _RANGE_VECTOR_RE.sub(' ', stripped)
    stripped = re.sub(r'\b\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\b', ' ', stripped)  # numeric literals
    names: set[str] = set()
    for m in _IDENTIFIER_RE.finditer(stripped):
        name = m.group(0)
        if name in _PROMQL_KEYWORDS:
            continue
        if name[0].isdigit():
            continue
        # A function call: the identifier is immediately followed by '('.
        if stripped[m.end() : m.end() + 1] == '(':
            continue
        names.add(name)
    return names


def _dashboard_exprs(path: Path) -> list[str]:
    data = json.loads(path.read_text())
    exprs: list[str] = []
    for panel in data.get('panels', []):
        for target in panel.get('targets', []) or []:
            expr = target.get('expr')
            ds = target.get('datasource')
            if isinstance(ds, dict) and ds.get('type') == 'loki':
                continue  # LogQL, not PromQL
            if expr:
                exprs.append(expr)
    return exprs


def _alert_exprs(path: Path) -> list[str]:
    data = yaml.safe_load(path.read_text())
    exprs: list[str] = []
    for group in data.get('groups', []):
        for rule in group.get('rules', []):
            expr = rule.get('expr')
            if expr:
                exprs.append(expr)
    return exprs


def _grafana_alert_exprs(path: Path) -> list[tuple[str, str]]:
    """``(rule title, expr)`` of every query of every Grafana-provisioned rule (the
    queries sit under ``data[].model.expr``, not at the rule's top level)."""
    data = yaml.safe_load(path.read_text())
    return [
        (rule['title'], query['model']['expr'])
        for group in data.get('groups', [])
        for rule in group.get('rules', [])
        for query in rule.get('data', [])
        if query.get('model', {}).get('expr')
    ]


def test_the_engine_series_the_dashboards_query_are_registered_by_the_engine() -> None:
    assert {
        'op_frame_engine_model_inference_count_total',
        'op_frame_engine_model_queue_seconds_total',
        'op_frame_engine_model_compute_seconds_total',
        'op_frame_engine_model_device_bytes',
    } <= _ENGINE_MODEL_METRICS


def test_the_engine_stage_series_are_registered_by_the_engine() -> None:
    source = (REPO_ROOT / 'engine' / 'crates' / 'frame_engine' / 'src' / 'metrics.rs').read_text(
        encoding='utf-8'
    )
    for name in _ENGINE_STAGE_METRICS:
        assert f'"{name.removesuffix("_total")}"' in source, name


def test_fixture_is_nonempty_and_disjoint_from_promql_keywords() -> None:
    assert REAL_METRIC_NAMES
    assert not (REAL_METRIC_NAMES & _PROMQL_KEYWORDS)


def test_dashboard_metric_names_are_real() -> None:
    unknown: dict[str, set[str]] = {}
    for path in DASHBOARD_PATHS:
        for expr in _dashboard_exprs(path):
            bad = _metric_names_in_expr(expr) - REAL_METRIC_NAMES
            if bad:
                unknown.setdefault(f'{path.name}: {expr}', set()).update(bad)
    assert not unknown, (
        'dashboard panel(s) query metric(s) not in the real-metrics fixture '
        f'(always-empty panel risk): {unknown}'
    )


def test_alert_metric_names_are_real() -> None:
    unknown: dict[str, set[str]] = {}
    for expr in _alert_exprs(ALERT_PATH):
        bad = _metric_names_in_expr(expr) - REAL_METRIC_NAMES
        if bad:
            unknown.setdefault(expr, set()).update(bad)
    assert not unknown, (
        'alert rule(s) query metric(s) not in the real-metrics fixture '
        f'(never-fires risk): {unknown}'
    )


def test_no_alert_or_panel_reads_a_retired_model_server_series() -> None:
    """The model server is gone: no rule or panel may read an ``nv_*`` series, and no panel may be
    titled "Model Ready" (there is no readiness gauge to back it)."""
    for expr in _alert_exprs(ALERT_PATH):
        assert 'nv_' not in expr
    for path in DASHBOARD_PATHS:
        assert not any('nv_' in e for e in _dashboard_exprs(path)), path.name

    dashboard = json.loads(
        (REPO_ROOT / 'monitoring' / 'dashboards' / 'engine-unified-dashboard.json').read_text()
    )
    titles = {p.get('title') for p in dashboard.get('panels', [])}
    assert 'Model Ready' not in titles


def test_gpu_temperature_panel_uses_dcgm() -> None:
    dashboard = json.loads(
        (REPO_ROOT / 'monitoring' / 'dashboards' / 'engine-unified-dashboard.json').read_text()
    )
    panels = {p.get('title'): p for p in dashboard.get('panels', [])}
    assert 'GPU Temperature' in panels
    exprs = [t['expr'] for t in panels['GPU Temperature']['targets']]
    assert any('DCGM_FI_DEV_GPU_TEMP' in e for e in exprs)


def test_every_dashboard_is_provisionable_and_linked() -> None:
    uids: set[str] = set()
    for path in DASHBOARD_PATHS:
        data = json.loads(path.read_text())
        assert data['uid'] not in uids, path.name
        uids.add(data['uid'])
        assert data['title'], path.name
        assert data['panels'], path.name
        assert 'openprocessor' in data.get('tags', []), path.name
        assert any(link.get('type') == 'dashboards' for link in data.get('links', [])), path.name


GRAFANA_ALERTING_PATH = REPO_ROOT / 'monitoring' / 'grafana-alerting.yml'


def test_grafana_alert_rules_query_only_real_metrics() -> None:
    """The Grafana rules were never checked: Model Not Ready, High GPU
    Temperature and the error-rate rule (``http_requests_total``) read series nothing
    exports, so none could fire."""
    rules = _grafana_alert_exprs(GRAFANA_ALERTING_PATH)
    assert rules
    unknown = {
        f'{title}: {expr.strip()}': bad
        for title, expr in rules
        if (bad := _metric_names_in_expr(expr) - REAL_METRIC_NAMES)
    }
    assert not unknown, f'Grafana rule(s) query metric(s) nothing exports: {unknown}'


def test_the_gpu_temperature_rule_reads_dcgm() -> None:
    rules = dict(_grafana_alert_exprs(GRAFANA_ALERTING_PATH))
    assert 'DCGM_FI_DEV_GPU_TEMP' in rules['High GPU Temperature']
    assert 'Model Not Ready' not in rules
    assert 'up{job="frame-engine"}' in rules['Frame Engine Down']


def test_the_grafana_folder_is_named_for_this_product() -> None:
    data = yaml.safe_load(GRAFANA_ALERTING_PATH.read_text())
    assert {g['folder'] for g in data['groups']} == {'OpenProcessor Alerts'}


def test_a_contact_point_that_cannot_deliver_says_so_in_its_name() -> None:
    """The shipped receivers post to a localhost address nothing listens on, so nobody is
    notified until the operator replaces them; the name must not suggest otherwise."""
    data = yaml.safe_load(GRAFANA_ALERTING_PATH.read_text())
    points = {p['name']: p for p in data['contactPoints']}
    for name, point in points.items():
        for receiver in point['receivers']:
            url = receiver.get('settings', {}).get('url', '')
            if 'localhost' in url or '127.0.0.1' in url:
                assert name.startswith('unconfigured-'), name
    policy = data['policies'][0]
    routed = {policy['receiver'], *(r['receiver'] for r in policy['routes'])}
    assert routed <= set(points)


def test_the_ingest_dashboard_lists_every_ingest_stage() -> None:
    """A stage timer nobody can pick in the stage selector is a measurement nobody reads (the
    per-photo flow adds its own timers beside the engine call, claim and publish)."""
    from src.utils.stage_timing import STAGES

    dashboard = json.loads(
        (REPO_ROOT / 'monitoring' / 'dashboards' / 'ingest-pipeline.json').read_text()
    )
    selector = next(v for v in dashboard['templating']['list'] if v['name'] == 'stage')
    listed = set(selector['query'].split(','))
    ingest_stages = {s for s in STAGES if not s.startswith('project_create')}
    assert ingest_stages <= listed, sorted(ingest_stages - listed)
