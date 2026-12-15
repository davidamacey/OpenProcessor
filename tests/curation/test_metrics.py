"""Tests for the curation Prometheus metric registry.

Previously ``test_all_counters_increment_without_error`` and
``test_histogram_observes_without_error`` called ``.inc()``/``.observe()``
and asserted nothing about the effect — they'd pass identically if the
metric objects were no-ops. Replaced with real assertions on the
collected sample values, label sets, and the actual ``/metrics``
exposition text.
"""

from __future__ import annotations

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from src.services.curation import metrics


def _sample_value(collector, **labels) -> float:
    """Current value of one labeled (or unlabeled) collector."""
    child = collector.labels(**labels) if labels else collector
    return child._value.get()


def _histogram_count_and_sum(collector) -> tuple[float, float]:
    """Read a labeled Histogram child's ``_count``/``_sum`` samples via
    its own ``collect()`` (the public API), not the internal buckets."""
    (sample_family,) = collector.collect()
    count = next(s.value for s in sample_family.samples if s.name.endswith('_count'))
    total = next(s.value for s in sample_family.samples if s.name.endswith('_sum'))
    return count, total


def test_histogram_observe_updates_count_and_sum() -> None:
    hist = metrics.OP_OPEN_VOCAB_CALL_SECONDS.labels(outcome='test-histogram')
    before_count, before_sum = _histogram_count_and_sum(hist)
    for v in (0, 1, 2, 3):
        hist.observe(v)
    after_count, after_sum = _histogram_count_and_sum(hist)
    assert after_count == before_count + 4
    assert after_sum == before_sum + (0 + 1 + 2 + 3)


def test_registry_sees_expected_metric_names_and_label_sets() -> None:
    expected_labeled = {
        'op_region_segmenter_calls_total': ('profile', 'class_name', 'outcome'),
        'op_stage_a_segmenter_duration_seconds': ('outcome',),
        'op_open_vocab_call_seconds': ('outcome',),
    }

    collected: set[str] = set()
    for collector in list(REGISTRY._collector_to_names.values()):
        collected.update(collector)
    missing = {
        name
        for name in expected_labeled
        if not any(c == name or c.startswith(f'{name}_') for c in collected)
    }
    assert not missing, f'Missing from registry: {sorted(missing)}'

    # Label sets: each metric's own `_labelnames` attribute is the real
    # source of truth, checked against a literal expected tuple (not
    # re-derived from the metric itself).
    for name, expected_labelnames in expected_labeled.items():
        metric_attr = name.upper()
        collector = getattr(metrics, metric_attr)
        assert collector._labelnames == expected_labelnames, (
            f'{name} label set changed: {collector._labelnames!r}'
        )


def test_metrics_exposition_contains_curation_histogram_after_observe() -> None:
    """The actual /metrics HTTP exposition — not just the in-process
    registry — contains a curation metric and its label after a real
    observation, proving the whole collection -> render path works."""
    from src.main import app

    metrics.OP_OPEN_VOCAB_CALL_SECONDS.labels(outcome='test-exposition').observe(1.0)

    client = TestClient(app)
    body = client.get('/metrics').text
    assert 'op_open_vocab_call_seconds_count{outcome="test-exposition"}' in body
