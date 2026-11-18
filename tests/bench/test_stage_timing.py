"""The shared per-stage timer: fake clock, metric output, no behaviour change."""

from __future__ import annotations

import pytest
from prometheus_client import REGISTRY

from src.utils import stage_timing


def _hist_sum(stage: str) -> float:
    return REGISTRY.get_sample_value('op_pipeline_stage_seconds_sum', {'stage': stage}) or 0.0


def _hist_count(stage: str) -> float:
    return REGISTRY.get_sample_value('op_pipeline_stage_seconds_count', {'stage': stage}) or 0.0


def _bytes(stage: str) -> float:
    return REGISTRY.get_sample_value('op_pipeline_stage_bytes_total', {'stage': stage}) or 0.0


def test_timer_observes_elapsed_from_the_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(stage_timing, '_clock', lambda: next(ticks))
    before_sum, before_count = _hist_sum('decode'), _hist_count('decode')
    with stage_timing.stage_timer('decode'):
        pass
    assert _hist_sum('decode') - before_sum == pytest.approx(0.25)
    assert _hist_count('decode') - before_count == 1


def test_timer_counts_bytes_only_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage_timing, '_clock', lambda: 0.0)
    before = _bytes('embed')
    with stage_timing.stage_timer('embed'):
        pass
    assert _bytes('embed') == before
    with stage_timing.stage_timer('embed', nbytes=4096):
        pass
    assert _bytes('embed') - before == 4096


def test_timer_records_on_exception_and_does_not_swallow_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([1.0, 3.0])
    monkeypatch.setattr(stage_timing, '_clock', lambda: next(ticks))
    before = _hist_sum('crop')
    with pytest.raises(ValueError, match='boom'), stage_timing.stage_timer('crop'):
        raise ValueError('boom')
    assert _hist_sum('crop') - before == pytest.approx(2.0)


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError, match='unknown stage'):
        stage_timing.stage_timer('not_a_stage')


def test_bulk_index_is_timed() -> None:
    import asyncio
    from types import SimpleNamespace

    from src.services.curation.ingest import CurationIngestService

    class _Client:
        async def bulk(self, **_kw):
            return {'errors': False, 'items': []}

    service = SimpleNamespace(
        opensearch=_Client(),
        config=SimpleNamespace(images_index='images', items_index='items'),
        region_seed_status=None,
        _CROP_HUMAN_FIELD_GUARDS=(),
    )
    before = _hist_count('opensearch_write')
    result = asyncio.run(
        CurationIngestService._bulk_index(service, {'image_id': 'i1'}, [])  # type: ignore[arg-type]
    )
    assert result['images_indexed'] == 1
    assert _hist_count('opensearch_write') - before == 1
