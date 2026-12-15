"""The gate inside the full-image pass -- tier 1 registry rules, tier 2
vision-model pre-check, tier 3 hit-rate, skips counted, nothing edited."""

from __future__ import annotations

from typing import Any

import pytest

from curation.open_vocab_fixtures import FakeSegmenter, StatefulRegistry, cand
from src.services.curation.open_vocab_gate import save_tracker
from src.services.detection.segmenter_gate import HitRateTracker


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = StatefulRegistry()
    monkeypatch.setattr('src.services.curation.open_vocab_run.get_class_registry', lambda: registry)


def _seg() -> FakeSegmenter:
    seg = FakeSegmenter()
    seg.default = [cand()]
    return seg


class _Vlm:
    def __init__(self, answers: dict[str, bool | None]) -> None:
        self.answers = answers
        self.asked: list[str] = []

    async def __call__(self, jpeg: bytes, prompt: str) -> bool | None:
        self.asked.append(prompt)
        answer = self.answers.get(prompt, True)
        if answer is None:
            raise RuntimeError('endpoint down')
        return answer


TWO = [
    {'prompt': 'cone', 'class_name': 'cone'},
    {'prompt': 'cup', 'class_name': 'cup'},
]


@pytest.mark.asyncio
async def test_a_failed_stats_write_never_fails_the_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: a failed stats write never fails the pass
    from sqlalchemy.exc import OperationalError

    async def down() -> None:
        raise OperationalError('select', {}, Exception('database down'))

    monkeypatch.setattr('src.services.curation.open_vocab_gate.bound_project_id', down)
    await save_tracker(HitRateTracker())  # logged, not raised


def _sample(counter_or_hist: Any, **labels: str) -> float:
    child = counter_or_hist.labels(**labels)
    if hasattr(child, '_buckets'):
        return sum(b.get() for b in child._buckets)
    return child._value.get()
