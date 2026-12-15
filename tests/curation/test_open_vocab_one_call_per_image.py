"""The open-vocabulary pass asks the segmenter once per image, with every prompt of the set
(``POST /segment/prompts``: the image is encoded once), and the dry run counts photos, not
photo-by-target pairs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import pytest

from curation.open_vocab_fixtures import FakeSegmenter, cand, make_set
from curation.reprocess_fixtures import jpeg_bytes
from src.services.curation import open_vocab_run, reprocess_open_vocab
from src.services.curation.metrics import OP_OPEN_VOCAB_CALL_SECONDS
from src.services.detection import segmenter_latency
from src.services.detection.segmenter_http import SegmenterCallError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.detection.cascade_detect.candidate import RegionCandidate
    from src.services.detection.segmenter_http import SegmentPrompt


THREE = [
    {'prompt': 'cone', 'class_name': 'cone', 'min_score': 0.6, 'max_instances': 5, 'mask': False},
    {'prompt': 'cup', 'class_name': 'cup', 'mask': True},
    {'prompt': 'sign', 'class_name': 'sign', 'enabled': False},
    {'prompt': 'tree', 'class_name': 'tree', 'mask': False},
]


def _observed(outcome: str) -> float:
    return sum(b.get() for b in OP_OPEN_VOCAB_CALL_SECONDS.labels(outcome=outcome)._buckets)


@pytest.fixture(autouse=True)
def _fresh_latency() -> None:
    segmenter_latency.reset()


@pytest.mark.asyncio
async def test_every_enabled_target_goes_in_one_call_for_the_image() -> None:
    seg = FakeSegmenter()
    seg.by_prompt = {'cone': [cand()], 'tree': [cand((0.5, 0.5, 0.6, 0.6))]}
    ov = make_set(targets=THREE)

    plan = await open_vocab_run.plan_open_vocab_image(
        None, jpeg_bytes(), ov, ov.targets, segment=seg
    )

    [call] = seg.calls
    assert call['prompts'] == ['cone', 'cup', 'tree']  # the disabled target is not asked
    assert [(p.max_candidates, p.min_score) for p in call['specs']] == [
        (5, 0.6),
        (20, 0.5),
        (20, 0.5),
    ]
    assert call['return_masks'] is True  # one target wants a polygon; the others drop it
    assert [h.prompt for h in plan.selection.kept] == ['cone', 'tree']
    assert [t.prompt for t in plan.ran] == ['cone', 'cup', 'tree']


@pytest.mark.asyncio
async def test_no_polygons_are_asked_for_when_no_target_wants_a_mask() -> None:
    seg = FakeSegmenter()
    ov = make_set(targets=[THREE[0], THREE[3]])
    await open_vocab_run.plan_open_vocab_image(None, jpeg_bytes(), ov, ov.targets, segment=seg)
    assert [c['return_masks'] for c in seg.calls] == [False]


@pytest.mark.asyncio
async def test_a_pass_with_nothing_to_ask_makes_no_call() -> None:
    seg = FakeSegmenter()
    ov = make_set(targets=[THREE[2]])
    plan = await open_vocab_run.plan_open_vocab_image(
        None, jpeg_bytes(), ov, ov.targets, segment=seg
    )
    assert (seg.calls, plan.ran) == ([], ())


@pytest.mark.asyncio
async def test_a_failed_prompt_aborts_the_image_so_nothing_is_read_as_no_hit() -> None:
    """The segmenter answers one slot with an error: the call raises, the plan has no selection to
    write (a missing answer would delete that prompt's earlier detections), and the call is counted
    an error with no latency sample."""

    async def one_slot_failed(*_a: Any, **_k: Any) -> Any:
        raise SegmenterCallError("segmenter call failed: prompt 'cup': model failed")

    ov = make_set(targets=THREE)
    before = _observed('error')
    with pytest.raises(SegmenterCallError, match="'cup'"):
        await open_vocab_run.plan_open_vocab_image(
            None, jpeg_bytes(), ov, ov.targets, segment=one_slot_failed
        )
    assert _observed('error') == before + 1
    assert segmenter_latency.seconds_per_call(3) == segmenter_latency.expected_seconds(3)


@pytest.mark.asyncio
async def test_an_answer_that_misses_a_prompt_is_an_outage_not_a_miss() -> None:
    async def short(
        _jpeg: bytes, prompts: Sequence[SegmentPrompt], *, return_masks: bool
    ) -> list[list[RegionCandidate]]:
        return [[] for _ in prompts[:-1]]

    ov = make_set(targets=THREE)
    with pytest.raises(SegmenterCallError, match='answered'):
        await open_vocab_run.plan_open_vocab_image(
            None, jpeg_bytes(), ov, ov.targets, segment=short
        )


@pytest.mark.asyncio
async def test_the_call_is_timed_once_per_image_and_feeds_the_estimate() -> None:
    seg = FakeSegmenter()
    seg.default = [cand()]
    ov = make_set(targets=THREE)
    hits = _observed('hit')
    await open_vocab_run.plan_open_vocab_image(None, jpeg_bytes(), ov, ov.targets, segment=seg)
    assert _observed('hit') == hits + 1


class _Photo:
    def __init__(self, key: int) -> None:
        self.photo_key = key


@pytest.mark.asyncio
async def test_the_dry_run_estimates_one_call_per_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    ov = make_set(targets=THREE)

    async def active() -> Any:
        return ov, 1

    async def locked(_session: Any, _keys: Any) -> int:
        return 0

    class _Session:
        async def __aenter__(self) -> _Session:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(reprocess_open_vocab, 'active_set_for_run', active)
    monkeypatch.setattr(reprocess_open_vocab, 'first_segmenter_url', lambda: None)
    monkeypatch.setattr(reprocess_open_vocab, 'count_locked_on_photos', locked)
    monkeypatch.setattr(reprocess_open_vocab, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(reprocess_open_vocab, 'project_tx', lambda *_a: _Session())
    monkeypatch.setattr(reprocess_open_vocab, 'open_vocab_concurrency', lambda: 4)
    monkeypatch.setattr(reprocess_open_vocab, 'current_project_id', lambda: 1)

    photos = [_Photo(i) for i in range(600)]
    scope = await reprocess_open_vocab.plan_open_vocab_scope(cast('list[StoredPhoto]', photos), 0)

    assert scope.detail['enabled_targets'] == 3
    assert scope.detail['estimated_calls'] == 600  # photos, not photos x targets
    # one call carries all 3 prompts, no instance count known (1): 600 x (base + 3 x per prompt)
    seconds = segmenter_latency.expected_seconds(3) * 600
    assert scope.detail['estimated_minutes'] == math.ceil(seconds / 60)


@pytest.mark.asyncio
async def test_a_set_without_enabled_targets_estimates_no_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ov = make_set(targets=[THREE[2]])

    async def active() -> Any:
        return ov, 1

    monkeypatch.setattr(reprocess_open_vocab, 'active_set_for_run', active)
    monkeypatch.setattr(reprocess_open_vocab, 'first_segmenter_url', lambda: None)
    scope = await reprocess_open_vocab.plan_open_vocab_scope([], 0)
    assert scope.detail['estimated_calls'] == 0
