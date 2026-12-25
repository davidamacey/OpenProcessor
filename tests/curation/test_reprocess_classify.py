"""The ``classify`` reprocess scope (plan 34 card J5): the stored boxes of the photos still waiting go to the
classifier by their key, each answer is written as the classifier's opinion and the item is folded again.

Offline: the database layer and the engine call are faked, so what is proved is the scope's own rules. The item
statement is ``tests/db/test_rerun_reads_site_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from curation.ingest_fakes import FakeClassRegistry, _FakeClassEntry
from src.core.exceptions import EngineUnavailableError
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.staged_analysis import LEDGER_KIND
from src.services.curation import ingest_classify_items, ingest_classify_write, reprocess_classify
from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure
from src.services.curation.reprocess_models import ReprocessRequest, ReprocessScopeResult


SPEC = wire.CropClassifySpec('cls', 224, 32, 'center_crop_antialias', 1)
BOX_A, BOX_B = (0.1, 0.1, 0.4, 0.4), (0.5, 0.5, 0.9, 0.9)


def _photos(*keys: int) -> list[Any]:
    return [SimpleNamespace(photo_key=k, image_id=f'i{k}', storage_key=f'k/{k}') for k in keys]


class World:
    """The record and the engine the scope talks to."""

    def __init__(self) -> None:
        self.boxes: list[dict[int, list[tuple[int, tuple[float, ...]]]]] = []
        self.sent: list[tuple[wire.EnginePlan, np.ndarray]] = []
        self.answer: list[tuple[int, float] | None] = [(0, 0.9), (1, 0.7)]
        self.failure: EngineFailure | None = None
        self.opinions: list[dict[str, Any]] = []
        self.folded: list[int] = []
        self.deleted: list[int] = []
        self.held: set[int] = set()
        self.ledger: list[tuple[int, str, str]] = []

    def item_boxes(self, *reads: dict[int, list[tuple[int, tuple[float, ...]]]]) -> None:
        """What each read of the items answers, the last one for every later read."""
        self.boxes = list(reads)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield None

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    async def waiting(_scope: str, photos: Any) -> list[Any]:
        return list(photos)

    async def items(_session: Any, keys: Any) -> dict[int, list[tuple[int, tuple[float, ...]]]]:
        read = w.boxes.pop(0) if len(w.boxes) > 1 else w.boxes[0]
        return {k: v for k, v in read.items() if k in keys}

    async def locked(_session: Any, keys: Any) -> list[int]:
        return sorted(keys)

    async def still(_session: Any, _project: Any, _kind: str, keys: Any) -> set[int]:
        return set(keys)

    async def analyser(_session: Any, **_kw: Any) -> int:
        return 5

    async def context(_session: Any, _project: Any) -> Any:
        return None

    async def apply(
        _session: Any, _project: Any, *, results: Any = (), item_keys: Any, context: Any
    ) -> None:
        for write in results:
            assert write.table == 'class_opinions'
            w.opinions += write.rows
        w.folded += list(item_keys)

    async def photo_keys_of(_session: Any, _keys: Any) -> list[int]:
        return [7]

    async def items_of(_session: Any, _photos: Any) -> list[int]:
        return [11, 12]

    async def lock(_session: Any, keys: Any) -> list[int]:
        return sorted(keys)

    async def held_out(_session: Any, keys: Any) -> set[int]:
        return w.held & set(keys)

    async def delete(_session: Any, keys: Any) -> dict[int, int]:
        w.deleted += sorted(keys)
        return dict.fromkeys(keys, 7)

    async def ledger(_session: Any, _project: Any, entries: Any) -> None:
        w.ledger += [(e.photo_key, e.kind, e.state) for e in entries]

    async def file_of(key: str) -> PhotoFile:
        return PhotoFile(key, ContentRef.of_bytes(key.encode()))

    async def call(
        _pool: Any, _file: Any, plan: wire.EnginePlan, boxes: np.ndarray, **_kw: Any
    ) -> Any:
        w.sent.append((plan, boxes))
        if w.failure is not None:
            return w.failure
        outputs = {
            engine_out.CROP_CLASS_IDS: np.array([[a[0] if a else 0] for a in w.answer], np.int32),
            engine_out.CROP_CLASS_SCORES: np.array(
                [[a[1] if a else 0] for a in w.answer], np.float32
            ),
            engine_out.CROP_CLASSIFIED: np.array([a is not None for a in w.answer]),
        }
        return SimpleNamespace(outputs=outputs)

    async def spec(**_kw: Any) -> wire.CropClassifySpec:
        return SPEC

    async def ready(_service: Any) -> None:
        return None

    for name, fake in {
        'async_session_factory': lambda: Session,
        'project_tx': tx,
        'current_project_id': lambda: uuid.UUID(int=1),
        'waiting_photos': waiting,
        'items_to_classify': items,
        'lock_photos': locked,
        'waiting_among': still,
        'get_or_create_analyser': analyser,
        'fold_context': context,
        'record_ledger': ledger,
        'photo_file_for_key': file_of,
        'call_engine': call,
        'classify_spec': spec,
        'require_ready_engine': ready,
    }.items():
        monkeypatch.setattr(reprocess_classify, name, fake)
    for name, fake in {
        'apply': apply,
        'photo_keys_of_items': photo_keys_of,
        'item_keys_of_photos': items_of,
        'lock_items': lock,
        'held_out_among': held_out,
        'delete_classifier_opinions': delete,
    }.items():
        monkeypatch.setattr(ingest_classify_write, name, fake)
    monkeypatch.setattr(
        ingest_classify_items, 'get_class_names', lambda _m: {0: 'Widget', 1: 'sports car'}
    )
    return w


def _service() -> Any:
    registry = FakeClassRegistry([_FakeClassEntry(1, 'widget')])
    return SimpleNamespace(registry=registry, frame_engine=object(), ensured_classes={})


async def _run(*keys: int) -> ReprocessScopeResult:
    res = ReprocessScopeResult(scope='classify', selected=len(keys))
    await reprocess_classify.classify_chunk(_service(), _photos(*keys), res)
    return res


def test_classify_is_a_scope_whose_ledger_kind_is_the_classifiers() -> None:
    assert LEDGER_KIND['classify'] == 'classifier'
    request = ReprocessRequest.model_validate(
        {'targets': {'filter': {'analysis_skipped': ['classify']}}, 'scopes': ['classify']}
    )
    assert request.scopes == ['classify']


@pytest.mark.asyncio
async def test_the_stored_boxes_are_classified_and_the_answers_are_opinions(world: World) -> None:
    world.item_boxes({7: [(11, BOX_A), (12, BOX_B)]})
    res = await _run(7)

    [(plan, boxes)] = world.sent
    assert plan.branches == ('classify_crops',)
    assert plan.crop_classify == SPEC
    assert boxes.tolist() == [list(BOX_A), list(BOX_B)]
    wire.parse_plan(plan.to_json(), has_boxes=True)
    assert [
        (r['item_key'], r['source'], r['class_name'], r['raw_class']) for r in world.opinions
    ] == [
        (11, 'classifier', 'widget', 'Widget'),
        (12, 'classifier', None, 'sports car'),
    ]
    assert world.folded == [11, 12]
    assert world.ledger == [(7, 'classifier', 'done')]
    assert (res.queued, res.failed) == (1, 0)


@pytest.mark.asyncio
async def test_a_second_run_that_does_not_send_a_box_removes_its_old_answer(world: World) -> None:
    world.item_boxes({7: [(11, BOX_A), (12, BOX_B)]})
    world.answer = [(0, 0.9), None]
    res = await _run(7)
    assert world.deleted == [11, 12]
    assert [r['item_key'] for r in world.opinions] == [11]
    assert world.folded == [11, 12]
    assert world.ledger == [(7, 'classifier', 'done')]
    assert res.detail['classified'] == 1


@pytest.mark.asyncio
async def test_a_frozen_holdout_item_gets_no_answer_from_a_run(world: World) -> None:
    world.item_boxes({7: [(11, BOX_A), (12, BOX_B)]})
    world.held = {11}
    res = await _run(7)
    assert world.deleted == [12]
    assert [r['item_key'] for r in world.opinions] == [12]
    assert world.folded == [12]
    assert res.detail['classified'] == 1


@pytest.mark.asyncio
async def test_a_photo_with_no_box_is_done_without_an_engine_call(world: World) -> None:
    world.item_boxes({})
    res = await _run(7)
    assert world.sent == []
    assert world.opinions == []
    assert world.ledger == [(7, 'classifier', 'done')]
    assert res.queued == 1


@pytest.mark.asyncio
async def test_a_photo_whose_boxes_changed_during_the_call_is_left_waiting(world: World) -> None:
    world.item_boxes({7: [(11, BOX_A), (12, BOX_B)]}, {7: [(11, BOX_A)]})
    res = await _run(7)
    assert world.opinions == []
    assert world.ledger == []
    assert (res.queued, res.detail['changed']) == (0, 1)


@pytest.mark.asyncio
async def test_a_photo_the_engine_cannot_read_stays_waiting_for_the_next_run(world: World) -> None:
    world.item_boxes({7: [(11, BOX_A)]})
    world.failure = EngineFailure('decode_failed', 'bad file')
    res = await _run(7)
    assert world.ledger == []
    assert world.opinions == []
    assert (res.queued, res.failed) == (0, 1)


@pytest.mark.asyncio
async def test_an_engine_that_is_down_writes_nothing_and_raises(world: World) -> None:
    world.item_boxes({7: [(11, BOX_A)]})
    world.failure = EngineFailure(CALL_FAILED, 'down')
    with pytest.raises(EngineUnavailableError):
        await _run(7)
    assert world.ledger == []
