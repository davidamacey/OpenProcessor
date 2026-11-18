"""Tests for ``src.services.curation.probe_predictions.run_probe_inference``.

No real model or OpenSearch cluster — ``_build_predictor`` is monkeypatched
to a canned predict function (the heavy ultralytics/onnxruntime imports
never run in these tests) and OpenSearch is a small in-memory fake that
genuinely applies the ``must_not: test_holdout`` filter from the query body
it receives, so ``test_probe_skips_test_holdout_crops`` is a real guard on
the query construction, not just a trusted assertion.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, cast

import pytest
from _class_registry_fake import InMemoryRegistry, use_registry
from PIL import Image

from curation.open_vocab_fixtures import install_cutting_engine


# =============================================================================
# Fake OpenSearch — scroll + update, with a real must_not:test_holdout filter
# =============================================================================


class _FakeOpenSearch:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs
        self.updates: list[dict[str, Any]] = []
        self.search_bodies: list[dict[str, Any]] = []
        self._scroll_done = False

    def _matches(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        must_not = (body.get('query') or {}).get('bool', {}).get('must_not', [])
        excludes_holdout = any(
            clause.get('term', {}).get('test_holdout') is True for clause in must_not
        )
        docs = self._docs
        if excludes_holdout:
            docs = [d for d in docs if not d.get('test_holdout')]
        return docs

    async def search(self, index: str, body: dict[str, Any], scroll: str | None = None) -> dict:
        self.search_bodies.append(body)
        docs = self._matches(body)
        hits = [{'_id': d['crop_id'], '_source': d} for d in docs]
        return {'_scroll_id': 'scroll-1', 'hits': {'hits': hits}}

    async def scroll(self, scroll_id: str, scroll: str) -> dict:
        # First page already returned everything in these small tests —
        # the second scroll call always signals "no more hits" to end the loop.
        return {'_scroll_id': scroll_id, 'hits': {'hits': []}}

    async def clear_scroll(self, scroll_id: str) -> None:
        return None

    async def update(self, index: str, id: str, body: dict[str, Any]) -> None:
        self.updates.append({'index': index, 'id': id, 'doc': body['doc']})

    async def bulk(self, *, body: list[dict[str, Any]], refresh: bool | str = False) -> dict:
        self.bulk_calls = getattr(self, 'bulk_calls', 0) + 1
        for action, doc in zip(body[0::2], body[1::2], strict=True):
            meta = action['update']
            self.updates.append({'index': meta['_index'], 'id': meta['_id'], 'doc': doc['doc']})
        return {'errors': False, 'items': [{'update': {'status': 200}}] * (len(body) // 2)}


# =============================================================================
# Fixtures
# =============================================================================


IMAGE_ID = 'ab' * 16


@pytest.fixture
def tiny_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any) -> Path:
    """A 64 x 64 photo under the source root; the fake engine cuts crops of it into a store."""
    install_cutting_engine(tmp_path, monkeypatch)
    buf = io.BytesIO()
    Image.new('RGB', (64, 64), (10, 20, 30)).save(buf, format='JPEG')
    return Path(photo_front.put('frame.jpg', buf.getvalue()))


class _Canned:
    """The probe's predict function: records the picture it was handed."""

    input_size = 32

    def __init__(self, prediction: tuple[str | None, float, float, float]) -> None:
        self.prediction = prediction
        self.crops: list[Image.Image] = []

    def __call__(self, crop: Image.Image) -> tuple[str | None, float, float, float]:
        self.crops.append(crop)
        return self.prediction


def _install_canned_predictor(
    monkeypatch: pytest.MonkeyPatch, prediction: tuple[str | None, float, float, float]
) -> _Canned:
    """Monkeypatch ``_build_predictor`` so ``run_probe_inference`` never
    touches ultralytics/onnxruntime or a real checkpoint file."""
    from src.services.curation import probe_predictions as pp

    canned = _Canned(prediction)

    def fake_build_predictor(model_path: Path, architecture: str):
        return canned, 'canned-v1'

    monkeypatch.setattr(pp, '_build_predictor', fake_build_predictor)
    return canned


# =============================================================================
# test_probe_writes_its_fields_and_clears_the_dismissal
# =============================================================================


@pytest.mark.asyncio
async def test_probe_writes_its_fields_and_clears_the_dismissal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.81, 1.23, 0.44))
    monkeypatch.setattr(
        pp,
        '_resolve_image',
        lambda image_path, *, config: tiny_image,
    )

    docs = [
        {
            'crop_id': 'crop-1',
            'image_id': IMAGE_ID,
            'image_path': 'whatever.jpg',
            'bbox_norm': [0.0, 0.0, 1.0, 1.0],
            'class_name': 'suv',  # stored label differs from the canned prediction -> disagreement
        }
    ]
    fake_os = _FakeOpenSearch(docs)

    processed = await pp.run_probe_inference(
        tmp_path / 'fake_checkpoint.onnx',
        fake_os,  # type: ignore[arg-type]
        model_version=None,
        architecture='yolov5_objectness',
    )

    assert processed == 1
    assert len(fake_os.updates) == 1
    doc = fake_os.updates[0]['doc']
    assert set(doc) == {
        'probe_pred_class',
        'probe_pred_class_id',
        'probe_pred_confidence',
        'probe_pred_entropy',
        'probe_pred_margin',
        'probe_disagreement',
        'probe_model_version',
        'probe_scored_at',
        # a new run is a new opinion: the dismissal lapses (set to None, not left stale)
        'probe_dismissed_at',
        'probe_dismissed_class',
        'probe_dismissed_model_version',
    }
    assert doc['probe_dismissed_at'] is None
    assert doc['probe_dismissed_class'] is None
    assert doc['probe_dismissed_model_version'] is None
    assert doc['probe_pred_class'] == 'sedan'
    assert doc['probe_pred_confidence'] == pytest.approx(0.81)
    assert doc['probe_pred_entropy'] == pytest.approx(1.23)
    assert doc['probe_pred_margin'] == pytest.approx(0.44)
    assert doc['probe_disagreement'] is True  # 'sedan' (predicted) != 'suv' (stored)
    assert doc['probe_model_version'] == 'canned-v1'
    assert isinstance(doc['probe_scored_at'], str)
    assert doc['probe_scored_at']


@pytest.mark.asyncio
async def test_probe_writes_one_bulk_call_per_page_not_per_item(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    """Probe scoring must issue one bulk() per scroll page, not one
    update() per crop -- these fakes' single search() call returns every
    doc as one page, so N crops should still cost exactly 1 bulk call."""
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.81, 1.23, 0.44))
    monkeypatch.setattr(
        pp,
        '_resolve_image',
        lambda image_path, *, config: tiny_image,
    )

    docs = [
        {
            'crop_id': f'crop-{i}',
            'image_id': IMAGE_ID,
            'image_path': 'whatever.jpg',
            'bbox_norm': [0.0, 0.0, 1.0, 1.0],
            'class_name': 'suv',
        }
        for i in range(5)
    ]
    fake_os = _FakeOpenSearch(docs)

    processed = await pp.run_probe_inference(
        tmp_path / 'fake_checkpoint.onnx',
        fake_os,  # type: ignore[arg-type]
        model_version=None,
        architecture='yolov5_objectness',
    )

    assert processed == 5
    assert len(fake_os.updates) == 5
    assert fake_os.bulk_calls == 1
    # sort: ['_doc'] on the scroll body (hygiene, no relevance needed).
    assert fake_os.search_bodies[0]['sort'] == ['_doc']


@pytest.mark.asyncio
async def test_probe_agreement_is_false_when_prediction_matches_stored_label(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('suv', 0.9, 0.1, 0.7))
    monkeypatch.setattr(
        pp,
        '_resolve_image',
        lambda image_path, *, config: tiny_image,
    )
    docs = [
        {
            'crop_id': 'crop-1',
            'image_id': IMAGE_ID,
            'image_path': 'whatever.jpg',
            'bbox_norm': [0.0, 0.0, 1.0, 1.0],
            'class_name': 'suv',
        }
    ]
    fake_os = _FakeOpenSearch(docs)
    await pp.run_probe_inference(tmp_path / 'fake.onnx', fake_os, architecture='yolov5_objectness')  # type: ignore[arg-type]
    assert fake_os.updates[0]['doc']['probe_disagreement'] is False


# =============================================================================
# test_probe_skips_test_holdout_crops
# =============================================================================


@pytest.mark.asyncio
async def test_probe_skips_test_holdout_crops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    """The scroll query must exclude ``test_holdout=true`` crops — a real
    regression guard: the fake OpenSearch only applies the exclusion if the
    query body actually carries the ``must_not: {term: {test_holdout:
    true}}`` clause, so this fails if a future refactor drops it."""
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.5, 0.5, 0.2))
    monkeypatch.setattr(
        pp,
        '_resolve_image',
        lambda image_path, *, config: tiny_image,
    )
    docs = [
        {
            'crop_id': 'holdout-crop',
            'image_id': IMAGE_ID,
            'image_path': 'a.jpg',
            'bbox_norm': [0.0, 0.0, 1.0, 1.0],
            'class_name': 'suv',
            'test_holdout': True,
        },
        {
            'crop_id': 'normal-crop',
            'image_id': IMAGE_ID,
            'image_path': 'b.jpg',
            'bbox_norm': [0.0, 0.0, 1.0, 1.0],
            'class_name': 'suv',
            'test_holdout': False,
        },
    ]
    fake_os = _FakeOpenSearch(docs)

    processed = await pp.run_probe_inference(
        tmp_path / 'fake.onnx', cast('Any', fake_os), architecture='yolov5_objectness'
    )

    assert processed == 1
    updated_ids = {u['id'] for u in fake_os.updates}
    assert updated_ids == {'normal-crop'}

    # Belt-and-suspenders: the query itself must have asked OpenSearch to
    # exclude test_holdout, not just have gotten lucky with the fake's data.
    body = fake_os.search_bodies[0]
    must_not = body['query']['bool']['must_not']
    assert {'term': {'test_holdout': True}} in must_not


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


@pytest.mark.asyncio
async def test_probe_writes_the_registry_id_of_its_prediction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.81, 1.23, 0.44))
    monkeypatch.setattr(pp, '_resolve_image', lambda image_path, *, config: tiny_image)
    docs = [
        {
            'crop_id': 'c',
            'image_id': IMAGE_ID,
            'image_path': 'x.jpg',
            'bbox_norm': [0, 0, 1, 1],
            'class_name': 'suv',
        }
    ]
    fake_os = _FakeOpenSearch(docs)
    await pp.run_probe_inference(
        tmp_path / 'f.onnx',
        fake_os,  # type: ignore[arg-type]
        architecture='yolov5_objectness',
        class_ids={'sedan': 12},
    )
    assert fake_os.updates[0]['doc']['probe_pred_class_id'] == 12

    fake_os = _FakeOpenSearch(docs)
    await pp.run_probe_inference(
        tmp_path / 'f.onnx',
        fake_os,  # type: ignore[arg-type]
        architecture='yolov5_objectness',
        class_ids={},
    )
    assert fake_os.updates[0]['doc']['probe_pred_class_id'] is None


def test_raw_preds_accepts_arbitrary_attributes() -> None:
    """Live failure (deployed ultralytics 8.4.161 vs host venv 8.3.253):
    ``POST /probe/run`` raised ``'_RawPreds' object has no attribute
    'save_dir' and no __dict__ for setting new attributes`` --
    ``BasePredictor.stream_inference`` sets bookkeeping attributes (e.g.
    ``save_dir``, not just ``speed``) on each result object post-postprocess,
    and the set it sets has grown across ultralytics releases.
    ``_RawPreds`` must accept attribute assignment for names it never
    anticipated, not just the ones this module already knows about."""
    import torch

    from src.services.curation.probe_models import _RawPreds

    preds = _RawPreds(torch.zeros((9, 1)))
    preds.speed = {'preprocess': 0.1}
    # setattr/getattr, not a static `.save_dir =` -- this attribute is
    # deliberately not declared anywhere on the class; the point of the
    # fix is that assigning an *unanticipated* name still works at
    # runtime (a real attribute-defined check would defeat the test).
    setattr(preds, 'save_dir', '/tmp/whatever')  # noqa: B010
    assert getattr(preds, 'save_dir') == '/tmp/whatever'  # noqa: B009
    assert preds.tensor.shape == (9, 1)


# =============================================================================
# The event loop stays responsive while the probe runs
# =============================================================================


@pytest.mark.asyncio
async def test_probe_inference_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    """The probe runs inside an API worker; blocking inference starves that
    worker's other requests and its job heartbeat."""
    import asyncio
    import time

    from src.services.curation import probe_predictions as pp

    def slow_predict(_crop: Any) -> tuple[str, float, float, float]:
        time.sleep(0.05)
        return ('sedan', 0.8, 1.0, 0.4)

    def build_predictor(_model_path: Path, _architecture: str) -> tuple[Any, str]:
        return slow_predict, 'v'

    def resolve_image(_image_path: str, *, config: Any) -> Path:
        return tiny_image

    monkeypatch.setattr(pp, '_build_predictor', build_predictor)
    monkeypatch.setattr(pp, '_resolve_image', resolve_image)
    docs = [
        {
            'crop_id': f'c{i}',
            'image_id': IMAGE_ID,
            'image_path': 'x.jpg',
            'bbox_norm': [0.0, 0.0, 1.0, 1.0],
        }
        for i in range(5)
    ]

    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(0.01)
            ticks += 1

    tick_task = asyncio.create_task(ticker())
    await pp.run_probe_inference(
        tmp_path / 'ckpt.pt',
        _FakeOpenSearch(docs),  # type: ignore[arg-type]
        model_version=None,
        architecture='yolo11',
    )
    done.set()
    await tick_task

    # 5 x 50 ms of inference: a free loop ticks ~20 times at 10 ms.
    assert ticks >= 10


@pytest.mark.asyncio
async def test_disagreement_is_null_for_a_class_the_probe_cannot_predict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    """A probe trained on a class subset has no opinion on other classes, so
    their items must not flood the disagreement queue."""
    from src.services.curation import probe_predictions as pp

    def predict(_crop: Any) -> tuple[str, float, float, float]:
        return ('sedan', 0.8, 0.5, 0.6)

    predict.class_names = ('sedan', 'suv')  # type: ignore[attr-defined]

    def build_predictor(_model_path: Path, _architecture: str) -> tuple[Any, str]:
        return predict, 'v'

    def resolve_image(_image_path: str, *, config: Any) -> Path:
        return tiny_image

    monkeypatch.setattr(pp, '_build_predictor', build_predictor)
    monkeypatch.setattr(pp, '_resolve_image', resolve_image)
    docs = [
        {
            'crop_id': 'in',
            'image_id': IMAGE_ID,
            'image_path': 'x.jpg',
            'bbox_norm': [0, 0, 1, 1],
            'class_name': 'suv',
        },
        {
            'crop_id': 'out',
            'image_id': IMAGE_ID,
            'image_path': 'x.jpg',
            'bbox_norm': [0, 0, 1, 1],
            'class_name': 'bus',
        },
    ]
    fake_os = _FakeOpenSearch(docs)

    await pp.run_probe_inference(
        tmp_path / 'ckpt.pt',
        fake_os,  # type: ignore[arg-type]
        model_version=None,
        architecture='yolo11',
    )

    by_id = {u['id']: u['doc'] for u in fake_os.updates}
    assert by_id['in']['probe_disagreement'] is True
    assert by_id['out']['probe_disagreement'] is None


@pytest.mark.asyncio
async def test_probe_pred_class_id_is_the_registry_id_not_the_model_dense_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    """End-to-end (default ``class_ids=None`` path): for the yolo11/yolo26
    predictor family, ``probe_pred_class_id`` must be the *registry*
    class_id resolved by name -- never the model's own dense output index
    -- even when the registry has gaps (deprecated classes keep their old
    id, so ids are non-contiguous)."""
    from src.config import get_curation_config
    from src.services.curation import probe_predictions as pp

    registry = InMemoryRegistry()
    registry.seed_rows(
        [
            {'class_id': 0, 'class_name': 'sedan'},
            {'class_id': 1, 'class_name': 'suv'},
            # gap at 2 (deprecated/removed) -- registry ids are append-only and never renumbered.
            {'class_id': 3, 'class_name': 'motorcycle'},
            {'class_id': 7, 'class_name': 'truck'},
        ]
    )
    use_registry(registry)

    def predict(_crop: Any) -> tuple[str, float, float, float]:
        # The model's own dense output index for 'truck' would be 3 (its
        # 4th of 4 classes) -- nothing like its registry id of 7.
        return ('truck', 0.9, 0.2, 0.7)

    predict.class_names = ('sedan', 'suv', 'motorcycle', 'truck')  # type: ignore[attr-defined]

    def build_predictor(_model_path: Path, _architecture: str) -> tuple[Any, str]:
        return predict, 'v'

    def resolve_image(_image_path: str, *, config: Any) -> Path:
        return tiny_image

    monkeypatch.setattr(pp, '_build_predictor', build_predictor)
    monkeypatch.setattr(pp, '_resolve_image', resolve_image)
    docs = [
        {
            'crop_id': 'c1',
            'image_id': IMAGE_ID,
            'image_path': 'x.jpg',
            'bbox_norm': [0, 0, 1, 1],
            'class_name': 'truck',
        }
    ]
    fake_os = _FakeOpenSearch(docs)

    await pp.run_probe_inference(
        tmp_path / 'ckpt.pt',
        fake_os,  # type: ignore[arg-type]
        config=get_curation_config(),
        model_version=None,
        architecture='yolo11',
    )

    [update] = fake_os.updates
    assert update['doc']['probe_pred_class'] == 'truck'
    assert update['doc']['probe_pred_class_id'] == 7  # registry id, not dense index 3


def _docs(n: int, *, image_id: str = IMAGE_ID, **over: Any) -> list[dict[str, Any]]:
    return [
        {
            'crop_id': f'crop-{image_id[:2]}-{i}',
            'image_id': image_id,
            'image_path': 'x.jpg',
            'bbox_norm': [0.0, 0.0, 0.5 + i / 10, 1.0],
            'class_name': 'suv',
            **over,
        }
        for i in range(n)
    ]


@pytest.mark.asyncio
async def test_the_crops_of_one_photo_are_one_engine_call_cut_at_the_probe_input_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import derived_files, probe_predictions as pp

    canned = _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    monkeypatch.setattr(pp, '_resolve_image', lambda image_path, *, config: tiny_image)
    fake_os = _FakeOpenSearch(_docs(3))

    processed = await pp.run_probe_inference(
        tmp_path / 'f.onnx',
        fake_os,  # type: ignore[arg-type]
        architecture='yolov5_objectness',
    )

    assert processed == 3
    [call] = derived_files.call_engine.calls  # type: ignore[attr-defined]
    assert [c.max_side for c in call['derived'].cuts] == [32, 32, 32]
    assert [c.box[2] for c in call['derived'].cuts] == [0.5, 0.6, 0.7]
    assert call['photo'].key.startswith('source/')
    # the predictor got the engine's cut: the long side held to its input size, never enlarged
    assert [crop.size for crop in canned.crops] == [(16, 32), (19, 32), (22, 32)]


@pytest.mark.asyncio
async def test_two_photos_are_two_engine_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import derived_files, probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    monkeypatch.setattr(pp, '_resolve_image', lambda image_path, *, config: tiny_image)
    fake_os = _FakeOpenSearch(_docs(2) + _docs(1, image_id='cd' * 16))

    processed = await pp.run_probe_inference(
        tmp_path / 'f.onnx',
        fake_os,  # type: ignore[arg-type]
        architecture='yolov5_objectness',
    )

    assert processed == 3
    calls = derived_files.call_engine.calls  # type: ignore[attr-defined]
    assert sorted(len(c['derived'].cuts) for c in calls) == [1, 2]


@pytest.mark.asyncio
async def test_an_item_without_an_image_id_or_a_photo_that_is_gone_is_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    gone = tiny_image.with_name('gone.jpg')
    monkeypatch.setattr(
        pp,
        '_resolve_image',
        lambda image_path, *, config: tiny_image if image_path == 'x.jpg' else gone,
    )
    no_id = {**_docs(1)[0], 'crop_id': 'no-id'}
    del no_id['image_id']
    missing = {**_docs(1, image_id='cd' * 16)[0], 'image_path': 'gone.jpg'}
    fake_os = _FakeOpenSearch([no_id, missing, *_docs(1)])

    processed = await pp.run_probe_inference(
        tmp_path / 'f.onnx',
        fake_os,  # type: ignore[arg-type]
        architecture='yolov5_objectness',
    )

    assert processed == 1
    assert {u['id'] for u in fake_os.updates} == {_docs(1)[0]['crop_id']}


@pytest.mark.asyncio
async def test_a_busy_engine_stops_the_run_and_writes_nothing_for_that_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import derived_files, probe_predictions as pp
    from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure

    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    monkeypatch.setattr(pp, '_resolve_image', lambda image_path, *, config: tiny_image)
    derived_files.call_engine.failure = EngineFailure(CALL_FAILED, 'busy')  # type: ignore[attr-defined]
    fake_os = _FakeOpenSearch(_docs(2))

    with pytest.raises(derived_files.DerivedBusyError):
        await pp.run_probe_inference(
            tmp_path / 'f.onnx',
            fake_os,  # type: ignore[arg-type]
            architecture='yolov5_objectness',
        )

    assert fake_os.updates == []


@pytest.mark.asyncio
async def test_the_scroll_asks_for_the_image_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_image: Path
) -> None:
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    fake_os = _FakeOpenSearch([])

    await pp.run_probe_inference(
        tmp_path / 'f.onnx',
        fake_os,  # type: ignore[arg-type]
        architecture='yolov5_objectness',
    )

    assert 'image_id' in fake_os.search_bodies[0]['_source']
