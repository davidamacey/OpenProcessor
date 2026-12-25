"""Tests for ``src.services.curation.probe_predictions.run_probe_inference``.

No real model, no database: ``_build_predictor`` is monkeypatched to a canned predict function (the
heavy ultralytics/onnxruntime imports never run) and the record is a small fake of the three seams the
probe uses (the candidate page read, the analyser and ``upsert_results``), so what is asserted is what
the probe asks the record for and what it writes.
"""

from __future__ import annotations

import io
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from _class_registry_fake import InMemoryRegistry, use_registry
from PIL import Image

from curation.derived_fakes import FakeDerivedEngine
from curation.open_vocab_fixtures import install_cutting_engine
from src.db.repos.score_reads import ProbeCandidate


if TYPE_CHECKING:
    from types import ModuleType


PROJECT = uuid.UUID(int=3)


class _Record:
    """The probe's three seams: the paged candidate read, the analyser and the result upsert."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, candidates: list[ProbeCandidate]) -> None:
        self.candidates = candidates
        self.pages: list[dict[str, Any]] = []
        self.analysers: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self.upserts: list[Any] = []

        async def page(_session: Any, _project: Any, *, after: int, limit: int, skip_analyser: Any):
            self.pages.append({'after': after, 'limit': limit, 'skip': skip_analyser})
            return [c for c in self.candidates if c.item_key > after][:limit]

        async def analyser(_session: Any, **kw: Any) -> int:
            self.analysers.append(kw)
            return 5

        async def upsert(_session: Any, _project: Any, writes: Any) -> int:
            self.upserts.append(writes)
            for write in writes:
                assert write.table == 'probe_predictions'
                self.rows.extend(write.rows)
            return 0

        monkeypatch.setattr('src.db.repos.score_reads.probe_candidates', page)
        monkeypatch.setattr('src.db.repos.analysers.get_or_create_analyser', analyser)
        monkeypatch.setattr('src.db.repos.results.upsert_results', upsert)

    @asynccontextmanager
    async def session(self):
        yield object()

    def by_item(self) -> dict[int, dict[str, Any]]:
        return {r['item_key']: r for r in self.rows}


IMAGE_ID = 'ab' * 16
# The key ``photo_front`` gives ``frame.jpg`` (``tiny_image``): the engine reads the photo by it.
FRAME_KEY = 'source/source_root/frame.jpg'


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


class _Predict:
    """A predictor that names the classes it was trained on (the run reads ``class_names`` off it)."""

    def __init__(
        self, answer: tuple[str, float, float, float], class_names: tuple[str, ...]
    ) -> None:
        self.answer = answer
        self.class_names = class_names

    def __call__(self, _crop: Any) -> tuple[str, float, float, float]:
        return self.answer


def _fake_engine(derived_files: ModuleType) -> FakeDerivedEngine:
    engine = derived_files.call_engine
    assert isinstance(engine, FakeDerivedEngine)
    return engine


def _items(
    n: int, *, image_id: str = IMAGE_ID, first_key: int = 1, **over: Any
) -> list[ProbeCandidate]:
    return [
        ProbeCandidate(
            **{
                'item_key': first_key + i,
                'crop_id': f'crop-{image_id[:2]}-{i}',
                'image_id': image_id,
                'storage_key': FRAME_KEY,
                'bbox': (0.0, 0.0, 0.5 + i / 10, 1.0),
                'class_name': 'suv',
                **over,
            }
        )
        for i in range(n)
    ]


def _install_canned_predictor(
    monkeypatch: pytest.MonkeyPatch, prediction: tuple[str | None, float, float, float]
) -> _Canned:
    """Monkeypatch ``_build_predictor`` so ``run_probe_inference`` never
    touches ultralytics/onnxruntime or a real checkpoint file."""
    from src.services.curation import probe_predictions as pp

    canned = _Canned(prediction)
    monkeypatch.setattr(pp, '_build_predictor', lambda _path, _arch: (canned, 'canned-v1'))
    return canned


def _photo_is(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    from src.services.curation import probe_predictions as pp

    monkeypatch.setattr(pp, '_resolve_image', lambda _storage_key: str(path))


async def _run(record: _Record, **kw: Any) -> int:
    from src.services.curation import probe_predictions as pp

    return await pp.run_probe_inference(
        Path('fake.onnx'), record.session, PROJECT, architecture='yolov5_objectness', **kw
    )


@pytest.mark.asyncio
async def test_the_probe_writes_one_result_row_per_item_under_its_analyser(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    _install_canned_predictor(monkeypatch, ('sedan', 0.81, 1.23, 0.44))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(1))

    assert await _run(record) == 1

    assert record.analysers == [
        {
            'kind': 'probe',
            'name': 'probe',
            'version': 'canned-v1',
            'params': {'architecture': 'yolov5_objectness'},
        }
    ]
    row = record.by_item()[1]
    assert set(row) == {
        'item_key', 'analyser_id', 'class_name', 'class_id_hint', 'confidence', 'entropy', 'margin',
        'scored_at',
    }  # fmt: skip
    assert row['analyser_id'] == 5
    assert row['class_name'] == 'sedan'
    assert row['confidence'] == pytest.approx(0.81)
    assert row['entropy'] == pytest.approx(1.23)
    assert row['margin'] == pytest.approx(0.44)


@pytest.mark.asyncio
async def test_the_probe_never_writes_a_dismissal_or_a_claim(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    """ "Keep my label" is a person's claim: a run writes result rows only, so nothing of it is
    cleared (the tab lapses it by comparing the class)."""
    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(2))

    await _run(record)

    assert {w.table for writes in record.upserts for w in writes} == {'probe_predictions'}


@pytest.mark.asyncio
async def test_a_page_is_one_upsert_call_not_one_per_item(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    _install_canned_predictor(monkeypatch, ('sedan', 0.81, 1.23, 0.44))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(5))

    assert await _run(record) == 5

    assert len(record.upserts) == 1
    assert len(record.rows) == 5


@pytest.mark.asyncio
async def test_the_pages_walk_the_item_keys_and_a_resume_asks_for_the_unanswered_items(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(5))

    assert await _run(record, page_size=2, resume=True) == 5

    assert [(p['after'], p['limit'], p['skip']) for p in record.pages] == [
        (0, 2, 5), (2, 2, 5), (4, 2, 5), (5, 2, 5),
    ]  # fmt: skip
    assert len(record.upserts) == 3


@pytest.mark.asyncio
async def test_a_run_without_resume_rescored_every_item(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(1))

    await _run(record)

    assert record.pages[0]['skip'] is None


@pytest.mark.asyncio
async def test_max_crops_caps_the_items_scored(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(5))

    assert await _run(record, max_crops=3, page_size=2) == 3
    assert sorted(record.by_item()) == [1, 2, 3]


@pytest.mark.asyncio
async def test_a_cancel_is_seen_after_the_page_that_was_written(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(5))

    assert await _run(record, page_size=2, should_cancel=lambda: True) == 2
    assert sorted(record.by_item()) == [1, 2]


@pytest.mark.asyncio
async def test_the_probe_reads_its_registry_id_by_name(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    _install_canned_predictor(monkeypatch, ('sedan', 0.81, 1.23, 0.44))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(1))

    await _run(record, class_ids={'sedan': 4})
    assert record.by_item()[1]['class_id_hint'] == 4

    record.rows.clear()
    await _run(record, class_ids={})
    assert record.by_item()[1]['class_id_hint'] is None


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
    setattr(preds, 'save_dir', '/tmp/whatever')  # noqa: B010  # the attribute is deliberately undeclared; see the comment above
    assert getattr(preds, 'save_dir') == '/tmp/whatever'  # noqa: B009  # same undeclared attribute, read dynamically
    assert preds.tensor.shape == (9, 1)


@pytest.mark.asyncio
async def test_probe_inference_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    """The probe runs inside a worker; blocking inference starves its job heartbeat."""
    import asyncio
    import time

    from src.services.curation import probe_predictions as pp

    def slow_predict(_crop: Any) -> tuple[str, float, float, float]:
        time.sleep(0.05)
        return ('sedan', 0.8, 1.0, 0.4)

    monkeypatch.setattr(pp, '_build_predictor', lambda _path, _arch: (slow_predict, 'v'))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(5))

    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(0.01)
            ticks += 1

    tick_task = asyncio.create_task(ticker())
    await _run(record)
    done.set()
    await tick_task

    # 5 x 50 ms of inference: a free loop ticks ~20 times at 10 ms.
    assert ticks >= 10


@pytest.mark.asyncio
async def test_a_class_the_probe_cannot_predict_gets_no_probe_class(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    """A probe trained on a class subset has no opinion on other classes, so their items must not
    flood the disagreement queue: the row keeps the entropy and margin but names no class."""
    from src.services.curation import probe_predictions as pp

    predict = _Predict(('sedan', 0.8, 0.5, 0.6), ('sedan', 'suv'))
    monkeypatch.setattr(pp, '_build_predictor', lambda _path, _arch: (predict, 'v'))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(
        monkeypatch,
        [*_items(1, class_name='SUV'), *_items(1, first_key=2, class_name='bus'),
         *_items(1, first_key=3, class_name=None)],
    )  # fmt: skip

    await _run(record)

    rows = record.by_item()
    assert rows[1]['class_name'] == 'sedan'  # in the probe's classes (spelling aside)
    assert rows[2]['class_name'] is None  # no opinion
    assert rows[2]['entropy'] == pytest.approx(0.5)
    assert rows[3]['class_name'] == 'sedan'  # an item with no class gets the probe's suggestion


@pytest.mark.asyncio
async def test_the_registry_id_is_the_registry_id_not_the_model_dense_id(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    """End-to-end (default ``class_ids=None`` path): ``class_id_hint`` is the *registry* class_id
    resolved by name, never the model's own dense output index, even when the registry has gaps
    (deprecated classes keep their old id)."""
    from src.services.curation import probe_predictions as pp

    registry = InMemoryRegistry()
    registry.seed_rows(
        [
            {'class_id': 0, 'class_name': 'sedan'},
            {'class_id': 1, 'class_name': 'suv'},
            {'class_id': 3, 'class_name': 'motorcycle'},
            {'class_id': 7, 'class_name': 'truck'},
        ]
    )
    use_registry(registry)

    predict = _Predict(('truck', 0.9, 0.2, 0.7), ('sedan', 'suv', 'motorcycle', 'truck'))
    monkeypatch.setattr(pp, '_build_predictor', lambda _path, _arch: (predict, 'v'))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(1, class_name='truck'))

    await pp.run_probe_inference(Path('ckpt.pt'), record.session, PROJECT, architecture='yolo11')

    row = record.by_item()[1]
    assert row['class_name'] == 'truck'
    assert row['class_id_hint'] == 7  # registry id, not dense index 3


@pytest.mark.asyncio
async def test_a_probe_trained_before_a_rename_still_answers_for_the_renamed_class(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    """The item's class was ``truck`` when the probe was trained and is ``lorry`` now: the item is
    in the probe's scope and the probe's ``truck`` means the same class."""
    from src.services.curation import probe_predictions as pp

    registry = InMemoryRegistry()
    registry.seed_rows(
        [
            {'class_id': 7, 'class_name': 'lorry', 'former_names': ['truck']},
            {'class_id': 8, 'class_name': 'suv'},
        ]
    )
    use_registry(registry)
    predict = _Predict(('truck', 0.9, 0.2, 0.7), ('suv', 'truck'))
    monkeypatch.setattr(pp, '_build_predictor', lambda _path, _arch: (predict, 'v'))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(1, class_name='lorry', class_id=7))

    await pp.run_probe_inference(Path('ckpt.pt'), record.session, PROJECT, architecture='yolo11')

    row = record.by_item()[1]
    assert (row['class_name'], row['class_id_hint']) == ('truck', 7)


@pytest.mark.asyncio
async def test_the_crops_of_one_photo_are_one_engine_call_cut_at_the_probe_input_size(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    from src.services.curation import derived_files

    canned = _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, _items(3))

    assert await _run(record) == 3

    [call] = _fake_engine(derived_files).calls
    assert [c.max_side for c in call['derived'].cuts] == [32, 32, 32]
    assert [c.box[2] for c in call['derived'].cuts] == [0.5, 0.6, 0.7]
    assert call['photo'].key.startswith('source/')
    # the predictor got the engine's cut: the long side held to its input size, never enlarged
    assert [crop.size for crop in canned.crops] == [(16, 32), (19, 32), (22, 32)]


@pytest.mark.asyncio
async def test_two_photos_are_two_engine_calls(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    from src.services.curation import derived_files

    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    record = _Record(monkeypatch, [*_items(2), *_items(1, image_id='cd' * 16, first_key=3)])

    assert await _run(record) == 3

    calls = _fake_engine(derived_files).calls
    assert sorted(len(c['derived'].cuts) for c in calls) == [1, 2]


@pytest.mark.asyncio
async def test_a_photo_that_is_gone_is_skipped(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    from src.services.curation import probe_predictions as pp

    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    monkeypatch.setattr(
        pp, '_resolve_image', lambda key: str(tiny_image) if key == FRAME_KEY else None
    )
    record = _Record(
        monkeypatch,
        [
            *_items(1),
            *_items(1, image_id='cd' * 16, first_key=2, storage_key='source/photos/gone.jpg'),
        ],
    )

    assert await _run(record) == 1
    assert sorted(record.by_item()) == [1]


@pytest.mark.asyncio
async def test_a_busy_engine_stops_the_run_and_writes_nothing_for_that_page(
    monkeypatch: pytest.MonkeyPatch, tiny_image: Path
) -> None:
    from src.services.curation import derived_files
    from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure

    _install_canned_predictor(monkeypatch, ('sedan', 0.8, 1.0, 0.4))
    _photo_is(monkeypatch, tiny_image)
    _fake_engine(derived_files).failure = EngineFailure(CALL_FAILED, 'busy')
    record = _Record(monkeypatch, _items(2))

    with pytest.raises(derived_files.DerivedBusyError):
        await _run(record)

    assert record.upserts == []


def test_the_photo_file_is_opened_by_its_storage_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.services.curation import probe_predictions as pp

    asked: list[str] = []
    frame = tmp_path / 'frame.jpg'
    frame.write_bytes(b'x')

    def key_path(key: str) -> Path:
        asked.append(key)
        return frame

    monkeypatch.setattr('src.clients.photo_path_keys.key_path', key_path)

    assert pp._resolve_image('source/photos/frame.jpg') == str(frame)
    assert asked == ['source/photos/frame.jpg']


def test_a_key_no_root_serves_or_a_missing_file_is_no_photo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.clients import photo_path_keys
    from src.services.curation import probe_predictions as pp

    def unservable(key: str) -> Path:
        raise photo_path_keys.UnservablePathError(key)

    monkeypatch.setattr('src.clients.photo_path_keys.key_path', unservable)
    assert pp._resolve_image('source/nowhere/x.jpg') is None
    monkeypatch.setattr('src.clients.photo_path_keys.key_path', lambda _key: tmp_path / 'gone.jpg')
    assert pp._resolve_image('source/photos/gone.jpg') is None


def test_a_photo_kept_in_a_bucket_store_is_named_by_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bucket object has no file to look at: the key names it and the engine reads it by the key
    (and reports it missing when it is gone)."""
    from src.services.curation import probe_predictions as pp

    monkeypatch.setenv('OP_STORAGE_URL', 's3://op-store-test')
    key = f'store/projects/3/originals/ab/{"ab" * 32}'
    assert pp._resolve_image(key) == key
