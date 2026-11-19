"""The full-image SAM 3 pass writes normal items, idempotently, under
the lock rule, and an outage writes nothing."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import pytest

from curation.open_vocab_fixtures import (
    BOX,
    POLY,
    FakeSegmenter,
    StatefulRegistry,
    cand,
    image_doc,
    ingested_world,
    make_set,
    mirror_record,
)
from curation.reprocess_fixtures import docs
from src.services.curation.open_vocab_run import run_open_vocab_image
from src.services.detection.segmenter_http import SegmenterCallError


if TYPE_CHECKING:
    from pathlib import Path

    from _record_fake import Record

    from curation.query_fakes import QueryFakeOpenSearch
    from src.services.curation.ingest import CurationIngestService
    from src.services.detection.cascade_detect.candidate import RegionCandidate


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> StatefulRegistry:
    reg = StatefulRegistry()
    monkeypatch.setattr('src.services.curation.open_vocab_run.get_class_registry', lambda: reg)
    return reg


async def _world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int] = (400, 300)
) -> tuple[QueryFakeOpenSearch, CurationIngestService, str, dict[str, Any]]:
    fake, service, (image_id,) = await ingested_world(tmp_path, monkeypatch, size)
    assert docs(fake) == {}
    return fake, service, image_id, image_doc(fake, image_id)


def _rows(record: Record, image_id: str) -> list[dict[str, Any]]:
    """The latest ``detections`` row of each item of the image on the record."""
    ids = record.item_ids_of(image_id)
    return [[d for d in record.detections if d['crop_id'] == cid][-1] for cid in ids]


async def _run(fake: Any, service: Any, image_id: str, image_doc: Any, ov: Any, seg: Any) -> Any:
    return await run_open_vocab_image(
        fake, service, image_id, image_doc, ov, revision=3, segment=seg
    )


@pytest.mark.asyncio
async def test_a_hit_is_stored_on_the_record_under_the_runs_open_vocab_analyser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]

    result = await _run(fake, service, image_id, image_doc, make_set(), seg)

    assert (result.calls, result.hits, result.written) == (1, 1, 1)
    (cid,) = record_rows.item_ids_of(image_id)
    row = record_rows.detection_of(cid)
    # the set and its revision name the analyser (15a 2.3); prompt and mask are the row's own
    analyser = record_rows.analysers[('open_vocab', 'street', '3')]
    assert row['analyser_id'] == analyser
    assert record_rows.analyser_params[analyser]['segmenter'] == 'sam3'
    assert row['bbox'] == pytest.approx(list(BOX), abs=1e-6)
    assert (row['class_name'], row['class_id']) == ('cone', registry.entries[-1].class_id)
    assert row['proposal_name'] is None
    assert row['confidence'] == pytest.approx(0.9)
    assert row['prompt'] == 'traffic cone'
    assert row['mask_polygon'] == [c for point in POLY for c in point]
    assert record_rows.events == [(cid, image_id)]
    assert registry.added == ['cone']
    assert seg.calls[0]['return_masks'] is True
    assert seg.calls[0]['min_score'] == 0.5


@pytest.mark.asyncio
async def test_a_second_run_does_not_duplicate_and_creates_the_class_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]
    await _run(fake, service, image_id, image_doc, make_set(), seg)
    ids = mirror_record(fake, record_rows, image_id)

    again = await _run(fake, service, image_id, image_doc, make_set(), seg)

    assert record_rows.item_ids_of(image_id) == ids
    assert (again.written, again.removed) == (1, 0)
    assert registry.added == ['cone']


@pytest.mark.asyncio
async def test_own_output_a_rerun_no_longer_produces_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand(BOX)]
    await _run(fake, service, image_id, image_doc, make_set(), seg)
    (old_id,) = mirror_record(fake, record_rows, image_id)
    seg.by_prompt['traffic cone'] = [cand((0.6, 0.6, 0.8, 0.9))]

    result = await _run(fake, service, image_id, image_doc, make_set(), seg)

    # the run removes its stale output where it reads it (the search index, lane S8d moves both)
    assert docs(fake) == {}
    (new_row,) = [r for r in _rows(record_rows, image_id) if r['crop_id'] != old_id]
    assert new_row['bbox'] == pytest.approx([0.6, 0.6, 0.8, 0.9], abs=1e-6)
    assert (result.written, result.removed) == (1, 1)


@pytest.mark.asyncio
async def test_a_locked_item_is_never_overwritten_or_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    locked = {
        'crop_id': 'human-1',
        'image_id': image_id,
        'bbox_norm': list(BOX),
        'class_id': 0,
        'class_name': 'gadget',
        'class_source': 'human',
        'label_source': 'human',
        'class_validated': True,
    }
    docs(fake)['human-1'] = locked
    before = copy.deepcopy(locked)
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]

    result = await _run(fake, service, image_id, image_doc, make_set(), seg)

    assert list(docs(fake)) == ['human-1']
    assert docs(fake)['human-1'] == before
    assert (result.written, result.dropped['skipped_locked'], result.locked_untouched) == (0, 1, 1)
    assert record_rows.detections == []


@pytest.mark.asyncio
async def test_a_same_class_machine_item_wins_and_a_different_class_one_coexists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    machine = {
        'crop_id': 'm-1',
        'image_id': image_id,
        'bbox_norm': [0.1, 0.2, 0.3, 0.49],
        'class_source': 'primary_model',
        'class_name': 'cone',
    }
    docs(fake)['m-1'] = machine
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]
    same = await _run(fake, service, image_id, image_doc, make_set(), seg)
    assert (same.written, same.dropped['agree_existing']) == (0, 1)
    assert list(docs(fake)) == ['m-1']
    assert record_rows.item_ids_of(image_id) == []

    other = make_set(targets=[{'prompt': 'traffic cone', 'class_name': 'barrel'}])
    await _run(fake, service, image_id, image_doc, other, seg)
    assert list(docs(fake)) == ['m-1']
    (row,) = _rows(record_rows, image_id)
    assert row['class_name'] == 'barrel'
    assert row['crop_id'] != 'm-1'


@pytest.mark.asyncio
async def test_a_hit_on_exactly_the_box_of_another_class_never_overwrites_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    from src.services.detection.geometry import crop_id, stored_bbox_norm

    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    cid = crop_id(image_id, stored_bbox_norm(BOX, 400, 300))
    machine = {
        'crop_id': cid,
        'image_id': image_id,
        'bbox_norm': list(BOX),
        'class_source': 'primary_model',
        'class_name': 'barrel',
    }
    docs(fake)[cid] = machine
    before = copy.deepcopy(machine)
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]

    result = await _run(fake, service, image_id, image_doc, make_set(), seg)

    assert docs(fake) == {cid: before}
    assert (result.written, result.dropped['id_collision']) == (0, 1)
    assert record_rows.detections == []


@pytest.mark.asyncio
async def test_an_outage_writes_and_deletes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]
    await _run(fake, service, image_id, image_doc, make_set(), seg)
    mirror_record(fake, record_rows, image_id)
    before = copy.deepcopy(docs(fake))
    stored = copy.deepcopy((record_rows.items, record_rows.detections))
    seg.down = True

    with pytest.raises(SegmenterCallError):
        await _run(fake, service, image_id, image_doc, make_set(), seg)

    assert docs(fake) == before
    assert (record_rows.items, record_rows.detections) == stored
    assert registry.added == ['cone']


@pytest.mark.asyncio
async def test_a_failure_of_one_target_aborts_the_whole_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]
    original = seg.__call__

    async def flaky(jpeg: bytes, prompt: str, **kw: Any) -> list[RegionCandidate]:
        if prompt == 'cup':
            raise SegmenterCallError('segmenter call failed: boom')
        return await original(jpeg, prompt, **kw)

    ov = make_set(
        targets=[
            {'prompt': 'traffic cone', 'class_name': 'cone'},
            {'prompt': 'cup', 'class_name': 'cup'},
        ]
    )
    with pytest.raises(SegmenterCallError):
        await run_open_vocab_image(
            fake, service, image_id, image_doc, ov, revision=1, segment=flaky
        )
    assert docs(fake) == {}
    assert record_rows.detections == []
    assert registry.added == []


@pytest.mark.asyncio
async def test_discovery_target_is_stored_as_a_proposal_named_by_its_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    seg.by_prompt['barrel'] = [cand()]
    ov = make_set(targets=[{'prompt': 'barrel'}])

    await _run(fake, service, image_id, image_doc, ov, seg)

    (row,) = _rows(record_rows, image_id)
    assert row['proposal_name'] == 'barrel'
    assert (row['class_name'], row['class_id']) == (None, None)
    assert row['prompt'] == 'barrel'
    assert registry.added == []


@pytest.mark.asyncio
async def test_a_downscaled_call_still_yields_source_frame_boxes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch, size=(400, 300))
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]

    await _run(fake, service, image_id, image_doc, make_set(image_max_side=256), seg)

    assert seg.calls[0]['size'] == (256, 192)
    (row,) = _rows(record_rows, image_id)
    assert row['bbox'] == pytest.approx(list(BOX), abs=1e-6)


@pytest.mark.asyncio
async def test_a_small_image_is_never_upscaled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: StatefulRegistry
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch, size=(400, 300))
    seg = FakeSegmenter()
    await _run(fake, service, image_id, image_doc, make_set(image_max_side=4096), seg)
    assert seg.calls[0]['size'] == (400, 300)


@pytest.mark.asyncio
async def test_the_segmenter_picture_is_the_engines_whole_frame_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: StatefulRegistry
) -> None:
    from src.services.curation import derived_files

    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch, size=(400, 300))
    seg = FakeSegmenter()
    seg.by_prompt['traffic cone'] = [cand()]

    await _run(fake, service, image_id, image_doc, make_set(image_max_side=256), seg)

    [call] = derived_files.call_engine.calls  # type: ignore[attr-defined]
    [cut] = call['derived'].cuts
    assert (cut.box, cut.max_side, cut.pad) == ((0.0, 0.0, 1.0, 1.0), 256, 0.0)
    assert call['derived'].image_id == image_id
    # the boxes about to be indexed get their vectors from one engine call by the photo's key
    engine: Any = service.frame_engine
    assert engine.calls[-1]['boxes'] == 1
    assert engine.calls[-1]['key'].startswith('source/')


@pytest.mark.asyncio
async def test_a_busy_engine_fails_the_image_before_any_segmenter_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    from src.services.curation import derived_files
    from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure

    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    derived_files.call_engine.failure = EngineFailure(CALL_FAILED, 'busy')  # type: ignore[attr-defined]
    seg = FakeSegmenter()

    with pytest.raises(derived_files.DerivedBusyError):
        await _run(fake, service, image_id, image_doc, make_set(), seg)

    assert seg.calls == []
    assert docs(fake) == {}
    assert record_rows.detections == []


@pytest.mark.asyncio
async def test_an_unservable_image_fails_before_any_segmenter_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: StatefulRegistry
) -> None:
    fake, service, image_id, image_doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    with pytest.raises(ValueError, match='not under a configured source root'):
        await _run(
            fake, service, image_id, {**image_doc, 'image_path': '/etc/passwd'}, make_set(), seg
        )
    assert seg.calls == []


@pytest.mark.asyncio
async def test_a_target_name_resolves_to_the_registry_spelling_or_adds_a_slug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: StatefulRegistry,
    record_rows: Record,
) -> None:
    fake, service, image_id, doc = await _world(tmp_path, monkeypatch)
    seg = FakeSegmenter()
    seg.by_prompt = {'a': [cand((0.1, 0.1, 0.3, 0.3))], 'b': [cand((0.5, 0.5, 0.8, 0.8))]}
    ov = make_set(
        targets=[
            {'prompt': 'a', 'class_name': 'GADGET'},  # the registry has 'gadget' (id 0)
            {'prompt': 'b', 'class_name': 'Traffic Cone'},
        ]
    )

    await run_open_vocab_image(fake, service, image_id, doc, ov, revision=1, segment=seg)

    by_prompt = {r['prompt']: r for r in _rows(record_rows, image_id)}
    assert (by_prompt['a']['class_id'], by_prompt['a']['class_name']) == (0, 'gadget')
    assert by_prompt['b']['class_name'] == 'traffic_cone'
    assert registry.added == ['traffic_cone']
    item_key, _photo = record_rows.items[by_prompt['b']['crop_id']]
    assert item_key in record_rows.vectors_of('item_space')
