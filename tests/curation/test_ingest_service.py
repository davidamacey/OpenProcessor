"""Tests for src.services.curation.ingest.CurationIngestService."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes, _make_service
from curation.occ_fakes import FakeIngestOpenSearch
from src.clients.photo_path import PhotoPathError
from src.domain import frame_engine_wire as wire
from src.domain.capture_metadata import CaptureMetadata
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.curation import ingest_stage, upload_ingest
from src.services.curation.ingest_helpers import MAX_INGEST_CONCURRENCY
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.near_duplicates.content_key import content_imohash


if TYPE_CHECKING:
    from pathlib import Path

    from _content_fake import PhotoFront


del MAX_INGEST_CONCURRENCY  # imported only to confirm the module exports it


def _ref(imohash: str) -> ContentRef:
    return ContentRef(1, imohash, 'f' * 64)


class TestDuplicateDetection:
    @pytest.mark.asyncio
    async def test_resolve_contents_names_the_holder_of_each_content(
        self, content_rows: Any
    ) -> None:
        os_fake = FakeIngestOpenSearch(images={'img1': {'image_id': 'img1'}})
        content_rows.rows['H1'] = 'img1'
        svc, _, _ = _make_service(opensearch=os_fake)
        resolved = await svc.resolve_contents([_ref('H1'), _ref('H2')])
        assert [r.existing['image_id'] if r.existing else None for r in resolved] == ['img1', None]

    @pytest.mark.asyncio
    async def test_a_content_row_without_its_images_doc_is_released(
        self, content_rows: Any
    ) -> None:
        """A crash between the row and the document must not make the content
        undeliverable: the lookup drops the row and answers as if it were new."""
        content_rows.rows['H1'] = 'img1'
        svc, _, _ = _make_service(opensearch=FakeIngestOpenSearch())
        assert [r.existing for r in await svc.resolve_contents([_ref('H1')])] == [None]
        assert content_rows.rows == {}

    @pytest.mark.asyncio
    async def test_ingest_one_returns_duplicate_status(self, content_rows: Any) -> None:
        data = _jpeg_bytes()
        os_fake = FakeIngestOpenSearch(images={'img1': {'image_id': 'img1'}})
        content_rows.rows[content_imohash(data)] = 'img1'
        svc, _, _ = _make_service(opensearch=os_fake)
        result = await svc.ingest_one(data, '/tmp/a.jpg')
        assert result.status == 'duplicate'
        assert result.image_id == 'img1'

    @pytest.mark.asyncio
    async def test_a_stored_image_holds_its_content_row(self, content_rows: Any) -> None:
        data = _jpeg_bytes(seed=4)
        svc, os_fake, _ = _make_service()
        result = await svc.ingest_one(data, '/tmp/a.jpg')
        assert result.status == 'success'
        assert result.imohash == content_imohash(data)
        assert content_rows.rows == {content_imohash(data): result.image_id}
        assert os_fake.images[result.image_id]['imohash'] == content_imohash(data)


class TestIngestOne:
    @pytest.mark.asyncio
    async def test_success_writes_quality_fields_and_embedding(self) -> None:
        svc, os_fake, triton = _make_service()
        result = await svc.ingest_one(_jpeg_bytes(), '/tmp/photo.jpg', source='unit_test')

        assert result.status == 'success'
        assert result.n_crops == 1
        assert result.crops_created == 1
        assert triton.calls == ['primary_end2end']

        [doc] = list(os_fake.items.values())
        assert doc['class_id'] == 1
        assert doc['class_name'] == 'widget'
        assert doc['class_source'] == 'primary_model'
        assert doc['crop_area_norm'] > 0
        assert doc['crop_rank_in_image'] == 1
        assert 'blur_lap_var' in doc
        assert 'blur_lap_ratio' in doc
        assert doc['pe_embedding'] == pytest.approx([1.0, 0.0, 0.0])

        [image_doc] = list(os_fake.images.values())
        assert image_doc['pe_embedding'] == pytest.approx([0.0, 1.0, 0.0])

    @pytest.mark.asyncio
    async def test_low_confidence_detection_is_unlabeled_proposal(self) -> None:
        svc, os_fake, _ = _make_service(
            detections=[(0.05, 0.05, 0.6, 0.6, 0.1, 1)], confidence_floor=0.5
        )
        result = await svc.ingest_one(_jpeg_bytes(), '/tmp/photo.jpg')
        assert result.status == 'success'
        [doc] = list(os_fake.items.values())
        assert 'class_id' not in doc
        assert doc['class_source'] == 'primary_low_conf'
        # Diagnostic lineage field still recorded even when unlabeled.
        assert doc['proposal_name'] == 'widget'

    @pytest.mark.asyncio
    async def test_empty_bytes_fails_cleanly(self) -> None:
        svc, _, _ = _make_service()
        result = await svc.ingest_one(b'', '/tmp/empty.jpg')
        assert result.status == 'failed'
        assert result.error_kind == 'empty'

    @pytest.mark.asyncio
    async def test_undecodable_bytes_fails_cleanly(self) -> None:
        svc, _, _ = _make_service()
        result = await svc.ingest_one(b'not an image', '/tmp/bad.jpg')
        assert result.status == 'failed'
        # An unidentified image and a generic decode error serve one stable code and reason.
        assert result.error_kind == 'decode_failed'
        assert result.error == 'not a decodable image'

    @pytest.mark.asyncio
    async def test_no_detections_still_indexes_image_doc(self) -> None:
        svc, os_fake, _ = _make_service(detections=[])
        result = await svc.ingest_one(_jpeg_bytes(), '/tmp/empty_scene.jpg')
        assert result.status == 'success'
        assert result.n_crops == 0
        assert len(os_fake.images) == 1


class TestClassProvenance:
    """N1 — ingest is the first writer of every items doc, so it must stamp
    the same ``class_detector``/``class_detector_version``/``class_labeler``/
    ``class_labeled_at`` provenance every other class writer records."""

    @pytest.mark.asyncio
    async def test_confident_detection_records_primary_detector(self) -> None:
        svc, os_fake, _ = _make_service(detector_version='7')
        await svc.ingest_one(_jpeg_bytes(), '/tmp/photo.jpg')

        [doc] = list(os_fake.items.values())
        assert doc['class_detector'] == 'primary_end2end'
        assert doc['class_detector_version'] == '7'
        assert doc['class_labeler'] == 'ingest'
        assert doc['class_labeled_at'] == doc['created_at']

    @pytest.mark.asyncio
    async def test_low_confidence_proposal_still_records_its_detector(self) -> None:
        """The unlabeled proposal's ``proposal_name`` came from this
        detector too — its provenance is recorded even with no class_id."""
        svc, os_fake, _ = _make_service(
            detections=[(0.05, 0.05, 0.6, 0.6, 0.1, 1)], confidence_floor=0.5
        )
        await svc.ingest_one(_jpeg_bytes(), '/tmp/photo.jpg')

        [doc] = list(os_fake.items.values())
        assert 'class_id' not in doc
        assert doc['class_detector'] == 'primary_end2end'
        assert doc['class_detector_version'] == '1'

    @pytest.mark.asyncio
    async def test_reingest_never_overwrites_human_class_provenance(self) -> None:
        data = _jpeg_bytes()
        svc, os_fake, _ = _make_service()
        await svc.ingest_one(data, '/tmp/photo.jpg')
        [crop_id] = list(os_fake.items.keys())

        os_fake.items[crop_id].update(
            {
                'class_source': 'human',
                'label_source': 'human',
                'class_detector': 'human',
                'class_detector_version': 'h1',
                'class_labeler': 'human',
                'class_labeled_at': '2020-01-01T00:00:00+00:00',
            }
        )
        os_fake.images.clear()
        await svc.ingest_one(data, '/tmp/photo.jpg')

        doc = os_fake.items[crop_id]
        assert doc['class_detector'] == 'human'
        assert doc['class_detector_version'] == 'h1'
        assert doc['class_labeler'] == 'human'
        assert doc['class_labeled_at'] == '2020-01-01T00:00:00+00:00'

    @pytest.mark.asyncio
    async def test_reingest_does_not_invent_provenance_on_legacy_human_doc(self) -> None:
        """A human-owned doc written before class provenance existed must
        not gain the ingest detector's provenance on re-ingest — that would
        claim a detector produced a human's label."""
        data = _jpeg_bytes()
        svc, os_fake, _ = _make_service()
        await svc.ingest_one(data, '/tmp/photo.jpg')
        [crop_id] = list(os_fake.items.keys())
        doc = os_fake.items[crop_id]
        for key in ('class_detector', 'class_detector_version', 'class_labeler'):
            doc.pop(key, None)
        doc.pop('class_labeled_at', None)
        doc.update({'class_source': 'human', 'label_source': 'human'})
        os_fake.images.clear()

        await svc.ingest_one(data, '/tmp/photo.jpg')

        doc = os_fake.items[crop_id]
        assert 'class_detector' not in doc
        assert 'class_labeler' not in doc


class TestOccUpsertHumanGuards:
    @pytest.mark.asyncio
    async def test_reingest_preserves_human_class_source(self) -> None:
        """A crop that a human already labeled must not be clobbered by
        a re-ingest of the same image producing the same crop_id."""
        data = _jpeg_bytes()
        svc, os_fake, _ = _make_service(detections=[(0.05, 0.05, 0.6, 0.6, 0.9, 1)])

        first = await svc.ingest_one(data, '/tmp/photo.jpg')
        assert first.status == 'success'
        [crop_id] = list(os_fake.items.keys())

        # Simulate a human relabel, then an operator deleting the images-index
        # doc while the item survives (the exact scenario occ_upsert_bulk's
        # human-field guard exists for) so a re-ingest of the identical bytes
        # isn't short-circuited by dedup but still lands on the same crop_id.
        os_fake.items[crop_id]['class_source'] = 'human'
        os_fake.items[crop_id]['label_source'] = 'human'
        os_fake.items[crop_id]['class_id'] = 99
        os_fake.items[crop_id]['class_name'] = 'human_relabel'
        os_fake.images.clear()

        second = await svc.ingest_one(data, '/tmp/photo.jpg')
        assert second.status == 'success'
        assert second.crops_preserved_human >= 1
        # The guarded provenance fields survive the re-ingest untouched —
        # class_id/class_name are not companions of class_source (only
        # RegionFields.text is a companion of text_source), so this is the
        # documented scope of the human-field guard, not a full label freeze.
        assert os_fake.items[crop_id]['class_source'] == 'human'
        assert os_fake.items[crop_id]['label_source'] == 'human'


class TestBatchIngest:
    @pytest.mark.asyncio
    async def test_batch_reports_success_and_duplicate(self, content_rows: Any) -> None:
        data_a = _jpeg_bytes(seed=1)
        os_fake = FakeIngestOpenSearch(images={'existing': {'image_id': 'existing'}})
        content_rows.rows[content_imohash(data_a)] = 'existing'
        svc, _, _ = _make_service(opensearch=os_fake)

        data_b = _jpeg_bytes(seed=2)
        result = await svc.ingest_batch([data_a, data_b], ['/tmp/a.jpg', '/tmp/b.jpg'])

        assert result.summary.duplicates == 1
        assert result.summary.successful == 1
        assert result.status == 'success'
        assert len(result.results) == 2

    @pytest.mark.asyncio
    async def test_batch_dedups_byte_identical_files_within_the_same_request(self) -> None:
        """D3: two byte-identical files uploaded together must not both
        ingest as 'success' — the second is reported as a duplicate of the
        first (same image_id, same wire field the cross-batch duplicate
        path uses), and exactly one item is created."""
        data = _jpeg_bytes(seed=7)
        svc, os_fake, _ = _make_service()

        result = await svc.ingest_batch([data, data], ['/tmp/x.jpg', '/tmp/y.jpg'])

        assert result.summary.successful == 1
        assert result.summary.duplicates == 1
        first, second = result.results
        assert first.status == 'success'
        assert second.status == 'duplicate'
        assert second.image_id == first.image_id
        assert first.image_id
        # Only one image doc was ever created for the two identical uploads.
        assert len(os_fake.images) == 1

    @pytest.mark.asyncio
    async def test_in_batch_duplicate_keeps_its_own_source_identifier(self) -> None:
        """D3 follow-up: clients match results to request entries by
        source_identifier. The in-batch duplicate follower must carry its
        OWN source_identifier (not null, not the representative's) even
        though image_id points at the representative."""
        data = _jpeg_bytes(seed=8)
        svc, _, _ = _make_service()

        result = await svc.ingest_batch(
            [data, data],
            ['/tmp/a.jpg', '/tmp/b.jpg'],
            source_identifiers=['req-a', 'req-b'],
        )

        first, second = result.results
        assert first.status == 'success'
        assert first.source_identifier == 'req-a'
        assert second.status == 'duplicate'
        assert second.source_identifier == 'req-b'
        assert second.image_id == first.image_id

    @pytest.mark.asyncio
    async def test_cross_batch_duplicate_keeps_its_own_source_identifier(
        self, content_rows: Any
    ) -> None:
        """Same requirement for the cross-batch dedup path (hash already
        committed to the index before this batch started)."""
        data = _jpeg_bytes(seed=9)
        os_fake = FakeIngestOpenSearch(images={'existing': {'image_id': 'existing'}})
        content_rows.rows[content_imohash(data)] = 'existing'
        svc, _, _ = _make_service(opensearch=os_fake)

        result = await svc.ingest_batch(
            [data],
            ['/tmp/c.jpg'],
            source_identifiers=['req-c'],
        )

        [only] = result.results
        assert only.status == 'duplicate'
        assert only.image_id == 'existing'
        assert only.source_identifier == 'req-c'


def _engine_photo(
    tmp_path: Path, front: PhotoFront, name: str, seed: int
) -> tuple[Any, Any, Any, PhotoFile, list[str]]:
    """``(service, opensearch, engine, file, input names)``: the engine stage on, one photo file
    under the front's root, and the names of the inputs of every engine call."""
    svc, os_fake, _triton, engine, sizes = engine_service(tmp_path)
    data = register(sizes, _jpeg_bytes((64, 48), seed=seed), (64, 48))
    names: list[str] = []
    answer = engine.infer

    async def infer(model: str, inputs: list[Any], outputs: list[Any], **kw: Any) -> Any:
        names.extend(i.name() for i in inputs)
        return await answer(model, inputs, outputs, **kw)

    engine.infer = infer
    return svc, os_fake, engine, front.file(name, data), names


def _no_byte_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_photo: PhotoFile) -> bytes:
        raise AssertionError('the engine stage read the photo in the API')

    monkeypatch.setattr(ingest_stage, 'read_photo_bytes', refuse)


class TestEngineStageByKey:
    """The engine stage holds no bytes: the engine reads the file by its key, the front reads
    the capture, the content arrives hashed."""

    @pytest.mark.asyncio
    async def test_a_new_photo_goes_to_the_engine_by_key_and_its_capture_to_the_front(
        self, tmp_path: Path, photo_front: PhotoFront, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _no_byte_reads(monkeypatch)
        svc, os_fake, engine, photo, names = _engine_photo(tmp_path, photo_front, 'a.jpg', 1)
        result = await svc.ingest_one(photo, '/library/a.jpg')
        assert result.status == 'success'
        assert result.imohash == photo.content.imohash
        assert names == [wire.SOURCE, wire.PLAN]
        assert len(engine.calls) == 1
        assert photo_front.calls == [('capture', [photo.key])]
        assert os_fake.images[result.image_id]['capture']['exif_status'] == 'unknown'

    @pytest.mark.asyncio
    async def test_a_duplicate_is_answered_without_the_engine_or_a_capture_read(
        self,
        tmp_path: Path,
        photo_front: PhotoFront,
        monkeypatch: pytest.MonkeyPatch,
        content_rows: Any,
    ) -> None:
        _no_byte_reads(monkeypatch)
        svc, os_fake, engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 2)
        os_fake.images['img1'] = {'image_id': 'img1'}
        content_rows.rows[photo.content.imohash] = 'img1'
        result = await svc.ingest_one(photo, '/library/a.jpg')
        assert (result.status, result.image_id) == ('duplicate', 'img1')
        assert engine.calls == []
        assert photo_front.calls == []

    @pytest.mark.asyncio
    async def test_a_capture_the_front_reads_is_stored_with_the_photo(
        self, tmp_path: Path, photo_front: PhotoFront
    ) -> None:
        svc, os_fake, _engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 3)
        photo_front.captures[photo.key] = CaptureMetadata(
            exif_status='ok', taken_local='2024-03-05T14:22:11', camera_make='Acme'
        )
        result = await svc.ingest_one(photo, '/library/a.jpg')
        stored = os_fake.images[result.image_id]['capture']
        assert (stored['exif_status'], stored['camera_make']) == ('ok', 'Acme')

    @pytest.mark.asyncio
    async def test_a_failed_capture_read_is_an_unknown_capture_like_an_exiftool_outage(
        self, tmp_path: Path, photo_front: PhotoFront
    ) -> None:
        svc, os_fake, _engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 4)
        photo_front.captures[photo.key] = PhotoPathError(photo.key, 'failed', 'exiftool down')
        result = await svc.ingest_one(photo, '/library/a.jpg')
        assert result.status == 'success'
        assert os_fake.images[result.image_id]['capture']['exif_status'] == 'unknown'

    @pytest.mark.asyncio
    async def test_a_file_the_front_cannot_read_fails_the_photo(
        self, tmp_path: Path, photo_front: PhotoFront
    ) -> None:
        svc, os_fake, _engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 5)
        photo_front.captures[photo.key] = PhotoPathError(photo.key, 'not_readable', 'denied')
        result = await svc.ingest_one(photo, '/library/a.jpg')
        assert (result.status, result.error_kind) == ('failed', 'decode_failed')
        assert os_fake.images == {}


class TestByteBridge:
    """Lane B4 removes it: bytes given with the path they were read from are that file."""

    @pytest.mark.asyncio
    async def test_bytes_and_their_file_give_the_same_result(
        self, tmp_path: Path, photo_front: PhotoFront
    ) -> None:
        def run(seed: int) -> Any:
            svc, _os, _triton, engine, sizes = engine_service(tmp_path / str(seed))
            return svc, engine, register(sizes, _jpeg_bytes((64, 48), seed=seed), (64, 48))

        svc, engine, data = run(6)
        as_bytes = await svc.ingest_one(data, photo_front.put('b.jpg', data))
        svc2, engine2, _ = run(6)
        photo = photo_front.file('f.jpg', data)
        as_file = await svc2.ingest_one(photo, str(photo_front.root / 'f.jpg'))

        def view(r: IngestResult) -> tuple[Any, ...]:
            return (r.status, r.image_id, r.imohash, r.n_crops, r.n_embedded)

        assert view(as_bytes) == view(as_file)
        assert (len(engine.calls), len(engine2.calls)) == (1, 1)

    @pytest.mark.asyncio
    async def test_a_batch_of_bytes_is_the_batch_of_their_files(
        self, tmp_path: Path, photo_front: PhotoFront
    ) -> None:
        a, b = _jpeg_bytes(seed=11), _jpeg_bytes(seed=12)
        paths = [photo_front.put('a.jpg', a), photo_front.put('b.jpg', b)]
        svc, _os, _ = _make_service()
        by_bytes = await svc.ingest_batch([a, b, a], [*paths, paths[0]])
        svc2, _os2, _ = _make_service()
        files = [photo_front.file('a.jpg', a), photo_front.file('b.jpg', b)]
        by_files = await svc2.ingest_batch([*files, files[0]], [*paths, paths[0]])
        assert [(r.status, r.image_id) for r in by_bytes.results] == [
            (r.status, r.image_id) for r in by_files.results
        ]
        assert [r.status for r in by_files.results] == ['success', 'success', 'duplicate']

    @pytest.mark.asyncio
    async def test_bytes_under_a_path_no_root_holds_are_refused(
        self, photo_front: PhotoFront, offline_photos: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.clients.photo_path import UnservablePathError
        from src.services.curation import ingest

        monkeypatch.setattr(ingest, 'photo_files', offline_photos.real_photo_files)
        svc, _os, _ = _make_service()
        with pytest.raises(UnservablePathError):
            await svc.ingest_one(_jpeg_bytes(seed=13), '/nowhere/a.jpg')


class _Batch:
    """The service as ``ingest_landed`` sees it: one batch call, the refresh, the opensearch."""

    def __init__(self) -> None:
        self.opensearch = object()
        self.batches: list[tuple[list[Any], list[str], dict[str, Any]]] = []
        self.refreshed = 0

    async def ingest_batch(self, files: Any, paths: Any, **kw: Any) -> BatchIngestResult:
        self.batches.append((list(files), list(paths), kw))
        results = [
            IngestResult(status='success', image_id=f'id-{i}', image_path=p)
            for i, p in enumerate(paths)
        ]
        results[1] = IngestResult(status='duplicate', image_id='id-0', image_path=paths[1])
        return BatchIngestResult(results=results, summary=IngestSummary())

    async def refresh_indexes(self) -> None:
        self.refreshed += 1


class TestIngestLanded:
    @pytest.mark.asyncio
    async def test_files_in_results_in_order_one_refresh_one_open_vocab_schedule(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        scheduled: list[tuple[object, list[str]]] = []

        async def schedule(opensearch: object, image_ids: list[str]) -> bool:
            scheduled.append((opensearch, image_ids))
            return True

        monkeypatch.setattr(upload_ingest, 'schedule_open_vocab_after_ingest', schedule)
        service = _Batch()
        files = [
            PhotoFile(f'store/projects/12/originals/{c}{c}/{c * 64}', _ref(c * 32)) for c in 'abc'
        ]
        result = await upload_ingest.ingest_landed(
            service,  # type: ignore[arg-type]
            files,
            image_paths=['/s/a', '/s/b', '/s/c'],
            source='upload',
            identifiers=['IMG_1.jpg', None, 'IMG_3.jpg'],
            run_id='run-1',
        )
        [(sent, paths, kw)] = service.batches
        assert (sent, paths) == (files, ['/s/a', '/s/b', '/s/c'])
        assert kw == {
            'source': 'upload',
            'source_identifiers': ['IMG_1.jpg', None, 'IMG_3.jpg'],
            'ingest_run_id': 'run-1',
        }
        assert [r.image_path for r in result.results] == ['/s/a', '/s/b', '/s/c']
        assert service.refreshed == 1
        assert scheduled == [(service.opensearch, ['id-0', 'id-2'])]
