"""Tests for src.services.curation.ingest.CurationIngestService."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import offline_file, offline_files

from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.clients.photo_path_errors import PhotoPathError
from src.domain import frame_engine_wire as wire
from src.domain.capture_metadata import CaptureMetadata
from src.domain.content_ref import ContentRef, PhotoFile, imohash_hex, sha256_hex
from src.services.curation import upload_ingest
from src.services.curation.ingest_helpers import MAX_INGEST_CONCURRENCY
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from _content_fake import PhotoFront
    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')


del MAX_INGEST_CONCURRENCY  # imported only to confirm the module exports it


def _ref(imohash: str) -> ContentRef:
    return ContentRef(1, imohash, 'f' * 64)


class TestDuplicateDetection:
    @pytest.mark.asyncio
    async def test_resolve_contents_names_the_holder_of_each_content(
        self, record_rows: Record
    ) -> None:
        svc, _, _ = _make_service()
        stored = await svc.ingest_one(offline_file(_jpeg_bytes(seed=1)), '/tmp/a.jpg')
        known = offline_file(_jpeg_bytes(seed=1)).content
        unknown = offline_file(_jpeg_bytes(seed=2)).content
        resolved = await svc.resolve_contents([known, unknown])
        assert [r.existing['image_id'] if r.existing else None for r in resolved] == [
            stored.image_id,
            None,
        ]

    @pytest.mark.asyncio
    async def test_ingest_one_returns_duplicate_status(self, record_rows: Record) -> None:
        data = _jpeg_bytes()
        svc, _, _ = _make_service()
        first = await svc.ingest_one(offline_file(data), '/tmp/a.jpg')
        result = await svc.ingest_one(offline_file(data), '/tmp/a.jpg')
        assert result.status == 'duplicate'
        assert result.image_id == first.image_id

    @pytest.mark.asyncio
    async def test_a_stored_image_holds_its_content_row(self, record_rows: Record) -> None:
        data = _jpeg_bytes(seed=4)
        svc, _, _ = _make_service()
        result = await svc.ingest_one(offline_file(data), '/tmp/a.jpg')
        assert result.status == 'success'
        assert result.imohash == imohash_hex(data)
        photo = record_rows.photos[result.image_id]
        assert photo.imohash.hex() == imohash_hex(data)
        assert photo.content_sha256.hex() == sha256_hex(data)


class TestIngestOne:
    @pytest.mark.asyncio
    async def test_success_writes_quality_fields_and_embedding(self, record_rows: Record) -> None:
        svc, _os, _ = _make_service()
        result = await svc.ingest_one(
            offline_file(_jpeg_bytes()), '/tmp/photo.jpg', source='unit_test'
        )

        assert result.status == 'success'
        assert result.n_crops == 1
        assert result.crops_created == 1
        assert len(svc.frame_engine.calls) == 1

        [row] = record_rows.detections
        assert row['class_id'] == 1
        assert row['class_name'] == 'widget'
        assert row['blur_lap_var'] is not None
        assert row['blur_lap_ratio'] is not None
        assert row['blur_full_var'] is not None
        assert record_rows.photos[result.image_id].source == 'unit_test'
        [item_vector] = record_rows.vectors_of('item_space').values()
        assert item_vector == pytest.approx([0.0, 1.0, 0.0])  # the engine's crop vector
        [frame_vector] = record_rows.vectors_of('frame_space').values()
        assert frame_vector == pytest.approx([0.0, 0.0, 1.0])  # its whole-frame vector

    @pytest.mark.asyncio
    async def test_low_confidence_detection_is_unlabeled_proposal(
        self, record_rows: Record
    ) -> None:
        svc, _os, _ = _make_service(
            detections=[(0.05, 0.05, 0.6, 0.6, 0.1, 1)], confidence_floor=0.5
        )
        result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/photo.jpg')
        assert result.status == 'success'
        [row] = record_rows.detections
        # Lineage still recorded even when unlabeled: the detector's own label, and no class
        # opinion gives the item a class.
        assert (row['class_name'], row['proposal_name']) == ('widget', 'widget')
        assert record_rows.opinions[row['crop_id']] == []

    @pytest.mark.asyncio
    async def test_empty_bytes_fails_cleanly(self) -> None:
        svc, _, _ = _make_service()
        result = await svc.ingest_one(offline_file(b''), '/tmp/empty.jpg')
        assert result.status == 'failed'
        assert result.error_kind == 'empty'

    @pytest.mark.asyncio
    async def test_undecodable_bytes_fails_cleanly(self) -> None:
        svc, _, _ = _make_service()
        result = await svc.ingest_one(offline_file(b'not an image'), '/tmp/bad.jpg')
        assert result.status == 'failed'
        assert result.error_kind == 'decode_failed'
        assert result.error == 'the engine could not read the image: corrupt'

    @pytest.mark.asyncio
    async def test_no_detections_still_indexes_image_doc(self, record_rows: Record) -> None:
        svc, _os, _ = _make_service(detections=[])
        result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/empty_scene.jpg')
        assert result.status == 'success'
        assert result.n_crops == 0
        assert len(record_rows.photos) == 1
        assert record_rows.items == {}


class TestClassProvenance:
    """Ingest records which detector (name and version) gave each object: its ``detections`` row
    names the detector's analyser."""

    @pytest.mark.asyncio
    async def test_confident_detection_records_primary_detector(self, record_rows: Record) -> None:
        svc, _os, _ = _make_service(detector_version='7')
        await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/photo.jpg')

        [row] = record_rows.detections
        assert record_rows.analysers[('detector', 'primary_end2end', '7')] == row['analyser_id']

    @pytest.mark.asyncio
    async def test_low_confidence_proposal_still_records_its_detector(
        self, record_rows: Record
    ) -> None:
        """The unlabeled proposal's ``proposal_name`` came from this detector too: its provenance
        is recorded even with no class."""
        svc, _os, _ = _make_service(
            detections=[(0.05, 0.05, 0.6, 0.6, 0.1, 1)], confidence_floor=0.5
        )
        await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/photo.jpg')

        [row] = record_rows.detections
        assert record_rows.opinions[row['crop_id']] == []
        assert record_rows.analysers[('detector', 'primary_end2end', '1')] == row['analyser_id']


class TestBatchIngest:
    @pytest.mark.asyncio
    async def test_batch_reports_success_and_duplicate(self, record_rows: Record) -> None:
        data_a = _jpeg_bytes(seed=1)
        svc, _, _ = _make_service()
        await svc.ingest_one(offline_file(data_a), '/tmp/first.jpg')

        data_b = _jpeg_bytes(seed=2)
        result = await svc.ingest_batch(
            offline_files([data_a, data_b]), ['/tmp/a.jpg', '/tmp/b.jpg']
        )

        assert result.summary.duplicates == 1
        assert result.summary.successful == 1
        assert result.status == 'success'
        assert len(result.results) == 2

    @pytest.mark.asyncio
    async def test_batch_dedups_byte_identical_files_within_the_same_request(
        self, record_rows: Record
    ) -> None:
        """D3: two byte-identical files uploaded together must not both
        ingest as 'success' — the second is reported as a duplicate of the
        first (same image_id, same wire field the cross-batch duplicate
        path uses), and exactly one item is created."""
        data = _jpeg_bytes(seed=7)
        svc, _os, _ = _make_service()

        result = await svc.ingest_batch(offline_files([data, data]), ['/tmp/x.jpg', '/tmp/y.jpg'])

        assert result.summary.successful == 1
        assert result.summary.duplicates == 1
        first, second = result.results
        assert first.status == 'success'
        assert second.status == 'duplicate'
        assert second.image_id == first.image_id
        assert first.image_id
        # Only one photo was ever stored for the two identical uploads.
        assert len(record_rows.photos) == 1

    @pytest.mark.asyncio
    async def test_in_batch_duplicate_keeps_its_own_source_identifier(self) -> None:
        """D3 follow-up: clients match results to request entries by
        source_identifier. The in-batch duplicate follower must carry its
        OWN source_identifier (not null, not the representative's) even
        though image_id points at the representative."""
        data = _jpeg_bytes(seed=8)
        svc, _, _ = _make_service()

        result = await svc.ingest_batch(
            offline_files([data, data]),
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
        self, record_rows: Record
    ) -> None:
        """Same requirement for the cross-batch dedup path (the photo was stored before this batch
        started)."""
        data = _jpeg_bytes(seed=9)
        svc, _, _ = _make_service()
        stored = await svc.ingest_one(offline_file(data), '/tmp/first.jpg')

        result = await svc.ingest_batch(
            offline_files([data]),
            ['/tmp/c.jpg'],
            source_identifiers=['req-c'],
        )

        [only] = result.results
        assert only.status == 'duplicate'
        assert only.image_id == stored.image_id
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


class TestEngineStageByKey:
    """The engine stage holds no bytes: the engine reads the file by its key, the front reads
    the capture, the content arrives hashed."""

    @pytest.mark.asyncio
    async def test_a_new_photo_goes_to_the_engine_by_key_and_its_capture_to_the_front(
        self, tmp_path: Path, photo_front: PhotoFront, record_rows: Record
    ) -> None:
        svc, _os, engine, photo, names = _engine_photo(tmp_path, photo_front, 'a.jpg', 1)
        result = await svc.ingest_one(photo, '/library/a.jpg')
        assert result.status == 'success'
        assert result.imohash == photo.content.imohash
        assert names == [wire.SOURCE, wire.PLAN, wire.DERIVED]
        assert len(engine.calls) == 1
        assert photo_front.calls == [('capture', [photo.key])]
        assert record_rows.captures == []  # the front read nothing: the ledger says so
        [entry] = [e for e in record_rows.ledger if e.kind == 'capture_parser']
        assert (entry.state, entry.reason) == ('failed', 'unavailable')

    @pytest.mark.asyncio
    async def test_a_duplicate_is_answered_without_the_engine_or_a_capture_read(
        self, tmp_path: Path, photo_front: PhotoFront, record_rows: Record
    ) -> None:
        svc, _os, engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 2)
        first = await svc.ingest_one(photo, '/library/a.jpg')
        engine.calls.clear()
        photo_front.calls.clear()
        result = await svc.ingest_one(photo, '/library/b.jpg')
        assert (result.status, result.image_id) == ('duplicate', first.image_id)
        assert engine.calls == []
        assert photo_front.calls == []

    @pytest.mark.asyncio
    async def test_a_capture_the_front_reads_is_stored_with_the_photo(
        self, tmp_path: Path, photo_front: PhotoFront, record_rows: Record
    ) -> None:
        svc, _os, _engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 3)
        photo_front.captures[photo.key] = CaptureMetadata(
            exif_status='ok', taken_local='2024-03-05T14:22:11', camera_make='Acme'
        )
        result = await svc.ingest_one(photo, '/library/a.jpg')
        [stored] = record_rows.captures
        assert stored['photo_key'] == record_rows.photo_keys[result.image_id]
        assert (stored['exif_status'], stored['camera_make']) == ('ok', 'Acme')

    @pytest.mark.asyncio
    async def test_a_failed_capture_read_is_an_unknown_capture_like_an_exiftool_outage(
        self, tmp_path: Path, photo_front: PhotoFront, record_rows: Record
    ) -> None:
        svc, _os, _engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 4)
        photo_front.captures[photo.key] = PhotoPathError(photo.key, 'failed', 'exiftool down')
        result = await svc.ingest_one(photo, '/library/a.jpg')
        assert result.status == 'success'
        assert record_rows.captures == []
        [entry] = [e for e in record_rows.ledger if e.kind == 'capture_parser']
        assert (entry.state, entry.reason) == ('failed', 'unavailable')

    @pytest.mark.asyncio
    async def test_a_file_the_front_cannot_read_fails_the_photo(
        self, tmp_path: Path, photo_front: PhotoFront, record_rows: Record
    ) -> None:
        svc, _os, _engine, photo, _names = _engine_photo(tmp_path, photo_front, 'a.jpg', 5)
        photo_front.captures[photo.key] = PhotoPathError(photo.key, 'not_readable', 'denied')
        result = await svc.ingest_one(photo, '/library/a.jpg')
        assert (result.status, result.error_kind) == ('failed', 'decode_failed')
        assert record_rows.photos == {}


class _Batch:
    """The service as ``ingest_landed`` sees it: one batch call."""

    def __init__(self) -> None:
        self.batches: list[tuple[list[Any], list[str], dict[str, Any]]] = []

    async def ingest_batch(self, files: Any, paths: Any, **kw: Any) -> BatchIngestResult:
        self.batches.append((list(files), list(paths), kw))
        results = [
            IngestResult(status='success', image_id=f'id-{i}', image_path=p)
            for i, p in enumerate(paths)
        ]
        results[1] = IngestResult(status='duplicate', image_id='id-0', image_path=paths[1])
        return BatchIngestResult(results=results, summary=IngestSummary())


class TestIngestLanded:
    @pytest.mark.asyncio
    async def test_files_in_results_in_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        readded: list[tuple[uuid.UUID, list[str]]] = []

        async def _readd(project: uuid.UUID, shas_hex: Sequence[str]) -> int:
            readded.append((project, list(shas_hex)))
            return 0

        monkeypatch.setattr(upload_ingest, 'readd', _readd)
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
            'client_metadata': None,
        }
        assert [r.image_path for r in result.results] == ['/s/a', '/s/b', '/s/c']
        [(project, shas)] = readded
        assert isinstance(project, uuid.UUID)
        assert shas == ['f' * 64] * 3
