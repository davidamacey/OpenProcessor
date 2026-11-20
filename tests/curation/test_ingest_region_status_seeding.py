"""Ingest seeds no region status: the region stage seeds its own work (lane S4a)."""

from __future__ import annotations

from typing import Any

import pytest
from _content_fake import offline_file

from curation.ingest_fakes import _jpeg_bytes, _make_service


pytestmark = pytest.mark.usefixtures('offline_photos')


# =============================================================================
# Region-status seeding — newly ingested items must reach the region worker
# =============================================================================


@pytest.fixture
def neutral_region_profile(monkeypatch: pytest.MonkeyPatch) -> Any:
    """No region profile configured (the OSS neutral default)."""
    from src.services.detection import profile_registry

    monkeypatch.delenv('OP_REGION_PROFILE', raising=False)
    profile_registry._reset_registry_for_tests()
    yield
    profile_registry._reset_registry_for_tests()


class TestRegionStatusSeeding:
    """Ingest writes the photo's objects and no region status, with a region profile active or
    not (the stage that seeds ``region_stage`` is lane S4a's)."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures('neutral_region_profile')
    async def test_neutral_default_writes_no_region_status(self, record_rows: Any) -> None:
        svc, _os, _ = _make_service()
        result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/photo.jpg')

        assert result.crops_created == 1
        assert result.n_region_queued == 0
        assert not any('region' in table for table, _row in record_rows.results)
        assert not any('region' in key for d in record_rows.detections for key in d)

    @pytest.mark.usefixtures('reference_region_profile')
    def test_ingest_response_reports_seeded_count(self) -> None:
        from src.routers.curation._common_models import batch_response
        from src.services.curation.ingest_models import BatchIngestResult, IngestResult

        batch = BatchIngestResult(
            results=[IngestResult(image_path='/a.jpg', n_crops=3, n_region_queued=2)]
        )
        [resp] = batch_response(batch, []).results
        assert resp.n_regions == 2
