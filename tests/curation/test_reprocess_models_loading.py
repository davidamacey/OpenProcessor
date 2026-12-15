"""An engine that cannot take photos because the models are loading fails no photo.

The reprocess pass used to count every image of a chunk ``failed`` (embed), every photo
(detect) and stamp the open-vocabulary ledger ``failed`` when the engine answered "not ready". That
is a fact about the engine, not the photos: the error now leaves the pass, and the caller refuses
(503) or waits (``retry_while_models_load``).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast

import pytest

from curation.test_reprocess_embed_overlap import IDS, _Pass
from src.core.exceptions import EngineUnavailableError
from src.db.repos.rerun_reads import StoredPhoto
from src.services.curation import reprocess_images, reprocess_open_vocab
from src.services.curation.ingest import CurationIngestService
from src.services.curation.open_vocab_run import GateContext, SegmentImage
from src.services.curation.reprocess_embed_spec import EmbedSpec
from src.services.curation.reprocess_models import ReprocessScopeResult
from src.services.detection.open_vocab_set import OpenVocabSet
from tests._fake_args import fake_as


class _NotReady(_Pass):
    async def reembed_items(self, _pe: Any, targets: list[str], **_kw: Any) -> dict:
        raise EngineUnavailableError('the image engine is not ready; retry later')


@pytest.mark.asyncio
async def test_an_embed_pass_over_an_engine_that_is_not_ready_raises_and_counts_no_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _NotReady(monkeypatch)
    service = SimpleNamespace(pe_encoder=object())
    with pytest.raises(EngineUnavailableError, match='not ready'):
        await reprocess_images.process_images(
            fake_as(CurationIngestService, service),
            scopes=['embed'],
            image_ids=IDS,
            embed=EmbedSpec(parts=['crop']),
        )


@pytest.mark.asyncio
async def test_a_real_embed_error_still_counts_the_chunk_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _Pass(monkeypatch, fail_chunk=0)
    p.release.set()
    service = SimpleNamespace(pe_encoder=object())
    [res], _ = await reprocess_images.process_images(
        fake_as(CurationIngestService, service),
        scopes=['embed'],
        image_ids=IDS,
        embed=EmbedSpec(parts=['crop']),
    )
    assert res.failed == 2


def _photos(n: int) -> list[Any]:
    return [SimpleNamespace(image_id=f'i{k}', photo_key=k) for k in range(n)]


@pytest.fixture
def detect_db(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield None

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    async def protected(*_a: Any) -> dict:
        return {}

    async def locked(*_a: Any) -> int:
        return 0

    monkeypatch.setattr(reprocess_images, 'current_project_id', lambda: 'p')
    monkeypatch.setattr(reprocess_images, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(reprocess_images, 'project_tx', tx)
    monkeypatch.setattr(reprocess_images, 'protected_by_models', protected)
    monkeypatch.setattr(reprocess_images, 'count_locked_on_photos', locked)


@pytest.mark.asyncio
async def test_a_detect_chunk_over_an_engine_that_is_not_ready_raises_and_counts_no_failure(
    monkeypatch: pytest.MonkeyPatch, detect_db: None
) -> None:
    async def redetect(_service: Any, _photo: Any) -> dict:
        raise EngineUnavailableError('the image engine is not ready; retry later')

    monkeypatch.setattr(reprocess_images, 'redetect_image', redetect)
    res = ReprocessScopeResult(scope='detect')
    with pytest.raises(EngineUnavailableError):
        await reprocess_images._detect_chunk(
            fake_as(CurationIngestService, object()), _photos(3), res, set()
        )
    assert res.failed == 0


@pytest.mark.asyncio
async def test_a_photo_the_engine_cannot_read_still_counts_failed(
    monkeypatch: pytest.MonkeyPatch, detect_db: None
) -> None:
    async def redetect(_service: Any, _photo: Any) -> dict:
        raise ValueError('the stored photo is not readable')

    monkeypatch.setattr(reprocess_images, 'redetect_image', redetect)
    res = ReprocessScopeResult(scope='detect')
    await reprocess_images._detect_chunk(
        fake_as(CurationIngestService, object()), _photos(3), res, set()
    )
    assert res.failed == 3


@pytest.mark.asyncio
async def test_open_vocab_does_not_stamp_a_photo_failed_when_the_engine_is_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamped: list[str] = []

    async def run_image(*_a: Any, **_kw: Any) -> Any:
        raise EngineUnavailableError('the image engine is not ready; retry later')

    async def stamp(_self: Any, _photo: Any, status: str, *_a: Any) -> None:
        stamped.append(status)

    monkeypatch.setattr(reprocess_open_vocab, 'run_open_vocab_image', run_image)
    monkeypatch.setattr(reprocess_open_vocab.OpenVocabPass, '_stamp', stamp)
    run = reprocess_open_vocab.OpenVocabPass(
        fake_as(OpenVocabSet, object()),
        1,
        cast('SegmentImage', object()),
        ReprocessScopeResult(scope='open_vocab'),
        fake_as(GateContext, object()),
    )
    with pytest.raises(EngineUnavailableError):
        await run.run_image(
            fake_as(CurationIngestService, object()),
            fake_as(StoredPhoto, SimpleNamespace(image_id='i')),
        )
    assert stamped == []
    assert run.result.failed == 0


@pytest.mark.asyncio
async def test_open_vocab_still_stamps_a_photo_failed_for_its_own_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamped: list[str] = []

    async def run_image(*_a: Any, **_kw: Any) -> Any:
        raise ValueError('the photo is not readable')

    async def stamp(_self: Any, _photo: Any, status: str, *_a: Any) -> None:
        stamped.append(status)

    monkeypatch.setattr(reprocess_open_vocab, 'run_open_vocab_image', run_image)
    monkeypatch.setattr(reprocess_open_vocab.OpenVocabPass, '_stamp', stamp)
    run = reprocess_open_vocab.OpenVocabPass(
        fake_as(OpenVocabSet, object()),
        1,
        cast('SegmentImage', object()),
        ReprocessScopeResult(scope='open_vocab'),
        fake_as(GateContext, object()),
    )
    await run.run_image(
        fake_as(CurationIngestService, object()),
        fake_as(StoredPhoto, SimpleNamespace(image_id='i')),
    )
    assert stamped == ['failed']
    assert run.result.failed == 1
