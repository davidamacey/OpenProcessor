"""The byte-upload client against a server whose engine refuses it (a wrong engine secret): it stops at once,
says why, and counts no photo as failed."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import httpx

from scripts.curation.ingest_upload import Counters, UploadConfig, UploadRunner
from src.config.engine_client import REFUSED_MESSAGE
from src.schemas.curation.config_common import error_body


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_a_refused_sign_in_stops_the_whole_upload(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    posted: list[str] = []

    def server(request: httpx.Request) -> httpx.Response:
        posted.append(request.url.path)
        detail = error_body('engine_credentials_refused', REFUSED_MESSAGE)
        return httpx.Response(503, json={'detail': detail, 'request_id': 'r'})

    photos = [tmp_path / f'{i}.jpg' for i in range(6)]
    for photo in photos:
        photo.write_bytes(b'\xff\xd8 not read by the fake server')
    failed_log = tmp_path / 'failed.jsonl'
    cfg = UploadConfig(
        api_base='http://api/curation/projects/p',
        batch_size=1,
        submit_concurrency=1,
        queue_size=1,
        path_lookup=False,
        retry_backoff_s=0.0,
        failed_log=failed_log,
    )

    async def run() -> Counters:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            return await asyncio.wait_for(UploadRunner(cfg, client).run(photos), 30)

    counts = asyncio.run(run())
    assert len(posted) == 1
    assert (counts.failed, counts.uploaded) == (0, 0)
    assert counts.engine_refused == REFUSED_MESSAGE
    assert not failed_log.exists()
    assert [
        r
        for r in caplog.records
        if r.levelno == logging.ERROR and REFUSED_MESSAGE in r.getMessage()
    ]
