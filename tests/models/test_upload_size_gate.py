"""``POST /models/upload`` refuses a file over its cap from ``UploadFile.size`` before reading a byte of it."""

from __future__ import annotations

import io

import pytest
from fastapi import UploadFile

from src.core.upload_limits import UploadTooLargeError
from src.routers import models_export


class _Unread(io.BytesIO):
    """A body that must never be read."""

    def read(self, *_args: object) -> bytes:
        raise AssertionError('the body was read before its size was checked')


@pytest.mark.asyncio
async def test_a_file_over_the_cap_is_refused_without_reading_it() -> None:
    upload = UploadFile(_Unread(), size=models_export.MAX_FILE_SIZE_BYTES + 1, filename='plates.pt')

    with pytest.raises(UploadTooLargeError) as refused:
        await models_export.upload_model(
            upload, purpose='wheels', triton_name=None, max_batch=32, auto_load=True
        )

    assert refused.value.cap_mb == models_export.MAX_FILE_SIZE_MB


@pytest.mark.asyncio
async def test_a_file_at_the_cap_is_not_refused_for_its_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The size gate is a strict greater-than: the next refusal here is the worker check, past the gate."""

    class StopError(Exception):
        pass

    async def no_worker() -> None:
        raise StopError

    monkeypatch.setattr(models_export, '_require_worker', no_worker)
    upload = UploadFile(
        io.BytesIO(b'x' * models_export.MIN_PT_BYTES),
        size=models_export.MAX_FILE_SIZE_BYTES,
        filename='plates.pt',
    )

    with pytest.raises(StopError):
        await models_export.upload_model(
            upload, purpose='wheels', triton_name=None, max_batch=32, auto_load=True
        )
