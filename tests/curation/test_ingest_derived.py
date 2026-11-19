"""Ingest asks the engine to write the crops and the grid thumbnail; Python writes no crop file."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes
from src.core.exceptions import EngineUnavailableError
from src.services.curation.ingest_gpu_decode import (
    DERIVED_FAILED,
    EngineFailure,
    engine_failure_kind,
)
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE


if TYPE_CHECKING:
    from pathlib import Path


def _photo(tmp_path: Path, photo_front: Any, seed: int) -> tuple[Any, Any, Any, Any]:
    svc, os_fake, _triton, engine, sizes = engine_service(tmp_path)
    data = register(sizes, _jpeg_bytes((64, 48), seed=seed), (64, 48))
    return svc, os_fake, engine, photo_front.file(f'p{seed}.jpg', data)


@pytest.mark.asyncio
async def test_ingest_sends_derived_and_python_writes_no_crop_file(
    tmp_path: Path, photo_front: Any, record_rows: Any
) -> None:
    svc, _os_fake, engine, photo = _photo(tmp_path, photo_front, 1)
    result = await svc.ingest_one(photo, '/library/a.jpg')
    assert result.status == 'success'
    [call] = engine.calls
    spec = call['derived']
    assert spec.crops is True
    assert spec.renditions == ('grid_360',)
    assert spec.cuts == ()
    assert spec.image_id == result.image_id
    assert spec.project_key == 12
    assert result.n_crops == len(record_rows.items) >= 1
    assert not (tmp_path / 'crops').exists()


@pytest.mark.asyncio
async def test_a_photo_the_engine_could_not_write_files_for_fails_as_transient(
    tmp_path: Path, photo_front: Any
) -> None:
    svc, _os_fake, engine, photo = _photo(tmp_path, photo_front, 2)
    engine.status = DERIVED_FAILED
    with pytest.raises(EngineUnavailableError, match=DERIVED_FAILED):
        await svc.ingest_one(photo, '/library/b.jpg')


def test_derived_failed_is_an_engine_load_failure() -> None:
    assert engine_failure_kind(EngineFailure(DERIVED_FAILED, 'x')) == ERROR_KIND_ENGINE_UNAVAILABLE
