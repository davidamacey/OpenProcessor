"""The images a queued region-verify batch staged are deleted when its job ends, on success and
on failure (the periodic sweep only catches batches whose job never ran)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.curation_accessors import base_curation_config
from src.services.curation import vlm_batch
from src.tasks import trigger


if TYPE_CHECKING:
    from pathlib import Path


class _Ctx:
    job_id = 'j'
    kind = 'vlm_verify_region_batch'
    project_slug = 'p'

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params


@pytest.fixture
def staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    cfg = replace(base_curation_config(), state_dir=tmp_path / 'state')
    monkeypatch.setattr(vlm_batch, 'base_curation_config', lambda: cfg)

    async def record(_ctx: object) -> str:
        return 'record'

    @contextmanager
    def bind(_ctx: object, _record: object):
        yield

    async def labeler(*_a: object, **_k: object) -> str:
        return 'labeler'

    monkeypatch.setattr(trigger, 'project_record', record)
    monkeypatch.setattr(trigger, 'bound_job_project', bind)
    monkeypatch.setattr(trigger, '_labeler', labeler)
    return vlm_batch.stage_images('b1', [b'one', b'two'])


def _left() -> list[str]:
    return vlm_batch.staging_store().list_prefix(vlm_batch.staging_prefix('b1'))


@pytest.mark.asyncio
async def test_the_staged_images_are_gone_after_a_finished_job(
    staged: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def verify(_labeler: object, _items: object) -> dict[str, Any]:
        assert len(_left()) == 2  # the handler still has them while it runs
        return {'verdicts': []}

    monkeypatch.setattr(vlm_batch, 'run_verify_region_batch', verify)
    result = await trigger.vlm_verify_region_batch(_Ctx({'batch_id': 'b1', 'items': staged}))  # type: ignore[arg-type]
    assert result == {'verdicts': []}
    assert _left() == []


@pytest.mark.asyncio
async def test_the_staged_images_are_gone_after_a_failed_job(
    staged: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def verify(_labeler: object, _items: object) -> dict[str, Any]:
        raise RuntimeError('endpoint down')

    monkeypatch.setattr(vlm_batch, 'run_verify_region_batch', verify)
    with pytest.raises(RuntimeError, match='endpoint down'):
        await trigger.vlm_verify_region_batch(_Ctx({'batch_id': 'b1', 'items': staged}))  # type: ignore[arg-type]
    assert _left() == []
