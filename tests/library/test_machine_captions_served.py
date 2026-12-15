"""What the photo detail serves of a machine caption (plan 23 card F18a), without a database: the caption and the
label of the model that wrote it while the library's switch is on, nothing while it is off or the photo has none, and
never the person's own caption in its place."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos import photo_machine_captions as repo
from src.schemas.curation.library_photo_detail import PhotoDetail
from src.services.library import captions, settings
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID(int=3)


def _serve(monkeypatch: pytest.MonkeyPatch, *, stored: tuple[str, str] | None, on: bool) -> Any:
    reads: list[int] = []

    async def values(_session: Any, _project: uuid.UUID) -> Any:
        return settings.values_of({'machine_captions': on})

    async def caption_of(_session: Any, _project: uuid.UUID, key: int) -> tuple[str, str] | None:
        reads.append(key)
        return stored

    monkeypatch.setattr(captions.settings, 'read_values', values)
    monkeypatch.setattr(captions.repo, 'caption_of', caption_of)
    return asyncio.run(captions.served_caption(fake_session(), PROJECT, 11)), reads


def test_the_caption_and_its_model_are_served_while_the_switch_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served, reads = _serve(monkeypatch, stored=('a dog on a beach', 'Qwen3-VL-4B'), on=True)
    assert served == ('a dog on a beach', 'Qwen3-VL-4B')
    assert reads == [11]


def test_nothing_is_served_while_the_switch_is_off_and_the_table_is_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served, reads = _serve(monkeypatch, stored=('a dog on a beach', 'Qwen3-VL-4B'), on=False)
    assert served == (None, None)
    assert reads == []


def test_a_photo_with_no_caption_serves_none(monkeypatch: pytest.MonkeyPatch) -> None:
    served, _ = _serve(monkeypatch, stored=None, on=True)
    assert served == (None, None)


def test_the_detail_carries_the_caption_apart_from_the_persons_own() -> None:
    fields = PhotoDetail.model_fields
    assert fields['machine_caption'].default is None
    assert fields['machine_caption_model'].default is None
    assert 'caption' in fields
    assert repo.caption_of is not None
