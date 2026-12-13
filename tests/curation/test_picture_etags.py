"""A photo edited in place keeps its id and its path: the ETag of a ``no-cache`` crop answer names the
photo's content, so the edited photo is a new body and an unchanged one a 304."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from src.routers.curation import images
from src.services.curation.derived_files import DerivedPhoto


BOX = [0.1, 0.2, 0.5, 0.6]
BEFORE, AFTER = 'aaaaaaaaaaaa', 'bbbbbbbbbbbb'


@dataclass
class Scene:
    """The photo's content now, and the ETag of each answer sent so far."""

    content: str = BEFORE
    etags: list[str] = field(default_factory=list)

    def edit(self) -> None:
        self.content = AFTER


@pytest.fixture
def scene(monkeypatch: pytest.MonkeyPatch) -> Scene:
    """The same path and box every time; only the photo's content key changes."""
    state = Scene()

    async def crop(_session: Any, _crop_id: str) -> Any:
        photo = DerivedPhoto('a' * 32, '/same/path.jpg', cache_key=state.content)
        return photo, list(BOX), (400, 300), 1

    async def region_box(*_a: Any) -> list[float]:
        return list(BOX)

    @contextlib.asynccontextmanager
    async def transaction(*_a: Any) -> Any:
        yield

    async def plates_shown(*_a: Any) -> bool:
        return False

    async def send_derived(
        key: Any, _path: Any, headers: dict[str, str], *_a: Any, **_k: Any
    ) -> Any:
        key.close()  # the store key is a coroutine the real sender awaits
        state.etags.append(headers['ETag'])
        return SimpleNamespace()

    monkeypatch.setattr(images, 'project_tx', transaction)
    monkeypatch.setattr(images, 'plate_crops_covered', plates_shown)
    monkeypatch.setattr(images, '_crop', crop)
    monkeypatch.setattr(images, 'find_region_box', region_box)
    monkeypatch.setattr(images, 'current_project_id', lambda: None)
    monkeypatch.setattr(images, 'send_derived', send_derived)
    return state


@pytest.mark.asyncio
async def test_a_preview_has_a_new_etag_once_the_photo_is_edited_in_place(scene: Scene) -> None:
    request: Any = SimpleNamespace(headers={})
    await images.crop_context_preview('c', request, None)  # type: ignore[arg-type]
    await images.crop_context_preview('c', request, None)  # type: ignore[arg-type]
    scene.edit()
    await images.crop_context_preview('c', request, None)  # type: ignore[arg-type]
    before, again, after = scene.etags
    assert before == again
    assert after != before


@pytest.mark.asyncio
async def test_a_region_thumbnail_has_a_new_etag_once_the_photo_is_edited_in_place(
    scene: Scene,
) -> None:
    request: Any = SimpleNamespace(headers={})
    await images.crop_region_thumbnail('c', request, None, box_id='b1')  # type: ignore[arg-type]
    scene.edit()
    await images.crop_region_thumbnail('c', request, None, box_id='b1')  # type: ignore[arg-type]
    before, after = scene.etags
    assert after != before
