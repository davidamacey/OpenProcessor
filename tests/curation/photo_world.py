"""The photo list routes over a scripted service: the route's own work (parameters, errors, the
wire envelope) without a database. What the statements return is the database tests'
(``tests/db/test_photo_reads.py``)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from curation.paging_fakes import PagingOpenSearch, crops_client
from src.schemas.curation.images import ImageCard, ImageCounts, ImageLocate, ImagePage
from src.schemas.curation.views import HiddenCounts
from src.services.curation.image_view import SORT_OPTIONS


if TYPE_CHECKING:
    import pytest
    from fastapi.testclient import TestClient

BASE = '/curation/projects/default'


def card(n: int, *, items: int = 2, unlabeled: int = 1) -> ImageCard:
    return ImageCard(
        image_id=f'{n:032x}',
        file_name=f'IMG_{n:04d}.jpg',
        thumbnail_url=f'/curation/projects/default/images/{n:032x}/thumbnail',
        width=640,
        height=480,
        source='disk',
        indexed_at='2026-09-01T00:00:00',
        taken_at=None,
        has_location=False,
        counts=ImageCounts(
            items=items, labeled=items - unlabeled, validated=0, unlabeled=unlabeled, in_holdout=0
        ),
        near_dup=None,
        boxes=[],
        boxes_truncated=False,
    )


def page(cards: list[ImageCard], **over: Any) -> ImagePage:
    base: dict[str, Any] = {
        'items': cards,
        'next_cursor': None,
        'total': len(cards),
        'limit': 60,
        'sort_applied': 'indexed_at:desc',
        'sort_options': SORT_OPTIONS,
        'hidden': HiddenCounts(test_holdout=0, excluded=0),
    }
    return ImagePage(**(base | over))


def located(n: int, **over: Any) -> ImageLocate:
    base: dict[str, Any] = {
        'image_id': f'{n:032x}',
        'in_view': True,
        'index': 3,
        'total': 9,
        'cursor_before': 'b',
        'cursor_after': 'a',
        'previous_image_id': None,
        'reason': None,
        'reason_message': None,
    }
    return ImageLocate(**(base | over))


@dataclass
class ScriptedImages:
    """What the photo list calls answer, and what they were asked."""

    page: ImagePage | Exception = field(default_factory=lambda: page([]))
    location: ImageLocate | Exception = field(default_factory=lambda: located(1))
    page_calls: list[Any] = field(default_factory=list)
    locate_calls: list[Any] = field(default_factory=list)
    policies: list[str] = field(default_factory=list)
    policy: str = 'store'


def script_images(monkeypatch: pytest.MonkeyPatch, script: ScriptedImages) -> None:
    """Replace the photo list's service calls with ``script``, in every module that imported them;
    the caller supplies the app and its session override."""
    from src.routers.curation import images_view, table_view as table_route
    from src.services.curation import table_view as table_service

    async def image_page(_session: Any, q: Any, policy: str) -> ImagePage:
        script.page_calls.append(q)
        script.policies.append(policy)
        if isinstance(script.page, Exception):
            raise script.page
        return script.page

    async def locate_image(_session: Any, q: Any, policy: str, image_id: str) -> ImageLocate:
        script.locate_calls.append((q, image_id))
        script.policies.append(policy)
        if isinstance(script.location, Exception):
            raise script.location
        return script.location

    async def policy() -> str:
        return script.policy

    monkeypatch.setattr(images_view, 'image_page', image_page)
    monkeypatch.setattr(images_view, 'locate_image', locate_image)
    monkeypatch.setattr(table_service, 'image_page', image_page)
    for module in (images_view, table_route):
        monkeypatch.setattr(module, 'get_location_policy', policy)
    monkeypatch.setattr(table_route, 'current_project_id', lambda: uuid.UUID(int=77))


def images_client(monkeypatch: pytest.MonkeyPatch, script: ScriptedImages) -> TestClient:
    from src.core.db_session import get_db

    script_images(monkeypatch, script)
    client = crops_client(PagingOpenSearch({}), monkeypatch)

    async def no_session() -> Any:
        yield object()

    client.app.dependency_overrides[get_db] = no_session
    return client
