"""The pinned pairs of ``GET /near_duplicates/decisions`` under the exclusion rules (audit M1): a pair
with a member outside the view is not served, since its ids and thumbnails would show a hidden
photo. Offline: the reads are stubbed."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos import duplicate_verdicts as verdicts
from src.services.library.exclusion_filters import ViewFilter
from src.services.near_duplicates import status as service
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest


A, B, C = (uuid.UUID(int=i).hex for i in (1, 2, 3))
KEYS = {A: 11, B: 12, C: 13}


def _pin(n: int, first: str, second: str) -> verdicts.VerdictRow:
    return verdicts.VerdictRow(
        n, uuid.UUID(int=100 + n), 'image', first, second, 'same', 'human:api',
        dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )  # fmt: skip


def _stub(monkeypatch: pytest.MonkeyPatch, view: ViewFilter) -> None:
    @contextlib.asynccontextmanager
    async def tx(_s: object, _p: object) -> Any:
        yield

    async def page(*_a: Any, **_k: Any) -> list[verdicts.VerdictRow]:
        return [_pin(3, A, B), _pin(2, B, C), _pin(1, A, C)]

    async def the_view(_s: object, _p: object) -> ViewFilter:
        return view

    async def keys(_s: object, _p: object, ids: Any) -> dict[str, int]:
        return {i: KEYS[i] for i in ids}

    async def visible(_s: object, _p: object, level: str, members: list[int]) -> set[int]:
        assert level == 'image'
        return set(members) - {KEYS[A]}

    async def cache_keys(_s: object, _p: object, _level: str, ids: Any) -> dict[str, str]:
        return dict.fromkeys(ids, 'aaaaaaaaaaaa')

    async def is_library(_s: object, _p: object) -> bool:
        return True

    async def nothing_trashed(_s: object, _p: object, _level: str, _ids: Any) -> set[str]:
        return set()

    monkeypatch.setattr(service, 'project_tx', tx)
    monkeypatch.setattr(service.photo_state, 'is_library', is_library)
    monkeypatch.setattr(service.member_views, 'cache_keys', cache_keys)
    monkeypatch.setattr(service.library_hidden, 'hidden_wire_ids', nothing_trashed)
    monkeypatch.setattr(service.verdicts, 'page_verdicts', page)
    monkeypatch.setattr(service, 'view_filter', the_view)
    monkeypatch.setattr(service.photos, 'photo_keys_by_image_id', keys)
    monkeypatch.setattr(service, 'visible_members', visible)


def _served(level: Any = None) -> list[tuple[str, str]]:
    page = asyncio.run(
        service.decisions(
            fake_session(),
            uuid.UUID(int=9),
            level=level,
            member_id=None,
            cursor=None,
            limit=10,
        )
    )
    return [(d.a_id, d.b_id) for d in page.items]


def test_a_pinned_pair_with_a_hidden_member_is_not_served(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, ViewFilter(where=('s.x',), params={}))
    assert _served() == [(B, C)]


def test_every_pinned_pair_is_served_while_no_rule_hides(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, ViewFilter())
    assert _served() == [(A, B), (B, C), (A, C)]


def test_a_pair_with_a_member_that_is_gone_is_kept_with_no_picture_for_that_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub(monkeypatch, ViewFilter())

    async def cache_keys_without_c(_s: object, _p: object, _l: str, ids: Any) -> dict[str, str]:
        return {i: 'aaaaaaaaaaaa' for i in ids if i != C}

    monkeypatch.setattr(service.member_views, 'cache_keys', cache_keys_without_c)
    page = asyncio.run(
        service.decisions(
            fake_session(),
            uuid.UUID(int=9),
            level=None,
            member_id=None,
            cursor=None,
            limit=10,
        )
    )
    pictures = {(d.a_id, d.b_id): (d.a_thumbnail_url, d.b_thumbnail_url) for d in page.items}
    assert list(pictures) == [(A, B), (B, C), (A, C)]  # the person's history is not shortened
    assert all(url is not None for url in pictures[(A, B)])
    assert pictures[(B, C)][0] is not None
    assert pictures[(B, C)][1] is None
    assert pictures[(A, C)][1] is None
