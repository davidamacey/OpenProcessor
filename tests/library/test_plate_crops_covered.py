"""A plate crop is the covered subject whole, so it is withheld like a face crop while the in-app action of plates draws
something over it (plan 15 section 4.2): the groups of plate text carry no thumbnail and the crop route answers 404.
No database, no engine."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.plate_text_groups import GroupRow, RepresentativeRow
from src.routers.curation import images
from src.services.curation import plate_text_groups
from src.services.privacy import cover_redaction as covers


PROJECT = uuid.UUID(int=8)
CROP = uuid.UUID(int=9)


def _stub_world(
    monkeypatch: pytest.MonkeyPatch, styles: dict[str, str], *, marked: bool
) -> list[str]:
    asked: list[str] = []

    async def surface(*_a: Any) -> dict[str, str]:
        asked.append('styles')
        return styles

    async def is_marked(*_a: Any) -> bool:
        asked.append('marked')
        return marked

    monkeypatch.setattr(covers, 'surface_styles', surface)
    monkeypatch.setattr(covers, 'region_text_marked', is_marked)
    return asked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('styles', 'marked', 'expected'),
    [
        ({'plate': 'blur'}, True, True),
        ({'plate': 'cover'}, True, True),
        ({'plate': 'cover'}, False, False),
        ({'face': 'blur'}, True, False),
        ({}, True, False),
    ],
)
async def test_plate_crops_are_covered_only_for_plate_text_while_the_plate_action_draws_something(
    monkeypatch: pytest.MonkeyPatch, styles: dict[str, str], marked: bool, expected: bool
) -> None:
    _stub_world(monkeypatch, styles, marked=marked)
    assert await covers.plate_crops_covered(None, PROJECT) is expected  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_nothing_is_asked_about_the_project_while_plates_are_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _stub_world(monkeypatch, {}, marked=True)
    await covers.plate_crops_covered(None, PROJECT)  # type: ignore[arg-type]
    assert asked == ['styles']


def _group(*, covered: bool) -> Any:
    row = GroupRow(
        'AB12CD', 3, dt.datetime(2026, 1, 1, tzinfo=dt.UTC), dt.datetime(2026, 1, 2, tzinfo=dt.UTC)
    )
    rep = RepresentativeRow('AB12CD', CROP, 'b0', [0.1, 0.1, 0.2, 0.2])
    return plate_text_groups._group(row, rep, '/curation/projects/p', 'k1', covered=covered)


def test_a_group_carries_its_plate_crop_only_while_plates_are_shown() -> None:
    shown = _group(covered=False).representative
    assert shown.thumbnail_url is not None
    assert 'region_thumbnail' in shown.thumbnail_url
    held = _group(covered=True).representative
    assert (held.thumbnail_url, held.same_text_as) == (None, shown.same_text_as)


def _route_world(monkeypatch: pytest.MonkeyPatch, *, covered: bool) -> list[str]:
    looked: list[str] = []

    @contextlib.asynccontextmanager
    async def transaction(*_a: Any) -> Any:
        yield None

    async def is_covered(*_a: Any) -> bool:
        return covered

    async def crop(*_a: Any) -> Any:
        looked.append('crop')
        raise LookupError

    monkeypatch.setattr(images, 'project_tx', transaction)
    monkeypatch.setattr(images, 'plate_crops_covered', is_covered)
    monkeypatch.setattr(images, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(images, '_crop', crop)
    return looked


@pytest.mark.asyncio
async def test_the_crop_route_refuses_a_plate_crop_before_it_looks_for_the_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked = _route_world(monkeypatch, covered=True)
    request: Any = SimpleNamespace(headers={})
    with pytest.raises(RequestRejectedError) as refused:
        await images.crop_region_thumbnail(CROP.hex, request, None, box_id='b0')  # type: ignore[arg-type]
    assert refused.value.status_code == 404
    assert looked == []


@pytest.mark.asyncio
async def test_the_crop_route_goes_on_to_the_crop_while_plates_are_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked = _route_world(monkeypatch, covered=False)
    request: Any = SimpleNamespace(headers={})
    with pytest.raises(LookupError):
        await images.crop_region_thumbnail(CROP.hex, request, None, box_id='b0')  # type: ignore[arg-type]
    assert looked == ['crop']
