"""The crops list refuses a text search while the mode of text on an object is off for a profile that
marks its regions as identity text: 400 ``identity_text_off``, before any reading is looked up."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest
from fastapi import HTTPException

from src.domain.item_filter import ItemFilter
from src.routers.curation import _crop_params
from src.routers.curation._crop_params import CropBrowse, resolved_crop_filter
from src.services.curation import identity_text_mode


PROJECT = uuid.UUID(int=77)
REF = f'{uuid.UUID(int=1)}:b1'


class _Spy:
    """Where the gate looked: the mode reads and the lookups of a box's text."""

    def __init__(self) -> None:
        self.mode_reads = 0
        self.lookups = 0


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> _Spy:
    seen = _Spy()

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def same_text_key(_session: Any, _project: Any, _ref: str) -> str:
        seen.lookups += 1
        return 'QW3RT7YU1OP9'

    monkeypatch.setattr(identity_text_mode, 'project_tx', tx)
    monkeypatch.setattr(_crop_params, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(_crop_params, 'same_text_key', same_text_key)
    return seen


def _mode(monkeypatch: pytest.MonkeyPatch, spy: _Spy, mode: str, *, marked: bool) -> None:
    async def project_mode(_session: Any, _project: Any) -> str:
        spy.mode_reads += 1
        return mode

    monkeypatch.setattr(identity_text_mode, 'project_mode', project_mode)

    async def region_text_marked(_session: Any, _project: Any) -> bool:
        return marked

    monkeypatch.setattr(identity_text_mode, 'region_text_marked', region_text_marked)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('browse', 'item_filter'),
    [
        (CropBrowse(region_text='QW3RT7YU1OP9'), ItemFilter()),
        (CropBrowse(same_text_as=REF), ItemFilter()),
        (CropBrowse(), ItemFilter(region_text='QW3RT7YU1OP9')),
    ],
    ids=['region_text', 'same_text_as', 'filter_region_text'],
)
async def test_a_text_search_is_refused_while_off_for_identity_text(
    monkeypatch: pytest.MonkeyPatch, spy: _Spy, browse: CropBrowse, item_filter: ItemFilter
) -> None:
    _mode(monkeypatch, spy, 'off', marked=True)

    with pytest.raises(HTTPException) as caught:
        await resolved_crop_filter(object(), item_filter, browse)  # type: ignore[arg-type]

    assert caught.value.status_code == 400
    assert isinstance(caught.value.detail, dict)
    assert caught.value.detail['error'] == 'identity_text_off'
    assert spy.lookups == 0


@pytest.mark.asyncio
async def test_a_text_search_runs_while_raw(monkeypatch: pytest.MonkeyPatch, spy: _Spy) -> None:
    _mode(monkeypatch, spy, 'raw', marked=True)

    found = await resolved_crop_filter(object(), ItemFilter(), CropBrowse(same_text_as=REF))  # type: ignore[arg-type]

    assert (found.region_text, found.region_text_match) == ('QW3RT7YU1OP9', 'exact')


@pytest.mark.asyncio
async def test_a_profile_that_is_not_identity_text_is_searched_whatever_the_mode(
    monkeypatch: pytest.MonkeyPatch, spy: _Spy
) -> None:
    _mode(monkeypatch, spy, 'off', marked=False)

    found = await resolved_crop_filter(object(), ItemFilter(), CropBrowse(region_text='AB-12'))  # type: ignore[arg-type]

    assert found.region_text == 'AB-12'


@pytest.mark.asyncio
async def test_a_list_with_no_text_filter_reads_no_mode(
    monkeypatch: pytest.MonkeyPatch, spy: _Spy
) -> None:
    _mode(monkeypatch, spy, 'off', marked=True)

    await resolved_crop_filter(object(), ItemFilter(), CropBrowse())  # type: ignore[arg-type]

    assert spy.mode_reads == 0
