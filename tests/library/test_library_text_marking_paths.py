"""A library's text on an object follows the library's own marking rule on every path that reads the mode.

The rule is :func:`~src.services.curation.identity_text_mode.region_text_marked`: every region of a
library is identity text, whatever region profile the library has active (it may have one: the profile
documents are open to a library). The paths below once asked ``marks_identity_text(<active profile>)``
instead, so a library whose profile does not mark identity text kept reading, voting, searching and
serving text while its mode was ``off``. Each test sets the mode to ``off`` and gives the project a
profile that does not mark identity text; the library refuses and the workspace, whose profile is
what decides there, does not.
"""

from __future__ import annotations

import contextlib
import dataclasses
import uuid
from typing import Any

import pytest
from curation.test_wire_record import _record
from jobs_fakes import FakeJobContext

from scripts.curation.worker import bulk_writer
from src.config.detection_profile import DetectionProfile
from src.domain.item_filter import ItemFilter
from src.services.curation import (
    identity_text_groups as groups,
    identity_text_mode as mode_module,
    region_text_reread as reread,
    region_text_search as search,
    region_text_vote as vote,
    wire_record,
)
from src.services.curation.identity_text_mode import IdentityTextOffError, require_search_allowed


PROJECT = uuid.UUID(int=7)
PLAIN = dataclasses.replace(
    DetectionProfile(name='plain'), text_vote_method='aligned_vote', text_reader='ocr'
)
assert not PLAIN.identity_text


@pytest.fixture(params=['library', 'workspace'])
def kind(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """The project's kind, as the one read of ``projects.kind`` answers it; the mode is ``off`` and the
    active profile is the plain one, which does not mark identity text."""

    async def is_library(_session: Any, _project: uuid.UUID) -> bool:
        return request.param == 'library'

    async def off(_session: Any, _project: uuid.UUID) -> str:
        return 'off'

    async def profile(_session: Any, _project: uuid.UUID) -> DetectionProfile:
        return PLAIN

    monkeypatch.setattr(mode_module, 'is_library', is_library)
    monkeypatch.setattr(mode_module, 'project_mode', off)
    for module in (vote, reread, search, groups, bulk_writer):
        monkeypatch.setattr(module, 'project_mode', off)
    monkeypatch.setattr('src.services.record.context.active_region_profile', profile)
    return str(request.param)


@pytest.mark.asyncio
async def test_the_vote_plans_nothing_for_a_library_whose_mode_is_off(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def profile(_session: Any, _project: uuid.UUID) -> DetectionProfile:
        return PLAIN

    monkeypatch.setattr(vote, 'active_region_profile', profile)

    planned = await vote._plan_now(None, PROJECT)  # type: ignore[arg-type]

    assert (planned is None) is (kind == 'library')


@pytest.mark.asyncio
async def test_the_reread_plans_nothing_for_a_library_whose_mode_is_off(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield None

    async def profile(_session: Any, _project: uuid.UUID) -> DetectionProfile:
        return PLAIN

    async def where(*_a: Any) -> Any:
        return ('', {})

    monkeypatch.setattr(reread, 'active_region_profile', profile)
    monkeypatch.setattr(reread, 'filter_where', where)
    ctx = FakeJobContext()
    ctx.session = session

    planned = await reread._plan_of(ctx, PROJECT, ItemFilter())

    assert (planned is None) is (kind == 'library')


@pytest.mark.asyncio
async def test_a_search_of_text_is_refused_for_a_library_whose_mode_is_off(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = object()

    async def candidates(*_a: Any) -> object:
        return resolved

    monkeypatch.setattr(search, 'read_candidates', candidates)
    call = search.resolve_box_text(None, PROJECT, 'ABC123', 'exact', PLAIN)  # type: ignore[arg-type]

    if kind == 'library':
        with pytest.raises(IdentityTextOffError):
            await call
    else:
        assert await call is resolved


@pytest.mark.asyncio
async def test_the_text_search_gate_refuses_a_library_whose_mode_is_off(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    monkeypatch.setattr(mode_module, 'project_tx', tx)

    call = require_search_allowed(None, PROJECT)  # type: ignore[arg-type]

    if kind == 'library':
        with pytest.raises(IdentityTextOffError):
            await call
    else:
        await call


@pytest.mark.asyncio
async def test_the_detection_worker_stores_no_reading_for_a_library_whose_mode_is_off(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bulk_writer, 'get_active_region_profile', lambda: PLAIN)

    gate = await bulk_writer._text_gate(None, PROJECT, [])  # type: ignore[arg-type]

    assert gate.admit([{'text': 'ABC123'}]) == ([] if kind == 'library' else [{'text': 'ABC123'}])


@pytest.mark.asyncio
async def test_the_groups_are_not_read_for_a_library_whose_mode_is_off(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    read: list[str] = []

    async def rows(*_a: Any) -> list[Any]:
        read.append('rows')
        return []

    async def total(*_a: Any) -> tuple[int, bool]:
        return 0, False

    async def reps(*_a: Any) -> dict[str, Any]:
        return {}

    async def keys(*_a: Any) -> dict[str, str]:
        return {}

    monkeypatch.setattr(groups, 'project_tx', tx)
    monkeypatch.setattr(groups, 'group_rows', rows)
    monkeypatch.setattr(groups, 'group_total', total)
    monkeypatch.setattr(groups, 'representatives', reps)
    monkeypatch.setattr(groups.photo_reads, 'crop_cache_keys', keys)
    monkeypatch.setattr(groups, 'project_api_base', lambda: '/p')

    page = await groups.list_groups(None, PROJECT, None, 3)  # type: ignore[arg-type]

    assert page.effective_mode == 'off'
    assert (read == []) is (kind == 'library')


def test_a_record_of_a_library_in_off_serves_no_reading_whatever_the_active_profile_is(
    library_record: Any, workspace_record: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.project_context import bind_project

    monkeypatch.setattr(
        'src.services.detection.profile_registry.get_active_region_profile', lambda: PLAIN
    )
    record = _record(text_mode='off')

    with bind_project(library_record):
        assert wire_record.text_shown(record) is False
    with bind_project(workspace_record):
        assert wire_record.text_shown(record) is True
