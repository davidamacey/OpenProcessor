"""Every search by plate text passes the ``off`` gate, not only the crops list.

The crops list checks the mode in its route; the region lists, the review tabs, the cohorts and a
filter sent in a POST body reach ``resolve_box_text`` without that route. The gate is in
``resolve_box_text`` itself, inside the caller's transaction, so no path can search text the
project's mode says is not stored. Whether the text is plate text is the project's marking
(``region_text_marked``, df71dda21): a library always, a workspace by its active region profile.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.db.repos.privacy_policies import PolicyRow
from src.services.curation import plate_text_mode as hook, region_text_search as search
from src.services.record import context as record_context


if TYPE_CHECKING:
    from src.config import DetectionProfile


PROJECT = uuid.UUID(int=7)
MARKED = dataclasses.replace(NEUTRAL_REGION_PROFILE, plate_text=True)


@pytest.fixture(autouse=True)
def _ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_PLATE_TEXT_MAX_MODE', raising=False)


def _policy(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    async def read_policy(_session: Any, _project: uuid.UUID) -> PolicyRow | None:
        return PolicyRow(mode, None, 1)

    monkeypatch.setattr(hook, 'read_policy', read_policy)


def _project(
    monkeypatch: pytest.MonkeyPatch, *, library: bool, active: DetectionProfile | None = None
) -> None:
    """Which project the search runs in: the marking rule is ``region_text_marked`` (a library always, a
    workspace by its active region profile), never the profile the caller passes for the text rules."""

    async def is_library(_session: Any, _project: uuid.UUID) -> bool:
        return library

    async def active_profile(_session: Any, _project: uuid.UUID) -> DetectionProfile | None:
        return active

    monkeypatch.setattr(hook, 'project_is_library', is_library)
    monkeypatch.setattr(record_context, 'active_region_profile', active_profile)


@pytest.mark.asyncio
async def test_a_text_search_in_a_library_is_refused_while_the_mode_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _policy(monkeypatch, 'off')
    _project(monkeypatch, library=True)
    with pytest.raises(hook.PlateTextOffError):
        await search.resolve_box_text(object(), PROJECT, 'AB12CD', 'exact', NEUTRAL_REGION_PROFILE)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_workspace_whose_active_profile_marks_plate_text_is_refused_while_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _policy(monkeypatch, 'off')
    _project(monkeypatch, library=False, active=MARKED)
    with pytest.raises(hook.PlateTextOffError):
        await search.resolve_box_text(object(), PROJECT, 'AB12CD', 'exact', NEUTRAL_REGION_PROFILE)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_workspace_whose_active_profile_is_ordinary_text_is_not_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def by_key(_session: Any, keys: Any) -> tuple[list[str], bool]:
        return ['AB12CD'], False

    monkeypatch.setattr(search, 'folds_by_key', by_key)
    _policy(monkeypatch, 'off')
    _project(monkeypatch, library=False, active=NEUTRAL_REGION_PROFILE)
    resolved = await search.resolve_box_text(
        object(),  # type: ignore[arg-type]
        PROJECT,
        'AB12CD',
        'exact',
        MARKED,
    )
    assert resolved.query.folds == ('AB12CD',)
