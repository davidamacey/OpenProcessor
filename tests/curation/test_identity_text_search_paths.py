"""Every search by text on an object passes the ``off`` gate, not only the crops list.

The crops list checks the mode in its route; the region lists, the review tabs, the cohorts and a
filter sent in a POST body reach ``resolve_box_text`` without that route. The gate is in
``resolve_box_text`` itself, inside the caller's transaction, so no path can search text the
project's mode says is not stored.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.db.repos.identity_text_policies import PolicyRow
from src.services.curation import identity_text_mode as hook, region_text_search as search


PROJECT = uuid.UUID(int=7)
MARKED = dataclasses.replace(NEUTRAL_REGION_PROFILE, identity_text=True)


@pytest.fixture(autouse=True)
def _ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_IDENTITY_TEXT_MAX_MODE', raising=False)


def _policy(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    async def read_policy(_session: Any, _project: uuid.UUID) -> PolicyRow | None:
        return PolicyRow(mode, None, 1)

    monkeypatch.setattr(hook, 'read_policy', read_policy)


@pytest.mark.asyncio
async def test_a_text_search_is_refused_while_the_mode_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _policy(monkeypatch, 'off')
    with pytest.raises(hook.IdentityTextOffError):
        await search.resolve_box_text(object(), PROJECT, 'AB12CD', 'exact', MARKED)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_profile_without_identity_text_is_not_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _policy(monkeypatch, 'off')
    resolved = await search.resolve_box_text(
        object(),  # type: ignore[arg-type]
        PROJECT,
        'AB12CD',
        'exact',
        NEUTRAL_REGION_PROFILE,
    )
    assert resolved.query is not None
