"""A bound library for the offline tests of text on objects.

The real mode hook runs over a faked policy row (``row``: ``None`` until a test sets a mode) with no
deployment ceiling, and the active region profile reads as none and counts its reads: a library is
marked as identity text by its kind, so its profile is never needed. Synthetic only.
"""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.repos.identity_text_policies import PolicyRow


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator

    import pytest


@contextmanager
def bound_library(monkeypatch: pytest.MonkeyPatch, project: uuid.UUID) -> Iterator[dict[str, Any]]:
    """Bind a library whose id is ``project``; the state holds ``row`` (the policy row's mode, set it
    to change the mode) and ``profile_reads``."""
    state: dict[str, Any] = {'row': None, 'profile_reads': 0}

    async def read_policy(_session: object, _project: uuid.UUID) -> PolicyRow | None:
        return None if state['row'] is None else PolicyRow(state['row'], None, 1)

    async def no_profile(_session: object, _project: uuid.UUID) -> None:
        state['profile_reads'] += 1

    monkeypatch.delenv('OP_IDENTITY_TEXT_MAX_MODE', raising=False)
    monkeypatch.setattr('src.services.curation.identity_text_mode.read_policy', read_policy)
    monkeypatch.setattr('src.services.record.context.active_region_profile', no_profile)
    record = dataclasses.replace(
        new_project_record('photos', base_curation_config()), kind='library', id=project
    )
    with bind_project(record):
        yield state
