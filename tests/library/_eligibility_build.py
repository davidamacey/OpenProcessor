"""The memories engine's eligibility built without a database: the library scope and the meanings switch
are faked, the conjuncts are the real ones."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope
from src.services.library.memories import eligibility as elig
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID(int=5)


def build(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on: bool,
    blur: float | None = 30.0,
    rules: tuple[Any, ...] = (),
) -> elig.Eligibility:
    scope = LibraryScope(project_id=PROJECT, exclusion_rules=rules, blur_max=blur)

    async def fake_scope(*_a: Any, **_k: Any) -> LibraryScope:
        return scope

    async def fake_on(*_a: Any, **_k: Any) -> bool:
        return on

    monkeypatch.setattr(elig.query, 'library_scope', fake_scope)
    monkeypatch.setattr(elig, 'meanings_on', fake_on)
    monkeypatch.setattr(elig, 'project_tx', lambda *_a: contextlib.nullcontext())
    return asyncio.run(elig.eligibility(fake_session(), PROJECT))
