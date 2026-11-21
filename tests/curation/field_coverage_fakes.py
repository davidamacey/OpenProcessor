"""A probe double for the record's field coverage (lane S9e-i), for tests that have no database.

``install`` replaces what :mod:`src.services.curation.field_coverage` reads (the project transaction, the
primary space, the serving partition, the probe statement and the item total) so a route or service test
decides what the record says: ``present`` maps a sort field to ``True`` / ``False``, every other field is
``None`` ("not counted"). No search dependency is involved.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    import pytest

VECTOR_FIELD = 'pe_embedding'
VECTOR_TABLE = 'vec.v1_i_pe_core_l14_crop224_v1'


@dataclass
class Probe:
    present: dict[str, bool] = field(default_factory=dict)
    total: int = 1000
    asked: list[frozenset[str]] = field(default_factory=list)
    """The field set of every probe statement the code ran."""
    partition: uuid.UUID | None = field(default_factory=uuid.uuid4)
    primary_space: bool = True


def install(
    monkeypatch: pytest.MonkeyPatch, present: dict[str, bool] | None = None, total: int = 1000
) -> Probe:
    from src.services.curation import field_coverage as module

    probe = Probe(present=dict(present or {}), total=total)

    @asynccontextmanager
    async def project_tx(session: Any, _project: uuid.UUID) -> AsyncIterator[Any]:
        yield session

    async def get_primary_space(*_args: Any, **_kwargs: Any) -> Any:
        if not probe.primary_space:
            return None
        return SimpleNamespace(vector_field=VECTOR_FIELD, vector_table=VECTOR_TABLE)

    async def serving_partition_id(*_args: Any, **_kwargs: Any) -> uuid.UUID | None:
        return probe.partition

    async def fields_present(
        _session: Any, _project: uuid.UUID, fields: Iterable[str], **_kwargs: Any
    ) -> dict[str, bool | None]:
        asked = frozenset(fields)
        probe.asked.append(asked)
        return {f: probe.present.get(f) for f in asked}

    async def count_subjects(*_args: Any, **_kwargs: Any) -> int:
        return probe.total

    monkeypatch.setattr(module, 'project_tx', project_tx)
    monkeypatch.setattr(module, 'get_primary_space', get_primary_space)
    monkeypatch.setattr(module, 'serving_partition_id', serving_partition_id)
    monkeypatch.setattr(module, 'fields_present', fields_present)
    monkeypatch.setattr(module, 'count_subjects', count_subjects)
    return probe


def bind_app(app: Any, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> Probe:
    """Give a curation test app what ``/methods``, ``/settings`` and the review routes read the record
    with: no database session, a project id, and the probe double of :func:`install`."""
    from src.core.db_session import get_db
    from src.routers.curation import methods, review, settings

    async def no_database() -> AsyncIterator[None]:
        yield None

    app.dependency_overrides[get_db] = no_database
    for module in (methods, review, settings):
        monkeypatch.setattr(module, 'current_project_id', uuid.uuid4)
    return install(monkeypatch, **kwargs)
