"""The database side of a semantic search, replaced for the offline tier.

A search reads PostgreSQL in one ``project_tx``: the filter scope, the vector search of each space,
the page's records. The tests of the search services and routes stand in for those reads here, so
what they prove is the wiring: what the service asks of each read, and what the page it serves
looks like. The SQL itself is proved by ``tests/db/test_vector_search.py`` (a ``db`` test).
"""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter import FilterScope, FilterSql
from src.db.repos.vector_search import Hit, Subject
from src.services.curation import semantic_search, semantic_search_image, semantic_search_run
from src.services.vector_index.paths import SearchPath
from src.services.vector_index.search import SpaceHits


if TYPE_CHECKING:
    import pytest

#: A session that is never used: every read is replaced.
NO_SESSION: Any = object()
PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')


@dataclass
class SearchCalls:
    """What the services asked of the database reads, and what the reads answer."""

    answers: dict[str, list[Hit]] = field(default_factory=dict)
    unembedded: int = 0
    spaces_searched: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    vectors: list[str] = field(default_factory=list)
    wheres: list[FilterSql] = field(default_factory=list)
    excluded: list[int | None] = field(default_factory=list)
    depths: list[int] = field(default_factory=list)
    missing_counted: list[bool] = field(default_factory=list)
    transactions: int = 0
    stored: dict[int, str] = field(default_factory=dict)
    subject: Subject | None = field(default_factory=lambda: Subject(1, None, 'abcdefabcdef', 5))
    asked_subject: list[tuple[Any, str | None]] = field(default_factory=list)

    def answer(self, space_key: str, *hits: Hit) -> None:
        self.answers[space_key] = list(hits)


def install(monkeypatch: pytest.MonkeyPatch) -> SearchCalls:
    """Stand in for the database reads of every search service."""
    calls = SearchCalls()

    @contextlib.asynccontextmanager
    async def project_tx(_session: object, _project: object) -> Any:
        calls.transactions += 1
        yield

    async def resolve_scope(*_args: object) -> FilterScope:
        return FilterScope()

    async def search_space(
        _session: object,
        _project: object,
        space: Any,
        vector: str,
        where: FilterSql,
        *,
        depth: int,
        excluded_key: int | None = None,
        count_missing: bool = True,
    ) -> SpaceHits:
        calls.wheres.append(where)
        calls.spaces_searched.append(space.space_key)
        calls.tables.append(space.vector_table)
        calls.vectors.append(vector)
        calls.excluded.append(excluded_key)
        calls.depths.append(depth)
        calls.missing_counted.append(count_missing)
        hits = calls.answers.get(space.space_key, [])
        return SpaceHits(hits[:depth], SearchPath.EXACT, calls.unembedded if count_missing else 0)

    async def load_item_records(_session: object, keys: list[int]) -> list[Any]:
        return [SimpleNamespace(item_key=k) for k in dict.fromkeys(keys)]

    def serialize_records(records: list[Any], **_kw: Any) -> list[dict[str, Any]]:
        return [{'crop_id': f'crop-{r.item_key}'} for r in records]

    async def subject_of(
        _session: object, _project: object, crop: object, box_id: str | None
    ) -> Subject | None:
        calls.asked_subject.append((crop, box_id))
        return calls.subject

    async def stored_vector(_session: object, _table: str, subject_key: int) -> str | None:
        return calls.stored.get(subject_key)

    monkeypatch.setattr(semantic_search, 'resolve_scope', resolve_scope)
    for module in (semantic_search, semantic_search_image):
        monkeypatch.setattr(module, 'project_tx', project_tx)
        monkeypatch.setattr(module, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(semantic_search_run, 'search_space', search_space)
    monkeypatch.setattr(semantic_search_run, 'load_item_records', load_item_records)
    monkeypatch.setattr(semantic_search_run, 'serialize_records', serialize_records)
    monkeypatch.setattr(semantic_search.vector_search, 'subject_of', subject_of)
    monkeypatch.setattr(semantic_search.vector_search, 'stored_vector', stored_vector)
    return calls
