"""Facets: repeated ``fields`` keys, the ``limit`` bound, one grouped statement per field, the pending
facets and the facet name of each rule field; the ``db`` test (pending the wave run) counts them."""

from __future__ import annotations

import sys
import typing
import uuid
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
from fastapi import FastAPI, Query
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.queries import library_filter
from src.db.queries.item_filter.registry import FilterNotMovedError
from src.db.queries.library_filter import (
    FACET_PENDING,
    LibraryScope,
    facet_fields,
    facet_sql,
    rule_fields,
)
from src.db.session import async_session_factory
from src.schemas.curation.library_organise import FacetField, FacetsQuery
from src.services.library import facets, query


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_gf_seed import library_photos, library_project


PROJECT = uuid.uuid4()


def _app() -> FastAPI:
    app = FastAPI()

    @app.get('/facets')
    def echo(q: Annotated[FacetsQuery, Query()]) -> dict[str, Any]:
        return q.model_dump(include={'fields', 'limit', 'class_name'})

    return app


def test_repeated_fields_keys_parse_and_limit_is_bounded() -> None:
    client = TestClient(_app())
    answer = client.get(
        '/facets', params=[('fields', 'year'), ('fields', 'class_name'), ('class_name', 'car')]
    )
    assert answer.status_code == 200
    assert answer.json() == {'fields': ['year', 'class_name'], 'limit': 20, 'class_name': ['car']}
    for limit in (0, 101):
        assert client.get('/facets', params={'fields': 'year', 'limit': limit}).status_code == 422
    assert client.get('/facets', params={'fields': 'nothing'}).status_code == 422


def test_every_facet_field_is_served_or_pending() -> None:
    names = set(typing.get_args(FacetField))
    assert set(facet_fields()) | set(FACET_PENDING) == names
    assert not set(facet_fields()) & set(FACET_PENDING)


def test_the_facet_of_a_rule_field_has_its_name() -> None:
    for row in rule_fields().values():
        if row.facet:
            assert row.field in facet_fields(), row.field


def test_each_statement_groups_one_field_most_photos_first() -> None:
    where = ['s.project_id = :p']
    for field in facet_fields():
        sql = facet_sql(field, where, limit_param='lim')
        assert sql.endswith('GROUP BY 1, 2 ORDER BY n DESC, value LIMIT :lim'), sql
        assert 'FROM photo_state s' in sql
        assert 'count(*) OVER () AS total' in sql


@pytest.mark.asyncio
async def test_one_statement_per_asked_field_and_pending_ones_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MagicMock(spec=AsyncSession)
    session.in_transaction.return_value = False
    statements: list[tuple[str, Any]] = []

    async def execute(statement: Any, params: Any) -> Any:
        statements.append((str(statement), params))
        result = MagicMock()
        result.all.return_value = [('2021', '2021', 3, 7)]
        return result

    session.execute = execute
    monkeypatch.setattr(
        query, 'library_scope', AsyncMock(return_value=LibraryScope(project_id=PROJECT))
    )
    monkeypatch.setattr(facets, 'project_tx', lambda *_a: _NoTx())
    answer = await facets.facets(
        session, PROJECT, FacetsQuery(fields=['year', 'camera_model', 'year'], limit=5)
    )
    assert list(answer.fields) == ['year', 'camera_model']
    assert answer.totals == {'year': 7, 'camera_model': 7}
    assert len(statements) == 2
    assert all(p['facet_lim'] == 5 for _s, p in statements)
    monkeypatch.setattr(
        library_filter, 'FACET_PENDING', {'person': 'people'}
    )  # held back by its lane
    with pytest.raises(FilterNotMovedError):
        await facets.facets(session, PROJECT, FacetsQuery(fields=['year', 'person']))
    assert len(statements) == 2


class _NoTx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.mark.db
@pytest.mark.asyncio
async def test_facet_counts_follow_the_filter(pg: Any, bound_async_engine: Any) -> None:
    del bound_async_engine
    project = library_project(pg, 'fc')
    keys = await library_photos(project, 30)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE photo_state SET taken_local = CASE WHEN photo_key %% 3 = 0 THEN TIMESTAMP '
            "'2019-05-01' ELSE TIMESTAMP '2021-05-01' END, favourite = photo_key %% 2 = 0 "
            'WHERE photo_key = ANY(%s)',
            (keys,),
        )
    expected = {
        '2019': sum(1 for k in keys if k % 3 == 0 and k % 2 == 0),
        '2021': sum(1 for k in keys if k % 3 != 0 and k % 2 == 0),
    }
    async with async_session_factory()() as session:
        answer = await facets.facets(
            session, project, FacetsQuery(fields=['year'], favourite=True, limit=1)
        )
    top = max(expected, key=lambda y: (expected[y], -int(y)))
    assert [(v.value, v.count) for v in answer.fields['year']] == [(top, expected[top])]
    assert answer.totals['year'] == len(expected)
