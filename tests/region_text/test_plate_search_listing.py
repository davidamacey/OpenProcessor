"""PT-F3 on the crops listing: ``region_text``, ``region_text_match`` and ``same_text_as``,
and a behavioural check that the clauses find what the writer stored."""

from __future__ import annotations

import contextlib
import fnmatch
import uuid
from typing import Any

import pytest
from curation.query_fakes import QueryFakeOpenSearch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config import IndexRole, get_region_fields, index_name
from src.config.curation_accessors import base_curation_config
from src.domain.item_filter import ItemFilter
from src.domain.region_text import match_fields
from src.services.curation.item_filter import item_filter_clauses
from src.services.curation.region_text_search import region_text_match_clause, same_text_key
from tests.curation.test_item_filter_clause_golden import DEFAULT_WRITE_FIELDS


F = get_region_fields()
ITEMS = index_name(base_curation_config(), IndexRole.ITEMS)
CONFUSABLES = {'O': '0', 'I': '1'}
READING = 'abo-1i2 xyz 987'  # synthetic, 12 characters once compacted
STORED_FOLD = str(match_fields(READING, CONFUSABLES)['text_fold'])


def _osa_distance(a: str, b: str) -> int:
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def _matches(clause: dict[str, Any], stored: str) -> bool:
    """The documented semantics of the three queries, applied to one stored key."""
    [(kind, body)] = clause.items()
    [(_, spec)] = body.items()
    if kind == 'term':
        return stored == spec
    if kind == 'fuzzy':
        return _osa_distance(stored, spec['value']) <= spec['fuzziness']
    return fnmatch.fnmatchcase(stored, spec['value'])


@pytest.mark.parametrize(
    ('query', 'match', 'hit'),
    [
        ('AB0 1I2-xyz987', 'exact', True),
        ('ab0112xyz98', 'exact', False),
        ('ab0112xyz978', 'fuzzy', True),  # one transposition
        ('ab0112xyz9', 'fuzzy', False),  # three edits
        ('112 xy', 'fragment', True),
        ('xyz 988', 'fragment', False),
    ],
)
def test_the_clauses_find_what_the_writer_stored(query: str, match: str, hit: bool) -> None:
    clause = region_text_match_clause(F.boxes, query, match, CONFUSABLES)  # type: ignore[arg-type]

    assert _matches(clause, STORED_FOLD) is hit


def test_the_item_filter_wraps_the_clause_in_the_box_query() -> None:
    clauses = item_filter_clauses(
        ItemFilter(region_text='abo 1i2 xyz 987'), embedding=DEFAULT_WRITE_FIELDS
    )

    assert clauses == [
        {'nested': {'path': F.boxes, 'query': {'term': {f'{F.boxes}.text_fold': 'ABO1I2XYZ987'}}}}
    ]


def test_an_item_filter_text_without_letters_or_digits_is_refused() -> None:
    with pytest.raises(ValueError, match='letter or digit'):
        item_filter_clauses(ItemFilter(region_text=' -- '), embedding=DEFAULT_WRITE_FIELDS)


def _doc(**box: Any) -> dict[str, Any]:
    return {
        F.boxes: [{'box_id': 'b1', 'bbox_norm': [0.1, 0.1, 0.2, 0.2], 'state': 'accepted', **box}]
    }


CROP = uuid.UUID(int=1)
PROJECT = uuid.UUID(int=77)


@pytest.fixture
def stored_folds(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[uuid.UUID, str], str | None]:
    """Box texts by ``(crop id, box id)``; the statement is ``tests/db/test_region_pair_rows.py``."""
    from src.services.curation import region_text_search

    folds: dict[tuple[uuid.UUID, str], str | None] = {}

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def box_text_fold(_session: Any, crop_id: uuid.UUID, box_id: str) -> str | None:
        return folds.get((crop_id, box_id))

    monkeypatch.setattr(region_text_search, 'project_tx', tx)
    monkeypatch.setattr(region_text_search, 'box_text_fold', box_text_fold)
    return folds


@pytest.mark.asyncio
async def test_same_text_key_reads_the_stored_fold(
    stored_folds: dict[tuple[uuid.UUID, str], str | None],
) -> None:
    stored_folds[CROP, 'b1'] = 'QWE456RTY012'

    assert await same_text_key(None, PROJECT, f'{CROP}:b1') == 'QWE456RTY012'  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize('ref', [f'{CROP}:b9', f'{uuid.UUID(int=2)}:b1', 'nope:b1', f'{CROP}:b2'])
async def test_same_text_key_missing_box_or_item_or_text_is_a_lookup_error(
    ref: str, stored_folds: dict[tuple[uuid.UUID, str], str | None]
) -> None:
    stored_folds[CROP, 'b1'] = 'QWE456RTY012'
    stored_folds[CROP, 'b2'] = None

    with pytest.raises(LookupError):
        await same_text_key(None, PROJECT, ref)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_same_text_key_refuses_a_malformed_ref() -> None:
    with pytest.raises(ValueError, match='<item_id>:<box_id>'):
        await same_text_key(None, PROJECT, 'no-colon')  # type: ignore[arg-type]


def test_same_text_as_with_region_text_is_400() -> None:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: QueryFakeOpenSearch({ITEMS: {}})

    async def no_database() -> Any:
        yield None

    app.dependency_overrides[get_db] = no_database

    resp = TestClient(app).get('/curation/projects/default/crops?same_text_as=a:b&region_text=x')

    assert resp.status_code == 400
