"""A name is folded in SQL once; the sentence's runs are keyed by that fold, never by Python's.

Python's NFKD fold leaves o-with-stroke, l-with-stroke, ae and d-with-stroke as they are while
PostgreSQL's ``unaccent`` maps them to o, l, ae and d, so a Python re-fold of a stored name never met
the SQL key. These tests stand in for the database with the same rule and ask the service for the
chips (the database case is ``test_understand_route.py``).
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from typing import Any

import pytest

from src.db.repos import library_search_reads as search_reads, library_vocabulary_reads as reads
from src.domain import query_sentence as qs
from src.domain.understand_words import WORDS
from src.services.library import understand
from tests._fake_args import fake_session


UNACCENT = str.maketrans(
    {'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L', 'æ': 'ae', 'Æ': 'AE', 'đ': 'd', 'Đ': 'D'}
)
PEOPLE = ['Søren', 'Łukasz', 'Æsa', 'Đorđe']
TYPED = [('Søren', 'Søren'), ('soren', 'Søren'), ('Łukasz', 'Łukasz'), ('lukasz', 'Łukasz'),
         ('Æsa', 'Æsa'), ('aesa', 'Æsa'), ('Đorđe', 'Đorđe'), ('dorde', 'Đorđe')]  # fmt: skip


def sql_fold(text: str) -> str:
    """What ``public.unaccent`` then ``lower`` then the non-alphanumeric runs do in the statement."""
    plain = unicodedata.normalize('NFKD', text.translate(UNACCENT))
    plain = ''.join(c for c in plain if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', ' ', plain.lower()).strip()


@pytest.fixture(autouse=True)
def _the_database_as_the_sql_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    async def candidate_keys(_session: Any, names: Any) -> dict[str, str]:
        return {name: sql_fold(name) for name in names}

    async def people(_session: Any, _project: Any, keys: Any, _view: Any) -> list[reads.Named]:
        return [
            reads.Named(uuid.UUID(int=i), name, 3, (sql_fold(name),))
            for i, name in enumerate(PEOPLE)
            if sql_fold(name) in keys
        ]

    async def places(
        _session: Any, _project: Any, keys: Any, _view: Any
    ) -> tuple[list[reads.Town], list[reads.Region]]:
        row = reads.Town(7, 'Tromsø', 'Tromso', 'NO', '19', 'Troms', 5, ('tromso', 'tromso'))
        return ([row] if set(row.keys) & set(keys) else []), []

    async def none(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def no_countries(*_a: Any, **_k: Any) -> set[str]:
        return set()

    async def policy(*_a: Any) -> str:
        return 'store'

    monkeypatch.setattr(reads, 'candidate_keys', candidate_keys)
    monkeypatch.setattr(reads, 'people', people)
    monkeypatch.setattr(reads, 'places', places)
    for name in ('albums', 'keywords', 'classes'):
        monkeypatch.setattr(reads, name, none)
    monkeypatch.setattr(search_reads, 'countries_held', no_countries)
    monkeypatch.setattr(understand.settings_repo, 'location_policy_in', policy)
    monkeypatch.setattr(qs, 'dateparser_dates', lambda _text, _ctx: [])


async def chips(sentence: str) -> list[tuple[str, str]]:
    words = qs.load_words('en')
    by_key = await understand._by_key(fake_session(), qs.candidate_names(sentence, words))
    view = search_reads.NO_VIEW
    found = await understand._vocabulary(
        fake_session(), uuid.uuid4(), by_key, view, [], WORDS['en']
    )
    ctx = qs.Context(understand.dt.date(2026, 7, 15), words, first_year=1998)
    parsed = qs.parse(sentence, qs.Vocabulary(found), ctx)
    return [(c.kind, c.readings[0].label) for c in parsed.chips]


@pytest.mark.asyncio
@pytest.mark.parametrize(('typed', 'stored'), TYPED)
async def test_a_person_whose_name_has_a_letter_ascii_lacks_is_a_chip_typed_either_way(
    typed: str, stored: str
) -> None:
    assert await chips(typed) == [('person', stored)]


@pytest.mark.asyncio
@pytest.mark.parametrize('typed', ['Tromsø', 'tromso', 'in Tromsø'])
async def test_a_town_with_such_a_letter_is_a_chip_typed_either_way(typed: str) -> None:
    assert await chips(typed) == [('place', 'Tromsø')]
