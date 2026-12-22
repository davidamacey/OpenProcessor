"""A region typed by an alias is labelled with the alias, then the region in brackets (offline).

"Algarve" is an alias of the Faro district; the chip shows the word the person typed was understood.
A region named by its own name keeps the plain label. The database case is
``test_understand_place_aliases_db.py``.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos import library_search_reads as search_reads, library_vocabulary_reads as reads
from src.domain import query_sentence as qs
from src.domain.understand_words import WORDS
from src.services.library import understand
from tests._fake_args import fake_session


def _row(key: str, alias: str | None) -> tuple[Any, ...]:
    return ('region', None, None, None, 'PT', '09', 'Faro', 40, key, alias)


def test_the_read_keeps_each_hit_alias_by_its_key_and_the_names_hit_win() -> None:
    rows = [
        _row('algarve', 'ALGARVE'),
        _row('algarve', 'Algarve'),
        _row('faro', None),
        _row('faro', 'Faro'),
        _row('sul', 'O Sul'),
    ]
    [region] = reads._regions_by_name(rows)
    assert region.keys == ('algarve', 'faro', 'sul')
    assert region.aliases == (('algarve', 'ALGARVE'), ('sul', 'O Sul'))


@pytest.fixture
def _held(monkeypatch: pytest.MonkeyPatch) -> None:
    async def candidate_keys(_s: Any, names: Any) -> dict[str, str]:
        return {n: n.lower() for n in names}

    async def places(_s: Any, _p: Any, _k: Any, _v: Any) -> tuple[list[Any], list[reads.Region]]:
        region = reads.Region(
            'PT', '09', 'Faro', 40, ('algarve', 'faro'), (('algarve', 'Algarve'),)
        )
        return [], [region]

    async def none(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def no_countries(*_a: Any, **_k: Any) -> set[str]:
        return set()

    async def policy(*_a: Any) -> str:
        return 'store'

    monkeypatch.setattr(reads, 'candidate_keys', candidate_keys)
    monkeypatch.setattr(reads, 'places', places)
    for name in ('people', 'albums', 'keywords', 'classes'):
        monkeypatch.setattr(reads, name, none)
    monkeypatch.setattr(search_reads, 'countries_held', no_countries)
    monkeypatch.setattr(understand.settings_repo, 'location_policy_in', policy)
    monkeypatch.setattr(qs, 'dateparser_dates', lambda _text, _ctx: [])


async def _labels(sentence: str) -> list[str]:
    words = qs.load_words('en')
    by_key = await understand._by_key(fake_session(), qs.candidate_names(sentence, words))
    found = await understand._vocabulary(
        fake_session(),
        uuid.uuid4(),
        by_key,
        search_reads.NO_VIEW,
        [],
        WORDS['en'],
    )
    ctx = qs.Context(understand.dt.date(2026, 7, 15), words, first_year=1998)
    parsed = qs.parse(sentence, qs.Vocabulary(found), ctx)
    return [c.readings[0].label for c in parsed.chips]


@pytest.mark.asyncio
@pytest.mark.usefixtures('_held')
async def test_an_alias_hit_is_labelled_with_the_alias_and_the_region() -> None:
    assert await _labels('Algarve') == ['Algarve (Faro, Portugal)']


@pytest.mark.asyncio
@pytest.mark.usefixtures('_held')
async def test_a_name_hit_keeps_the_region_label() -> None:
    assert await _labels('Faro') == ['Faro, Portugal']
