"""A town the library holds, named exactly by the typed words, is the chip; the same-named region is the alternative (offline).

"Kyoto" is a town and a prefecture; geocoders rank the town first. With no such town the region wins as before.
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


KYOTO_TOWN = reads.Town(1857910, 'Kyoto', 'Kyoto', 'JP', '22', 'Kyoto', 5, ('kyoto', 'kyoto'))
KYOTO_REGION = reads.Region('JP', '22', 'Kyoto', 400, ('kyoto',))
FARO_REGION = reads.Region('PT', '09', 'Faro', 40, ('algarve', 'faro'), (('algarve', 'Algarve'),))


def _patch(monkeypatch: pytest.MonkeyPatch, towns: list[Any], regions: list[Any]) -> None:
    async def candidate_keys(_s: Any, names: Any) -> dict[str, str]:
        return {n: n.lower() for n in names}

    async def places(_s: Any, _p: Any, _k: Any, _v: Any) -> tuple[list[Any], list[Any]]:
        return towns, regions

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


async def _chip(sentence: str) -> qs.ParsedChip:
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
    [chip] = qs.parse(sentence, qs.Vocabulary(found), ctx).chips
    return chip


@pytest.mark.asyncio
async def test_the_town_is_the_chip_and_the_same_named_region_the_alternative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, [KYOTO_TOWN], [KYOTO_REGION])
    chip = await _chip('Kyoto')
    assert chip.readings[0].value == 'locality:1857910'
    assert [a.value for a in chip.alternatives] == ['admin1:JP.22']


@pytest.mark.asyncio
async def test_without_a_town_the_region_stays_the_chip(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, [], [KYOTO_REGION])
    chip = await _chip('Kyoto')
    assert chip.readings[0].value == 'admin1:JP.22'
    assert chip.alternatives == ()


@pytest.mark.asyncio
async def test_an_alias_with_no_town_of_that_name_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, [], [FARO_REGION])
    chip = await _chip('Algarve')
    assert chip.readings[0].label == 'Algarve (Faro, Portugal)'


def test_the_shipped_alias_file_names_provence_for_the_provence_alpes_cote_d_azur_region() -> None:
    from src.services.library import places_load

    rows = places_load.curated_aliases(
        places_load.CURATED_ALIASES, {2268337: ('PT', '09'), 2985244: ('FR', '93')}
    )
    assert ('FR', '93', 'Provence') in {(r.country, r.admin1, r.name) for r in rows}


@pytest.mark.asyncio
async def test_provence_is_the_region_labelled_with_the_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    region = reads.Region(
        'FR', '93', "Provence-Alpes-Côte d'Azur", 90, ('provence',), (('provence', 'Provence'),)
    )
    _patch(monkeypatch, [], [region])
    chip = await _chip('Provence')
    assert chip.readings[0].label == "Provence (Provence-Alpes-Côte d'Azur, France)"
