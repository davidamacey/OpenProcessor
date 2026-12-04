"""The alternate names of the first-level regions the places loader keeps (GeoNames ``alternateNamesV2``)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.library import fetch_geonames
from src.domain.place_rows import AliasRow
from src.services.library import places_load as load


if TYPE_CHECKING:
    from pathlib import Path

ADMIN1_CODES = (
    'PT.09\tFaro\tFaro\t2268337\n'
    'PT.14\tLisboa\tLisboa\t2267056\n'
    'US.CA\tCalifornia\tCalifornia\t5332921\n'
    "FR.93\tProvence-Alpes-Cote d'Azur\tProvence-Alpes-Cote d'Azur\t2985244\n"
)
IDS = load.parse_admin1_ids(ADMIN1_CODES)
LANGUAGES = load.alias_languages()


def _alt(geonameid: int, language: str, name: str, *, historic: str = '', short: str = '') -> str:
    """One ``alternateNamesV2`` line: id, geonameid, language, name, preferred, short, colloquial, historic, ..."""
    return '\t'.join(['1', str(geonameid), language, name, '', short, '', historic, '', '']) + '\n'


def test_the_admin1_file_gives_each_geoname_id_its_country_and_code() -> None:
    assert IDS == {
        2268337: ('PT', '09'),
        2267056: ('PT', '14'),
        5332921: ('US', 'CA'),
        2985244: ('FR', '93'),
    }


def test_an_alternate_name_of_a_region_is_kept_with_its_country_and_code() -> None:
    rows = load.parse_aliases(iter([_alt(2268337, 'en', 'Faro District')]), IDS, LANGUAGES)
    assert rows == [AliasRow('PT', '09', 'Faro District', 'geonames')]


def test_a_historic_name_is_not_kept() -> None:
    rows = load.parse_aliases(
        iter(
            [_alt(2268337, 'en', 'Old Faro', historic='1'), _alt(2268337, 'pt', 'Distrito de Faro')]
        ),
        IDS,
        LANGUAGES,
    )
    assert rows == [AliasRow('PT', '09', 'Distrito de Faro', 'geonames')]


@pytest.mark.parametrize('language', ['abbr', 'link', 'wkdt', 'iata', 'post', 'ru', 'ja'])
def test_a_pseudo_language_or_one_the_library_does_not_read_is_not_kept(language: str) -> None:
    assert load.parse_aliases(iter([_alt(2268337, language, 'Faro X')]), IDS, LANGUAGES) == []


@pytest.mark.parametrize('language', ['', 'en', 'en-GB', 'pt-BR', 'es', 'fr', 'de', 'zh-Hans'])
def test_the_name_without_language_english_and_the_search_languages_are_kept(language: str) -> None:
    assert load.parse_aliases(iter([_alt(2268337, language, 'Faro X')]), IDS, LANGUAGES) == [
        AliasRow('PT', '09', 'Faro X', 'geonames')
    ]


def test_a_name_of_a_place_that_is_not_a_region_is_not_kept() -> None:
    assert load.parse_aliases(iter([_alt(999, 'en', 'Elsewhere')]), IDS, LANGUAGES) == []


def test_the_same_name_of_a_region_is_kept_once() -> None:
    lines = iter([_alt(2268337, 'en', 'Faro District'), _alt(2268337, 'en-GB', 'Faro District')])
    assert load.parse_aliases(lines, IDS, LANGUAGES) == [
        AliasRow('PT', '09', 'Faro District', 'geonames')
    ]


def test_a_line_of_the_wrong_width_raises() -> None:
    with pytest.raises(load.PlaceDataError, match='alternateNamesV2 line 1'):
        load.parse_aliases(iter(['1\t2\n']), IDS, LANGUAGES)


def _curated(tmp_path: Path, *entries: dict[str, str]) -> Path:
    path = tmp_path / 'aliases.json'
    path.write_text(json.dumps({'source': 'test', 'aliases': list(entries)}), encoding='utf-8')
    return path


def test_the_curated_file_names_each_alias_with_the_region_it_means_and_why(tmp_path: Path) -> None:
    path = _curated(tmp_path, {'country': 'PT', 'admin1': '09', 'name': 'Algarve', 'note': 'n'})
    assert load.curated_aliases(path, IDS) == [AliasRow('PT', '09', 'Algarve', 'curated')]


def test_a_curated_alias_of_a_region_geonames_does_not_list_is_refused(tmp_path: Path) -> None:
    path = _curated(tmp_path, {'country': 'PT', 'admin1': '99', 'name': 'Nowhere', 'note': 'n'})
    with pytest.raises(load.PlaceDataError, match=r'PT\.99'):
        load.curated_aliases(path, IDS)


def test_a_curated_alias_with_no_note_is_refused(tmp_path: Path) -> None:
    path = _curated(tmp_path, {'country': 'PT', 'admin1': '09', 'name': 'Algarve'})
    with pytest.raises(load.PlaceDataError, match='note'):
        load.curated_aliases(path, IDS)


def test_the_shipped_curated_file_names_the_algarve() -> None:
    rows = load.curated_aliases(load.CURATED_ALIASES, IDS)
    assert AliasRow('PT', '09', 'Algarve', 'curated') in rows


def test_the_fetch_asks_for_the_alternate_names_beside_the_other_files() -> None:
    assert 'alternateNamesV2.zip' in fetch_geonames.FILES
    assert fetch_geonames.MIN_BYTES['alternateNamesV2.zip'] >= 100_000_000


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


class _Store:
    """The curated rows and regions the database holds, behind the repository functions the refresh calls."""

    def __init__(self, loaded: set[tuple[str, str, str]]) -> None:
        self.loaded = loaded
        self.replaced: list[AliasRow] | None = None


def _store(monkeypatch: pytest.MonkeyPatch, loaded: set[tuple[str, str, str]]) -> _Store:
    store = _Store(loaded)

    class _Session:
        async def __aenter__(self) -> _Session:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    async def regions(tx: object, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
        return {pair: 'Name' for pair in pairs if pair in {('PT', '09'), ('FR', '93')}}

    async def curated(tx: object) -> set[tuple[str, str, str]]:
        return store.loaded

    async def replace(session: object, rows: list[AliasRow]) -> None:
        store.replaced = list(rows)

    monkeypatch.setattr(load, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(load, 'deployment_tx', lambda session, why: _Tx())
    monkeypatch.setattr(load.reads, 'admin1_names', regions)
    monkeypatch.setattr(load.repo, 'curated_aliases_loaded', curated)
    monkeypatch.setattr(load.repo, 'replace_curated_aliases', replace)
    return store


def _curated_file(tmp_path: Path, *names: str) -> Path:
    path = tmp_path / 'aliases.json'
    path.write_text(
        json.dumps(
            {
                'aliases': [
                    {'country': 'FR', 'admin1': '93', 'name': name, 'note': 'a source'}
                    for name in names
                ]
            }
        )
    )
    return path


@pytest.mark.asyncio
async def test_a_changed_curated_file_replaces_the_loaded_curated_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(monkeypatch, {('FR', '93', 'Old name')})
    changed = await load.refresh_curated_aliases(_curated_file(tmp_path, 'Provence'))
    assert changed == 2
    assert store.replaced == [AliasRow('FR', '93', 'Provence', 'curated')]


@pytest.mark.asyncio
async def test_an_unchanged_curated_file_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(monkeypatch, {('FR', '93', 'Provence')})
    assert await load.refresh_curated_aliases(_curated_file(tmp_path, 'Provence')) == 0
    assert store.replaced is None
