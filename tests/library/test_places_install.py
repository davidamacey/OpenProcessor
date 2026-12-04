"""``scripts.library.install_places``: fetch GeoNames and load it, once, with a clear refusal offline.

The download and the loader are replaced here (no network, no database); what is under test is the
order, the skip when a data set is loaded, and what an unreachable server or a bad file answers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scripts.datasets._common import FetchError
from scripts.library import fetch_geonames, install_places
from src.services.library import places_load


class Calls:
    def __init__(self) -> None:
        self.fetched: list[Path] = []
        self.loaded: list[Path] = []
        self.version: str | None = None
        self.curated_changed = 0
        self.curated_refreshed = 0


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    seen = Calls()

    def fetch(argv: list[str]) -> int:
        out = Path(argv[argv.index('--out') + 1])
        out.mkdir()
        seen.fetched.append(out)
        return 0

    async def load(directory: Path) -> dict[str, int | str]:
        assert directory.is_dir(), 'the loader must run while the download still exists'
        seen.loaded.append(directory)
        return {'version': 'geonames-2026-11-24', 'loaded': 3, 'removed': 0, 'opened': 0}

    async def version() -> str | None:
        return seen.version

    async def refresh() -> int:
        seen.curated_refreshed += 1
        return seen.curated_changed

    async def engine(work: Any, name: str, *, one_shot: bool = False) -> Any:
        return await work

    monkeypatch.setattr(install_places, 'run_with_engine', engine)
    monkeypatch.setattr(fetch_geonames, 'main', fetch)
    monkeypatch.setattr(places_load, 'load', load)
    monkeypatch.setattr(places_load, 'loaded_version', version)
    monkeypatch.setattr(places_load, 'refresh_curated_aliases', refresh)
    return seen


def _run(*argv: str) -> int:
    return install_places.run(list(argv))


def test_not_loaded_fetches_then_loads_the_same_directory(
    calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run() == 0
    assert len(calls.fetched) == 1
    assert calls.loaded == calls.fetched
    assert not calls.fetched[0].exists(), 'the download is removed after the load'
    assert 'geonames-2026-11-24' in capsys.readouterr().out


def test_a_loaded_data_set_is_left_alone(calls: Calls, capsys: pytest.CaptureFixture[str]) -> None:
    calls.version = 'geonames-2026-01-01'
    assert _run() == 0
    assert (calls.fetched, calls.loaded) == ([], [])
    assert 'geonames-2026-01-01' in capsys.readouterr().out


def test_a_loaded_data_set_gets_a_changed_curated_alias_file(
    calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    calls.version = 'geonames-2026-01-01'
    calls.curated_changed = 1
    assert _run() == 0
    assert calls.curated_refreshed == 1
    assert (calls.fetched, calls.loaded) == ([], []), 'nothing is fetched or placed again'
    assert 'curated place names updated (1)' in capsys.readouterr().out


def test_an_unchanged_curated_alias_file_changes_nothing(
    calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    calls.version = 'geonames-2026-01-01'
    assert _run() == 0
    assert calls.curated_refreshed == 1
    assert 'updated' not in capsys.readouterr().out


def test_force_reloads_a_loaded_data_set(calls: Calls) -> None:
    calls.version = 'geonames-2026-01-01'
    assert _run('--force') == 0
    assert len(calls.loaded) == 1


def test_an_unreachable_server_says_places_are_not_loaded(
    calls: Calls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def down(argv: list[str]) -> int:
        raise FetchError('failed to download https://download.geonames.org/ after 3 attempts')

    monkeypatch.setattr(fetch_geonames, 'main', down)
    assert _run() == 1
    assert calls.loaded == []
    assert 'places: not loaded' in capsys.readouterr().err


def test_a_file_that_is_not_geonames_is_refused(
    calls: Calls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def bad(directory: Path) -> dict[str, Any]:
        raise places_load.PlaceDataError('cities500 line 1: 3 columns, not 19')

    monkeypatch.setattr(places_load, 'load', bad)
    assert _run() == 1
    assert 'places: not loaded' in capsys.readouterr().err


def test_unknown_option_exits_2(calls: Calls) -> None:
    with pytest.raises(SystemExit) as raised:
        _run('--bogus')
    assert raised.value.code == 2
