"""The chapter 9 imports row for the Immich kind (lane K2): a recorded Immich seeded by the kit's own script and a
recorded product that keeps what the batch route is sent.

The row runs ``scripts/library/import_immich.py``'s importer itself, so the library holds the set's details before
anything is scored; the first run is what is scored, a repeat must change nothing, a description changed in
Immich (``PUT /assets/{id}``) must come in, and a person's caption must survive a later change at the source.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_import_sources as sources,
    _eval_rows_intake as intake,
    _eval_run_ch9 as run_mod,
    _eval_sets_ch9 as sets,
    library_eval_completeness as kit,
)
from scripts.bench._eval_api import EXIT_PRECONDITION
from tests.scripts.test_completeness_rows_imports import LibraryProduct
from tests.scripts.test_import_immich import SENTINEL, FakeImmich, seeded


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class ImmichLibraryProduct(LibraryProduct):
    """The recorded library product for the Immich batch route: Immich items carry ``taken_local`` and the
    refs of their albums, whose titles the album items sent first give."""

    def __init__(self, *, drop_times: bool = False) -> None:
        super().__init__(drop_times=drop_times)
        self.wrong_instant = False
        self.kind = 'immich'
        self.titles: dict[str, str] = {}

    def instant(self, item: dict[str, Any]) -> str:
        """The UTC instant the library derives: the wall clock less the offset Immich's zone gives."""
        local = dt.datetime.fromisoformat(item['taken_local'])
        shift = 0 if self.wrong_instant else item.get('offset_minutes', 0)
        return f'{(local - dt.timedelta(minutes=shift)).isoformat()}Z'

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/library/imports/immich/batch'):
            items = json.loads(request.content)['items']
            for item in items:
                if item.get('subject_kind') == 'album':
                    self.titles[item['source_ref']] = item['title']
            photos = [
                {
                    **item,
                    'taken_utc': self.instant(item),
                    'albums': [f'album:{self.titles[a]}' for a in item.get('albums', [])],
                }
                if 'image_id' in item
                else item
                for item in items
            ]
            return httpx.Response(200, json=self.batch(photos))
        return super().handler(request)


@pytest.fixture(scope='module')
def world(tmp_path_factory: pytest.TempPathFactory) -> tuple[FakeImmich, Path, Path]:
    base = tmp_path_factory.mktemp('immich-row')
    fake, _truth = seeded(base)
    key = base / 'key'
    key.write_text(SENTINEL + '\n')
    return fake, base / 'w', key


@pytest.fixture(autouse=True)
def _immich(
    monkeypatch: pytest.MonkeyPatch, world: tuple[FakeImmich, Path, Path]
) -> Iterator[None]:
    fake = world[0]
    before = copy.deepcopy(fake.assets)
    real = sources.immich.Immich
    monkeypatch.setattr(sources.immich, 'RETRY_BACKOFF_SECONDS', 0.0)
    monkeypatch.setattr(
        sources.immich,
        'Immich',
        lambda base, key, timeout: real(base, key, timeout, fake.transport()),
    )
    yield
    fake.assets = before  # a test that changes the source leaves the module's Immich as it found it


def make_run(
    product: ImmichLibraryProduct, world: tuple[FakeImmich, Path, Path], landing: Path
) -> run_mod.Run:
    _fake, work, key = world
    return run_mod.Run(
        api=product.factory('http://product.test', 'p', 5.0),
        project='p',
        work=sets.WorkTree(work),
        root='/data',
        timeout=5,
        import_kind='immich',
        immich=run_mod.ImmichConfig('http://immich.test', key, landing),
    )


def verdicts(
    product: ImmichLibraryProduct, world: tuple[FakeImmich, Path, Path], landing: Path
) -> dict[str, dict[str, Any]]:
    out = intake.row_imports(make_run(product, world, landing), kit.bars_by_name('imports'))
    return {r['bar']: r for r in out}


def test_the_row_imports_first_so_the_library_holds_the_sets_details_when_it_scores(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    by = verdicts(ImmichLibraryProduct(), world, tmp_path / 'landing')
    for name in (
        'import_capture_times_match',
        'import_albums_match',
        'import_favourites_match',
        'import_descriptions_match',
        'import_locations_match',
    ):
        assert (by[name]['k'], by[name]['n'], by[name]['verdict']) == (600, 600, 'pass'), name


def test_a_second_run_changes_nothing_a_source_change_is_applied_and_a_persons_kept(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    fake = world[0]
    by = verdicts(ImmichLibraryProduct(), world, tmp_path / 'landing')
    assert (by['import_second_run_changes']['k'], by['import_second_run_changes']['n']) == (0, 600)
    assert by['import_second_run_changes']['verdict'] == 'pass'
    assert (by['import_source_change_applied']['k'], by['import_source_change_applied']['n']) == (
        10,
        10,
    )
    assert (by['import_person_change_kept']['k'], by['import_person_change_kept']['n']) == (10, 10)
    changed = [
        a
        for a in fake.assets.values()
        if a['exifInfo'].get('description') == 'changed at the source'
    ]
    assert len(changed) == 10  # the change was made in Immich, not sent around it


def test_a_library_that_drops_the_times_scores_zero_on_times_only(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    by = verdicts(ImmichLibraryProduct(drop_times=True), world, tmp_path / 'landing')
    assert by['import_capture_times_match']['k'] == 0
    assert by['import_capture_times_match']['verdict'] == 'fail'
    assert by['import_albums_match']['k'] == 600


def test_a_photo_the_product_refuses_stops_the_row_before_scoring(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    fake = world[0]
    product = ImmichLibraryProduct()
    first = sorted(fake.assets.values(), key=lambda a: a['id'])[0]
    product.refuse = {f'immich/{first["id"]}/{first["originalFileName"]}'}
    with pytest.raises(SystemExit) as stopped:
        verdicts(product, world, tmp_path / 'landing')
    assert stopped.value.code == EXIT_PRECONDITION


def test_an_unsupported_immich_release_stops_the_row(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    fake = world[0]
    fake.version = 'v2.0.0'
    try:
        with pytest.raises(SystemExit) as stopped:
            verdicts(ImmichLibraryProduct(), world, tmp_path / 'landing')
    finally:
        fake.version = 'v3.4.2'
    assert stopped.value.code == EXIT_PRECONDITION


def test_the_row_refuses_the_immich_kind_without_its_options(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    run = make_run(ImmichLibraryProduct(), world, tmp_path / 'landing')
    run.immich = None
    with pytest.raises(SystemExit) as stopped:
        intake.row_imports(run, kit.bars_by_name('imports'))
    assert stopped.value.code == EXIT_PRECONDITION


def test_a_missing_key_file_stops_the_row_without_naming_a_key(
    world: tuple[FakeImmich, Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = make_run(ImmichLibraryProduct(), world, tmp_path / 'landing')
    run.immich = run_mod.ImmichConfig('http://immich.test', tmp_path / 'absent', tmp_path)
    with pytest.raises(SystemExit):
        intake.row_imports(run, kit.bars_by_name('imports'))
    assert SENTINEL not in capsys.readouterr().err


def test_the_command_line_refuses_the_immich_kind_without_its_options(
    world: tuple[FakeImmich, Path, Path],
) -> None:
    argv = ['--work', str(world[1]), '--project', 'p', '--row', 'imports']
    with pytest.raises(SystemExit) as stopped:
        kit.main([*argv, '--import-kind', 'immich', '--immich-url', 'http://immich.test'])
    assert stopped.value.code == 2  # argparse's own exit for a bad option


def test_the_command_line_passes_the_immich_options_to_the_row(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake, work, key = world
    product = ImmichLibraryProduct()
    code = kit.main(
        [
            '--work',
            str(work),
            '--project',
            'p',
            '--row',
            'imports',
            '--import-kind',
            'immich',
            '--immich-url',
            'http://immich.test',
            '--immich-key-file',
            str(key),
            '--immich-landing',
            str(tmp_path / 'landing'),
        ],
        api_for=lambda project: product.factory('http://product.test', project, 5.0),
    )
    out = capsys.readouterr().out
    assert code == 0
    assert 'import_capture_times_match' in out
    assert SENTINEL not in out


def zoned(fake: FakeImmich, hours: int) -> None:
    """What Immich does with a GPS point: it keeps the instant and serves the wall clock of the photo's zone."""
    for asset in fake.assets.values():
        instant = dt.datetime.fromisoformat(asset['fileCreatedAt'].removesuffix('Z'))
        asset['localDateTime'] = f'{(instant + dt.timedelta(hours=hours)).isoformat()}.000Z'
        asset['exifInfo']['timeZone'] = 'Europe/Test'


def test_capture_time_is_scored_on_the_instant_when_immich_serves_another_zones_wall_clock(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    zoned(world[0], 2)
    by = verdicts(ImmichLibraryProduct(), world, tmp_path / 'landing')
    assert (by['import_capture_times_match']['k'], by['import_capture_times_match']['n']) == (
        600,
        600,
    )


def test_a_library_instant_that_is_not_the_truth_instant_fails_the_times(
    world: tuple[FakeImmich, Path, Path], tmp_path: Path
) -> None:
    zoned(world[0], 2)
    product = ImmichLibraryProduct()
    product.wrong_instant = True
    by = verdicts(product, world, tmp_path / 'landing')
    assert by['import_capture_times_match']['k'] == 0
