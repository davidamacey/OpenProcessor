"""The chapter 9 imports row (lane EK9) against a recorded product that keeps what the batch route is sent.

The row runs the Takeout import script itself, so the library holds the set's details before anything is
scored; the first run is what is scored and a repeat of it must change nothing.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_rows_intake as intake,
    _eval_run_ch9 as run_mod,
    _eval_sets_ch9 as sets,
    _eval_sets_import as imp,
    _eval_wire_ch9 as wire,
    library_eval_completeness as kit,
)
from scripts.bench._eval_api import EXIT_PRECONDITION
from tests.scripts._import_product import Product
from tests.scripts.test_completeness_eval import SRC
from tests.scripts.test_import_takeout import jpegs


if TYPE_CHECKING:
    from pathlib import Path

DETAIL = re.compile(r'/library/photos/(?P<key>[^/]+)$')


class LibraryProduct(Product):
    """A product that stores each photo's details as the batch route is sent them, remembers each item's last
    values (so a repeat is "unchanged") and keeps a person's caption against a later source change."""

    def __init__(self, *, drop_times: bool = False) -> None:
        super().__init__('takeout')
        self.drop_times = drop_times
        self.photos: dict[str, dict[str, Any]] = {}
        self.albums: set[str] = set()
        self.last: dict[str, dict[str, Any]] = {}
        self.person: set[str] = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/library/imports/takeout/batch'):
            return httpx.Response(200, json=self.batch(json.loads(request.content)['items']))
        if path.endswith(wire.MEDIA_TEXT):
            body = json.loads(request.content)
            for image_id in body['selection']['media_ids']:
                self.photos[image_id]['description'] = body['caption']
                self.person.add(image_id)
            return httpx.Response(200, json={})
        if found := DETAIL.search(path):
            return httpx.Response(200, json=self.detail(self.photos[found['key']]))
        return super().handler(request)

    def batch(self, items: list[dict[str, Any]]) -> dict[str, int | list[str] | str]:
        count = {'written': 0, 'unchanged': 0, 'kept_person_change': 0}
        for item in items:
            ref = item['source_ref']
            if item.get('subject_kind', 'photo') == 'album':
                count['unchanged' if ref in self.albums else 'written'] += 1
                self.albums.add(ref)
                continue
            sent = {k: v for k, v in item.items() if k != 'source_ref'}
            if self.last.get(ref) == sent:
                count['unchanged'] += 1
                continue
            self.last[ref] = sent
            if item['image_id'] in self.person:
                count['kept_person_change'] += 1
                continue
            count['written'] += 1
            taken = None if self.drop_times else item.get('taken_utc', '').removesuffix('Z') or None
            self.photos[item['image_id']] = {
                'taken_local': taken,
                'albums': [a.removeprefix('album:') for a in item.get('albums', [])],
                'favourite': item.get('favourite', False),
                'description': item.get('description'),
                'latitude': item.get('latitude'),
                'longitude': item.get('longitude'),
            }
        return {
            **count,
            'n_items': len(items),
            'refused': 0,
            'no_zone': 0,
            'refusals': [],
            'sentence': '',
        }

    @staticmethod
    def detail(photo: dict[str, Any]) -> dict[str, Any]:
        located = photo['latitude'] is not None
        return {
            'capture': {
                'taken_local': photo['taken_local'],
                'location': {'latitude': photo['latitude'], 'longitude': photo['longitude']}
                if located
                else None,
            },
            'albums': [{'title': a} for a in photo['albums']],
            'annotations': {'favourite': photo['favourite']},
            'caption': photo['description'],
        }


@pytest.fixture(scope='module')
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp('imports-row')
    photos = jpegs(base / 'pool', imp.IMPORT_PHOTOS)
    imp.make_takeout(sets.WorkTree(base / 'w'), photos, SRC, seed=7)
    return base / 'w'


def make_run(product: Product, work: Path, kind: str = 'takeout') -> run_mod.Run:
    return run_mod.Run(
        api=product.factory('http://product.test', 'p', 5.0),
        project='p',
        work=sets.WorkTree(work),
        root='/data',
        timeout=5,
        import_kind=kind,
    )


def verdicts(product: Product, work: Path) -> dict[str, dict[str, Any]]:
    out = intake.row_imports(make_run(product, work), kit.bars_by_name('imports'))
    return {r['bar']: r for r in out}


def test_the_row_imports_first_so_the_library_holds_the_sets_details_when_it_scores(
    work: Path,
) -> None:
    by = verdicts(LibraryProduct(), work)
    for name in (
        'import_capture_times_match',
        'import_albums_match',
        'import_favourites_match',
        'import_descriptions_match',
        'import_locations_match',
    ):
        assert (by[name]['k'], by[name]['n'], by[name]['verdict']) == (600, 600, 'pass'), name


def test_a_second_run_changes_nothing_and_a_source_change_is_applied_and_a_persons_kept(
    work: Path,
) -> None:
    by = verdicts(LibraryProduct(), work)
    assert (by['import_second_run_changes']['k'], by['import_second_run_changes']['n']) == (0, 600)
    assert by['import_second_run_changes']['verdict'] == 'pass'
    assert (by['import_source_change_applied']['k'], by['import_source_change_applied']['n']) == (
        10,
        10,
    )
    assert (by['import_person_change_kept']['k'], by['import_person_change_kept']['n']) == (10, 10)


def test_a_library_that_drops_the_times_scores_zero_on_times_only(work: Path) -> None:
    by = verdicts(LibraryProduct(drop_times=True), work)
    assert by['import_capture_times_match']['k'] == 0
    assert by['import_capture_times_match']['verdict'] == 'fail'
    assert by['import_albums_match']['k'] == 600


def test_a_photo_the_product_refuses_stops_the_row_before_scoring(work: Path) -> None:
    product = LibraryProduct()
    first = sorted((work / 'takeout').rglob('*.jpg'))[0].name
    product.refuse = {
        f'{p.parent.name}/{p.name}' for p in (work / 'takeout').rglob('*.jpg') if p.name == first
    }
    with pytest.raises(SystemExit) as stopped:
        verdicts(product, work)
    assert stopped.value.code == EXIT_PRECONDITION


def test_the_immich_set_is_not_driven_by_this_row(work: Path) -> None:
    with pytest.raises(SystemExit) as stopped:
        intake.row_imports(make_run(LibraryProduct(), work, 'immich'), kit.bars_by_name('imports'))
    assert stopped.value.code == EXIT_PRECONDITION
