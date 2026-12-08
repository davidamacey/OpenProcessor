"""Chapter 10 public-set fetchers: reproducible samples, integrity, terms guard, clean Commons event groups."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from scripts.datasets._common import FetchError, download, seeded_sample, sha256_file
from scripts.datasets.ch10_sets import (
    TermsError,
    fitting_sets,
    group_events,
    load_terms,
    require_fitting,
)
from scripts.datasets.fetch_commons_events import exif_day, normalise_page, pick_groups
from scripts.datasets.fetch_lookup_sets import licence_allowed, pick_species


if TYPE_CHECKING:
    from pathlib import Path


def _page(
    licence: str | None,
    *,
    mime: str = 'image/jpeg',
    day: str | None = '2019:12:24 18:30:00',
    user: str = 'u',
) -> dict[str, Any]:
    meta = {'LicenseShortName': {'value': licence}} if licence is not None else {}
    exif = [{'name': 'DateTimeOriginal', 'value': day}] if day else []
    info = {
        'mime': mime,
        'width': 2000,
        'height': 1500,
        'size': 1000,
        'user': user,
        'thumburl': 'https://x/t.jpg',
        'extmetadata': meta,
        'metadata': exif,
    }
    return {'title': 'File:a.jpg', 'imageinfo': [info]}


def _files(user: str, day: str, n: int) -> list[dict[str, Any]]:
    return [{'title': f'{user}-{day}-{i}.jpg', 'user': user, 'day': day} for i in range(n)]


def test_same_seed_same_samples() -> None:
    pool = [f'id{i:04d}' for i in range(500)]
    assert seeded_sample(pool, 50, 10) == seeded_sample(pool, 50, 10)
    assert seeded_sample(pool, 50, 10) != seeded_sample(pool, 50, 11)
    members = [f'p/images_train/{s}/{i}.jpg' for s in range(40) for i in range(60)]
    assert pick_species(members, 10) == pick_species(members, 10)
    assert len(pick_species(members, 10)) == 20
    assert {len(v) for v in pick_species(members, 10).values()} == {10}
    groups = group_events(
        _files('a', '2020-01-01', 30) + _files('b', '2020-01-02', 30), min_photos=6
    )
    assert pick_groups(
        groups, max_groups=2, max_per_uploader=2, max_photos=12, seed=10
    ) == pick_groups(groups, max_groups=2, max_per_uploader=2, max_photos=12, seed=10)


def test_changed_hash_is_refused(tmp_path: Path) -> None:
    src = tmp_path / 'src.bin'
    src.write_bytes(b'abc')
    dest = tmp_path / 'out' / 'dest.bin'
    with pytest.raises(FetchError):
        download(src.as_uri(), dest, expected_sha256='0' * 64, retries=1)
    assert not dest.exists()
    good = download(src.as_uri(), dest, expected_sha256=sha256_file(src), retries=1)
    assert good.read_bytes() == b'abc'


def test_numbers_only_set_is_never_a_fitting_set() -> None:
    terms = load_terms()
    for name in ('dogfacenet', 'utility_kinds_rico', 'pec_subset'):
        assert name not in fitting_sets(terms)
        with pytest.raises(TermsError):
            require_fitting(terms, name)
    with pytest.raises(TermsError):
        require_fitting(terms, 'a_set_with_no_recorded_terms')
    require_fitting(terms, 'xm3600')


@pytest.mark.parametrize(
    'licence', ['CC BY-NC 2.0', 'CC BY-NC-SA 4.0', 'CC BY-ND 2.0', '', None, 'All rights reserved']
)
def test_commons_file_without_a_reuse_licence_is_dropped(licence: str | None) -> None:
    assert normalise_page(_page(licence)) is None


@pytest.mark.parametrize('licence', ['CC BY 4.0', 'CC BY-SA 3.0', 'CC0', 'Public domain'])
def test_commons_file_with_a_reuse_licence_is_kept(licence: str) -> None:
    assert normalise_page(_page(licence)) is not None


def test_commons_file_needs_exif_day_and_jpeg() -> None:
    assert normalise_page(_page('CC BY 4.0', day=None)) is None
    assert normalise_page(_page('CC BY 4.0', day='0000:00:00 00:00:00')) is None
    assert normalise_page(_page('CC BY 4.0', mime='image/png')) is None
    assert exif_day([{'name': 'DateTimeOriginal', 'value': '2012:01:01 19:19:20'}]) == '2012-01-01'


def test_two_uploaders_or_two_days_are_two_groups() -> None:
    files = (
        _files('a', '2020-01-01', 7)
        + _files('b', '2020-01-01', 7)
        + _files('a', '2020-01-02', 7)
        + _files('c', '2020-01-03', 3)
    )
    groups = group_events(files, min_photos=6)
    assert sorted(groups) == [('a', '2020-01-01'), ('a', '2020-01-02'), ('b', '2020-01-01')]


def test_gld_licence_filter() -> None:
    assert licence_allowed('CC BY-SA 3.0(http://creativecommons.org/licenses/by-sa/3.0)')
    assert licence_allowed('GFDL(http://x)/CC-BY-SA-3.0-2.5(http://y)')
    assert not licence_allowed('CC BY-NC 2.0(http://z)')
    assert not licence_allowed('CC-BY-NC-SA-3.0')
    assert not licence_allowed('GFDL(http://x)')
