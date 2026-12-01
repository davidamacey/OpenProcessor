"""``scripts/library/import_apple.py``: an iCloud Photos data copy and a Mac library exported by osxphotos, read as
research note RN11 (docs/research/import_apple_photos.md) says, against a recorded product (no server, no database).

The small CSV files under ``fixtures/apple`` are written from the note's documented layout; the photos are
made-up bytes. ``tests/scripts/_import_product.Product`` answers the three routes an import script calls.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from typing import TYPE_CHECKING, Any

import pytest

from scripts.library import _apple_pairing as pairing, import_apple as apple
from tests.scripts._import_product import Product


if TYPE_CHECKING:
    from pathlib import Path

FIXTURES = __import__('pathlib').Path(__file__).parent / 'fixtures' / 'apple'
PART1, PART2 = 'iCloud Photos Part 1 of 2', 'iCloud Photos Part 2 of 2'
KIND = 'apple_photos'


def _part(root: Path, name: str, fixture: str, media: dict[str, bytes]) -> Path:
    """One unpacked part: ``Photos/`` with the media and the details file, plus the fixture's album folders."""
    part = root / name
    (part / 'Photos').mkdir(parents=True)
    for file in (FIXTURES / 'icloud' / fixture).iterdir():
        if file.is_dir():
            shutil.copytree(file, part / file.name)
        else:
            shutil.copy(file, part / 'Photos' / file.name)
    for photo, data in media.items():
        (part / 'Photos' / photo).write_bytes(data)
    return part


def _copy(root: Path) -> Path:
    """The data copy of the notes' sample: two parts that both hold ``IMG_0403.JPG`` (two different photos)."""
    _part(
        root,
        PART1,
        'part1',
        {
            'IMG_0403.JPG': b'part one 0403',
            'IMG_0500.JPG': b'part one 0500',
            'IMG_0600.JPG': b'part one 0600 hidden',
            'IMG_0700.JPG': b'part one 0700 deleted',
            'IMG_NOROW.JPG': b'part one with no row',
        },
    )
    _part(
        root,
        PART2,
        'part2',
        {
            'IMG_0403.JPG': b'part two 0403',
            'IMG_0900.JPG': b'part two 0900',
            'IMG_0901.JPG': b'part two 0901',
        },
    )
    return root


def _run(product: Product, *argv: str, report: Path | None = None, project: str = 'holiday') -> int:
    extra = ['--report', str(report)] if report else []
    return apple.run(['--project', project, *argv, *extra], api_factory=product.factory)


def _items(product: Product) -> dict[str, dict[str, Any]]:
    return {i['source_ref']: i for i in product.sent if i.get('subject_kind', 'photo') == 'photo'}


# ------------------------------------------------------------------ the date and the flags


@pytest.mark.parametrize(
    ('text', 'want'),
    [
        ('Thursday August 29,2013 7:08 AM GMT', '2013-08-29T07:08:00Z'),
        ('Monday March 3,2014 12:05 PM GMT', '2014-03-03T12:05:00Z'),
        ('Sunday June 1,2014 12:30 AM GMT', '2014-06-01T00:30:00Z'),
        ('Wednesday December 25,2019 11:59 PM GMT', '2019-12-25T23:59:00Z'),
    ],
)
def test_the_creation_date_is_read_as_the_note_documents_it(text: str, want: str) -> None:
    assert pairing.parse_creation(text) == want


@pytest.mark.parametrize(
    'text',
    [
        'Monday June 2,2014 6:00 AM PST',  # a zone word the note has not seen
        'Monday June 2,2014 6:00 AM',  # no zone: never a guess
        'Friday August 29,2013 7:08 AM GMT',  # 29 August 2013 was a Thursday
        '2013-08-29T07:08:00Z',
        'Donnerstag August 29,2013 7:08 AM GMT',
        'Thursday Augustus 29,2013 7:08 AM GMT',
        'Thursday August 32,2013 7:08 AM GMT',
        'Thursday August 29,2013 13:08 PM GMT',
        '',
    ],
)
def test_any_other_date_is_not_read_and_never_guessed(text: str) -> None:
    assert pairing.parse_creation(text) is None


def test_only_a_yes_or_a_no_is_a_flag() -> None:
    assert (pairing.parse_flag('yes'), pairing.parse_flag('no')) == (True, False)
    assert [pairing.parse_flag(t) for t in ('true', '1', '', 'maybe')] == [None] * 4


def test_the_details_are_read_by_column_name_and_unknown_columns_are_named() -> None:
    details = pairing.read_details(FIXTURES / 'icloud' / 'part2' / 'Photo Details-1.csv')
    assert details.unknown_columns == ['cloudState']
    assert details.missing_columns == []
    by_name = {r.name: r for r in details.rows}
    assert by_name['IMG_0900.JPG'].taken_utc == '2014-06-01T00:30:00Z'
    assert by_name['IMG_0901.JPG'].taken_utc is None  # PST
    assert any('IMG_0901.JPG' in p and 'PST' in p for p in details.problems)


def test_a_details_file_without_the_hidden_column_is_unreadable_not_guessed(tmp_path: Path) -> None:
    path = tmp_path / 'Photo Details.csv'
    path.write_text('imgName,favorite,deleted,originalCreationDate\nA.JPG,no,no,x\n')
    details = pairing.read_details(path)
    assert details.missing_columns == ['hidden']
    assert details.rows == []


def test_two_rows_for_one_name_that_disagree_pair_with_nothing() -> None:
    def row(date: str | None) -> pairing.DetailRow:
        return pairing.DetailRow(
            'A.JPG', favourite=False, hidden=False, deleted=False, taken_utc=date
        )

    both = pairing.pair_part([row('2014-01-01T00:00:00Z'), row('2015-01-01T00:00:00Z')], ['A.JPG'])
    assert both.paired == {}
    assert 'A.JPG' in both.ambiguous
    same = pairing.pair_part([row('2014-01-01T00:00:00Z'), row('2014-01-01T00:00:00Z')], ['A.JPG'])
    assert set(same.paired) == {'A.JPG'}


def test_rows_and_files_that_do_not_meet_are_listed() -> None:
    row = pairing.DetailRow('A.JPG', favourite=None, hidden=False, deleted=False, taken_utc=None)
    found = pairing.pair_part([row], ['B.JPG'])
    assert found.rows_without_file == ['A.JPG']
    assert found.files_without_row == ['B.JPG']


def test_a_file_name_found_twice_in_one_part_is_ambiguous() -> None:
    row = pairing.DetailRow('A.JPG', favourite=None, hidden=False, deleted=False, taken_utc=None)
    found = pairing.pair_part([row], ['A.JPG', 'A.JPG'])
    assert found.paired == {}
    assert 'A.JPG' in found.ambiguous


# ------------------------------------------------------------------ a whole run over the data copy


def test_a_row_pairs_only_with_a_file_of_its_own_part(tmp_path: Path) -> None:
    root = _copy(tmp_path / 'copy')
    product = Product(KIND)
    assert _run(product, '--icloud', str(root)) == 0
    items = _items(product)
    first, second = items[f'{PART1}/Photos/IMG_0403.JPG'], items[f'{PART2}/Photos/IMG_0403.JPG']
    assert first['image_id'] != second['image_id']  # two photos with one name
    assert first['taken_utc'] == '2013-08-29T07:08:00Z'
    assert second['taken_utc'] == '2014-03-03T12:05:00Z'
    assert first['favourite'] is True
    assert 'favourite' not in second  # a "no" is "not stated", never written as false


def test_albums_are_sent_first_and_once_and_name_their_photos_by_the_part_and_name(
    tmp_path: Path,
) -> None:
    root = _copy(tmp_path / 'copy')
    product = Product(KIND)
    assert _run(product, '--icloud', str(root)) == 0
    sent = product.sent
    albums = [i for i in sent if i.get('subject_kind') == 'album']
    assert albums == [{'subject_kind': 'album', 'source_ref': 'album:Trip', 'title': 'Trip'}]
    assert sent[: len(albums)] == albums
    items = _items(product)
    assert items[f'{PART1}/Photos/IMG_0403.JPG']['albums'] == ['album:Trip']
    assert items[f'{PART1}/Photos/IMG_0500.JPG']['albums'] == ['album:Trip']
    assert (
        'albums' not in items[f'{PART2}/Photos/IMG_0403.JPG']
    )  # the other part's photo is not in Trip


def test_hidden_deleted_and_unmatched_are_counted_and_the_report_names_what_it_did_not_read(
    tmp_path: Path,
) -> None:
    root = _copy(tmp_path / 'copy')
    product = Product(KIND)
    report = tmp_path / 'report.json'
    assert _run(product, '--icloud', str(root), report=report) == 0
    body = json.loads(report.read_text())
    counts, lists = body['counts'], body['lists']
    assert counts['hidden photos not brought in'] == 1
    assert counts['deleted photos not brought in'] == 1
    assert not any('IMG_0600' in i or 'IMG_0700' in i for i in product.ingested)
    assert any(i.endswith('IMG_NOROW.JPG') for i in product.ingested)  # uploaded, no claim
    assert (
        f'{PART1}/Photos/IMG_NOROW.JPG' not in _items(product)
        or not {
            'taken_utc',
            'favourite',
        }
        & _items(product)[f'{PART1}/Photos/IMG_NOROW.JPG'].keys()
    )
    assert any('IMG_ROWONLY.JPG' in line for line in lists['rows with no file'])
    assert any('IMG_NOROW.JPG' in line for line in lists['files with no row'])
    assert any('cloudState' in line for line in lists['columns not recognised'])
    assert any('IMG_0901.JPG' in line and 'PST' in line for line in lists['values not read'])
    assert any('Odd.csv' in line and 'Images' in line for line in lists['album files not read'])
    assert counts['memories files not read'] == 1
    # an unreadable date does not stop the photo
    assert 'taken_utc' not in _items(product)[f'{PART2}/Photos/IMG_0901.JPG']
    assert f'{PART2}/Photos/IMG_0901.JPG' in _items(product)


def test_hidden_photos_come_in_as_archived_only_when_asked(tmp_path: Path) -> None:
    root = _copy(tmp_path / 'copy')
    product = Product(KIND)
    report = tmp_path / 'report.json'
    assert _run(product, '--icloud', str(root), '--include-hidden', report=report) == 0
    hidden = _items(product)[f'{PART1}/Photos/IMG_0600.JPG']
    assert hidden['archived'] is True
    assert hidden['taken_utc'] == '2014-02-01T08:00:00Z'
    counts = json.loads(report.read_text())['counts']
    assert counts['hidden photos brought in as archived'] == 1
    assert 'hidden photos not brought in' not in counts
    assert counts['deleted photos not brought in'] == 1  # deleted is never brought in
    assert not any('IMG_0700' in i for i in product.ingested)
    assert 'archived' not in _items(product)[f'{PART1}/Photos/IMG_0403.JPG']


def test_a_second_run_sends_the_same_details_so_the_product_finds_nothing_to_change(
    tmp_path: Path,
) -> None:
    root = _copy(tmp_path / 'copy')
    first, second = Product(KIND), Product(KIND)
    assert _run(first, '--icloud', str(root)) == 0
    assert _run(second, '--icloud', str(root)) == 0
    assert first.batches == second.batches
    assert first.batches


def test_a_kept_change_is_the_products_answer_and_is_reported(tmp_path: Path) -> None:
    root = _copy(tmp_path / 'copy')
    product = Product(KIND)
    original = product.handler

    def handler(request: Any) -> Any:
        response = original(request)
        if request.url.path.endswith('/batch'):
            body = json.loads(request.content)
            return type(response)(
                200,
                json={
                    'written': 0,
                    'unchanged': len(body['items']) - 2,
                    'kept_person_change': 2,
                    'refused': 0,
                    'no_zone': 0,
                    'refusals': [],
                },
            )
        return response

    product.handler = handler  # type: ignore[method-assign]
    report = tmp_path / 'r.json'
    assert _run(product, '--icloud', str(root), report=report) == 0
    assert json.loads(report.read_text())['counts']['kept your change'] == 2


def test_a_dry_run_pairs_and_reports_and_sends_nothing(tmp_path: Path) -> None:
    root = _copy(tmp_path / 'copy')
    product = Product(KIND)
    report = tmp_path / 'report.json'
    assert _run(product, '--icloud', str(root), '--dry-run', report=report) == 0
    assert product.uploads == []
    assert product.batches == []
    counts = json.loads(report.read_text())['counts']
    assert counts['hidden photos not brought in'] == 1
    assert counts['photo files'] == 6


def test_a_part_whose_details_cannot_be_read_uploads_nothing_of_it_and_fails_the_run(
    tmp_path: Path,
) -> None:
    root = _copy(tmp_path / 'copy')
    (root / PART2 / 'Photos' / 'Photo Details-1.csv').write_text('name,when\nA.JPG,x\n')
    product = Product(KIND)
    report = tmp_path / 'report.json'
    assert _run(product, '--icloud', str(root), report=report) == 1
    assert not any(i.startswith(PART2) for i in product.ingested)
    assert json.loads(report.read_text())['counts']['parts not read'] == 1
    assert any(i.startswith(PART1) for i in product.ingested)


def test_a_folder_that_is_no_data_copy_is_a_missing_precondition(tmp_path: Path) -> None:
    (tmp_path / 'empty').mkdir()
    assert _run(Product(KIND), '--icloud', str(tmp_path / 'empty')) == 3


def test_no_source_is_a_bad_option() -> None:
    assert _run(Product(KIND)) == 2


# ------------------------------------------------------------------ zip parts


def _zip_part(folder: Path, zip_name: str, part_dir: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / zip_name
    with zipfile.ZipFile(target, 'w') as bundle:
        for file in sorted(part_dir.rglob('*')):
            if file.is_file():
                bundle.write(file, f'{part_dir.name}/{file.relative_to(part_dir)}')
    return target


def test_zip_parts_pair_inside_their_own_zip_and_an_identical_copy_is_one_part(
    tmp_path: Path,
) -> None:
    loose = _copy(tmp_path / 'loose')
    zips = tmp_path / 'zips'
    one = _zip_part(zips, f'{PART1}.zip', loose / PART1)
    _zip_part(zips, f'{PART2}.zip', loose / PART2)
    shutil.copy(one, zips / f'{PART1} (1).zip')
    product = Product(KIND)
    report = tmp_path / 'report.json'
    unpacked = tmp_path / 'unpacked'
    assert _run(product, '--icloud', str(zips), '--unpack-to', str(unpacked), report=report) == 0
    items = _items(product)
    assert items[f'{PART1}/Photos/IMG_0403.JPG']['taken_utc'] == '2013-08-29T07:08:00Z'
    assert items[f'{PART2}/Photos/IMG_0403.JPG']['taken_utc'] == '2014-03-03T12:05:00Z'
    assert not any('(1)' in ref for ref in items)
    assert json.loads(report.read_text())['counts']['duplicate archive copies ignored'] == 1


def test_zip_parts_need_a_folder_to_unpack_into(tmp_path: Path) -> None:
    loose = _copy(tmp_path / 'loose')
    zips = tmp_path / 'zips'
    _zip_part(zips, f'{PART1}.zip', loose / PART1)
    assert _run(Product(KIND), '--icloud', str(zips)) == 2


def test_a_member_that_would_leave_the_folder_refuses_the_whole_copy(tmp_path: Path) -> None:
    zips = tmp_path / 'zips'
    zips.mkdir()
    with zipfile.ZipFile(zips / f'{PART1}.zip', 'w') as bundle:
        bundle.writestr('../escape.txt', b'x')
    product = Product(KIND)
    assert _run(product, '--icloud', str(zips), '--unpack-to', str(tmp_path / 'out')) == 3
    assert product.uploads == []
    assert not (tmp_path / 'escape.txt').exists()


def test_help_cites_the_note_and_names_the_data_copy() -> None:
    text = apple.build_parser().format_help()
    assert 'docs/research/import_apple_photos.md' in text
    assert '--icloud' in text
