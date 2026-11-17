"""R0: the layout and parsing checks of the public-set fetchers, on tiny hand-written fixtures."""

from __future__ import annotations

import datetime as dt
import json
import struct
from typing import TYPE_CHECKING

import pytest

from scripts.datasets import (
    fetch_cew,
    fetch_genki4k,
    fetch_icc_profile,
    fetch_openalpr_endtoend as alpr,
    fetch_utility_photos,
)
from scripts.datasets._common import FetchError
from scripts.research import count_setp_groups as groups


if TYPE_CHECKING:
    from pathlib import Path


def test_register_refuses_empty_licence() -> None:
    assert alpr.require_licence(' CC0-1.0 ') == 'CC0-1.0'
    for empty in ('', '   '):
        with pytest.raises(FetchError, match='empty licence'):
            alpr.require_licence(empty)


def test_openalpr_missing_text_file_names_it() -> None:
    with pytest.raises(FetchError, match=r'endtoend/eu/eu2\.txt'):
        alpr.pair_files(['endtoend/eu/eu1.jpg', 'endtoend/eu/eu1.txt', 'endtoend/eu/eu2.jpg'])


def test_openalpr_pairs_skip_usimages_and_pngs() -> None:
    paths = [
        'endtoend/br/a.jpg',
        'endtoend/br/a.txt',
        'endtoend/usimages/x.png',
        'endtoend/br/b.png',
        'README.md',
    ]
    assert alpr.pair_files(paths) == [('endtoend/br/a.jpg', 'endtoend/br/a.txt')]


def test_openalpr_plate_file_reads_every_line_and_refuses_empty_text() -> None:
    text = 'a.jpg\t1\t2\t3\t4\tABC123\n\na.jpg\t5\t6\t7\t8\tXY 99\n'
    assert alpr.read_plate_file(text, 'a.txt') == ['ABC123', 'XY 99']
    with pytest.raises(FetchError, match=r'a\.txt'):
        alpr.read_plate_file('a.jpg\t1\t2\t3\t4\t\n', 'a.txt')


def test_openalpr_summary_counts_per_country(tmp_path: Path) -> None:
    (tmp_path / 'endtoend/eu').mkdir(parents=True)
    (tmp_path / 'endtoend/eu/e.txt').write_text('e.jpg\t1\t2\t3\t4\tAA1\ne.jpg\t1\t2\t3\t4\tBB2\n')
    assert alpr.summarise(tmp_path, [('endtoend/eu/e.jpg', 'endtoend/eu/e.txt')]) == {
        'eu': {'images': 1, 'plates': 2}
    }


def _icc(size: int = 128, signature: bytes = b'acsp') -> bytes:
    data = bytearray(size)
    data[:4] = struct.pack('>I', size)
    data[36:40] = signature
    return bytes(data)


def test_icc_header_checks() -> None:
    fetch_icc_profile.check_icc_header(_icc())
    with pytest.raises(FetchError, match='signature'):
        fetch_icc_profile.check_icc_header(_icc(signature=b'xxxx'))
    with pytest.raises(FetchError, match='size field'):
        fetch_icc_profile.check_icc_header(_icc() + b'\0')


def test_genki_labels_and_layout() -> None:
    rows = fetch_genki4k.parse_labels('1 -0.02 0.0 0.0\n0 0.40 0.1 0.1\n0 -0.35 0.0 0.0\n')
    assert fetch_genki4k.summarise(rows) == {
        'faces': 3,
        'smile': 1,
        'frontal_abs_yaw_le_0.35': 2,
    }
    with pytest.raises(FetchError, match='smile label 2'):
        fetch_genki4k.parse_labels('2 0 0 0\n')
    with pytest.raises(FetchError, match=r'files/file0002\.jpg'):
        fetch_genki4k.check_layout(['files/file0001.jpg'], rows[:2])


CLASSES = 'LabelName,DisplayName\n/m/a,Screenshot\n/m/b,Whiteboard\n/m/c,Document\n/m/d,Receipt\n'
LABELS = (
    'ImageID,Source,LabelName,Confidence\n'
    'i1,verification,/m/a,1\n'
    'i2,verification,/m/a,0\n'
    'i3,verification,/m/b,1\n'
    'i4,verification,/m/x,1\n'
    'i5,verification,/m/a,1\n'
)
IMAGES = (
    'ImageID,License\n'
    'i1,https://creativecommons.org/licenses/by/2.0/\n'
    'i2,https://creativecommons.org/licenses/by/2.0/\n'
    'i3,https://creativecommons.org/licenses/by-nc/2.0/\n'
    'i5,https://creativecommons.org/licenses/by/2.0/\n'
)


def test_utility_positive_only_and_cc_by_only() -> None:
    mids = fetch_utility_photos.resolve_classes(CLASSES)
    positives = fetch_utility_photos.verified_positives(LABELS, mids)
    assert sorted(i for i, _, _ in positives) == ['i1', 'i3', 'i5']
    rows = fetch_utility_photos.select(
        positives, fetch_utility_photos.licences(IMAGES), 'test', per_class=10
    )
    assert [r['image_id'] for r in rows] == ['i1', 'i5']
    capped = fetch_utility_photos.select(
        positives, fetch_utility_photos.licences(IMAGES), 'test', per_class=1
    )
    assert [r['image_id'] for r in capped] == ['i1']


def test_utility_missing_class_is_an_error() -> None:
    with pytest.raises(FetchError, match='Receipt'):
        fetch_utility_photos.resolve_classes('LabelName,DisplayName\n/m/a,Screenshot\n')


def test_cew_counts_faces_per_class_and_refuses_a_short_folder() -> None:
    root = fetch_cew.ROOT
    names = [f'{root}/ClosedFace/c{i}.jpg' for i in range(1192)]
    names += [f'{root}/OpenFace/o{i}.jpg' for i in range(1231)] + [f'{root}/OpenFace/Thumbs.db']
    assert fetch_cew.count_faces(names) == {'ClosedFace': 1192, 'OpenFace': 1231}
    with pytest.raises(FetchError, match='ClosedFace: 1191 faces'):
        fetch_cew.count_faces(names[1:])


def _t(second: int) -> dt.datetime:
    return dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC) + dt.timedelta(seconds=second)


def _sizes(times: list[dt.datetime | None]) -> list[int]:
    entries: list[groups.Entry] = [(t, '') for t in times]
    return [len(g) for g in groups.burst_groups(entries, 10, 3)]


def test_groups_chain_of_three_nine_seconds_apart_is_one_group() -> None:
    assert _sizes([_t(0), _t(9), _t(18)]) == [3]


def test_groups_eleven_seconds_apart_is_none() -> None:
    assert _sizes([_t(0), _t(11), _t(22)]) == []


def test_groups_photo_without_time_is_not_counted() -> None:
    assert _sizes([_t(0), None, _t(9)]) == []
    rep = groups.report([(t, '') for t in (_t(0), None, _t(5), _t(9))], 10, 3)
    assert rep['with_capture_time'] == 3
    assert rep['groups'] == 1


def test_groups_report_holds_numbers_only() -> None:
    rep = groups.report([(t, '') for t in (_t(0), _t(1), _t(2), _t(100))], 10, 3)
    assert all(isinstance(v, int | float | dict) for v in rep.values())
    assert json.dumps(rep).count('/') == 0


def test_groups_exactly_ten_seconds_apart_still_chains() -> None:
    assert _sizes([_t(0), _t(10), _t(20)]) == [3]


def test_groups_chain_only_within_one_camera() -> None:
    mixed: list[groups.Entry] = [
        (_t(0), 'A'),
        (_t(10), 'B'),
        (_t(20), 'A'),
        (_t(30), 'B'),
        (_t(40), 'A'),
        (_t(50), 'B'),
    ]
    assert groups.burst_groups(mixed, 10, 3) == []
    assert groups.burst_groups([(_t(0), 'A'), (_t(4), 'A'), (_t(8), 'A'), (_t(5), 'B')], 10, 3) == [
        [0, 1, 2]
    ]
