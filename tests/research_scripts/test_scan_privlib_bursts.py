"""R0: the burst and Live Photo grouping of the private-library scan, on hand-made rows."""

from __future__ import annotations

import json

from scripts.research import scan_privlib_bursts as scan


def _line(directory: str, name: str, **tags: str) -> str:
    return '\t'.join([directory, name, *[tags.get(t, '-') for t in scan.TAGS]])


def test_parse_line_joins_the_path_and_drops_missing_tags() -> None:
    row = scan.parse_line(_line('/d', 'a.heic', BurstUUID='B1', Make='Apple'))
    assert row == {'path': '/d/a.heic', 'BurstUUID': 'B1', 'Make': 'Apple'}
    assert scan.parse_line('too\tfew') is None
    assert scan.parse_line('-\t-' + '\t-' * len(scan.TAGS)) is None


def _rows(*lines: str) -> list[dict[str, str]]:
    return [r for ln in lines if (r := scan.parse_line(ln))]


def test_bursts_need_two_photos_and_are_in_time_order() -> None:
    rows = _rows(
        _line('/d', 'b.heic', BurstUUID='X', DateTimeOriginal='2026:01:01 10:00:02'),
        _line('/d', 'a.heic', BurstUUID='X', DateTimeOriginal='2026:01:01 10:00:01'),
        _line('/d', 'c.heic', BurstUUID='Y', DateTimeOriginal='2026:01:01 11:00:00'),
        _line('/d', 'd.heic'),
    )
    groups = scan.group_bursts(rows)
    assert list(groups) == ['X']
    assert [r['path'] for r in groups['X']] == ['/d/a.heic', '/d/b.heic']


def test_live_photo_pairs_match_by_content_identifier() -> None:
    rows = _rows(
        _line('/d', 'a.heic', ContentIdentifier='C1'),
        _line('/d', 'a.mov', ContentIdentifier='C1'),
        _line('/d', 'b.jpg', ContentIdentifier='C2'),
        _line('/d', 'z.MOV', ContentIdentifier='C3'),
        _line('/d', 'n.heic'),
    )
    pairs, counts = scan.pair_live_photos(rows)
    assert pairs == [('/d/a.heic', '/d/a.mov')]
    assert counts['paired'] == 1
    assert counts['image_ids_without_movie'] == 1
    assert counts['movie_ids_without_image'] == 1


def test_summary_holds_numbers_only() -> None:
    rows = _rows(
        _line('/private/place', 'a.heic', BurstUUID='X'),
        _line('/private/place', 'b.heic', BurstUUID='X'),
    )
    bursts = scan.group_bursts(rows)
    _, counts = scan.pair_live_photos(rows)
    text = json.dumps(scan.summary(rows, bursts, counts))
    assert 'private' not in text
    assert json.loads(text)['burst_groups_of_2_or_more'] == 1
