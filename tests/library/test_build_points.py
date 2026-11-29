"""The maintainer script's query is the domain's rule, and it stops cleanly without DuckDB or licence texts."""

from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING

import pytest

from scripts.datasets import build_points
from src.domain import points_of_interest as poi


if TYPE_CHECKING:
    from pathlib import Path


def _licences(directory: Path) -> Path:
    for name in build_points.LICENCE_FILES:
        (directory / name).write_text(f'text of {name}', encoding='utf-8')
    return directory


def test_the_query_names_exactly_the_landmark_classes_and_the_confidence_floor_of_the_domain() -> (
    None
):
    sql = build_points.landmarks_sql('2026-11-18.0')
    listed = re.search(r'taxonomy\.primary IN \(([^)]*)\)', sql)
    assert listed
    assert set(re.findall(r"'([^']*)'", listed.group(1))) == set(poi.LANDMARK_KINDS)
    assert set(re.findall(r"endswith\(taxonomy\.primary, '([^']*)'\)", sql)) == set(
        poi.LANDMARK_SUFFIXES
    )
    assert f'confidence >= {poi.MIN_CONFIDENCE}' in sql
    assert f"<> '{poi.CLOSED_STATUS}'" in sql
    assert 'theme=places/type=place' in sql
    assert 'release/2026-11-18.0/' in sql
    assert 'id::varchar AS id' in sql  # the GERS id is the landmark's stable key
    assert sql.index('AS id') < sql.index('AS name')  # the column order of poi.CSV_COLUMNS


def test_a_country_subset_is_part_of_the_where_clause_only_when_asked() -> None:
    assert 'country IN' not in build_points.landmarks_sql('2026-11-18.0')
    assert "country IN ('AT', 'FR')" in build_points.landmarks_sql('2026-11-18.0', ('AT', 'FR'))


def test_without_duckdb_the_script_says_how_to_get_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, 'duckdb', None)  # an import of it now fails
    with pytest.raises(SystemExit, match='needs DuckDB'):
        build_points.main(
            [
                '--release',
                '2026-11-18.0',
                '--out',
                str(tmp_path / 'o'),
                '--licence-dir',
                str(_licences(tmp_path)),
            ]
        )
    assert not (tmp_path / 'o').exists()


def test_a_missing_licence_text_stops_the_build_before_any_query(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match='lacks'):
        build_points.main(
            [
                '--release',
                '2026-11-18.0',
                '--out',
                str(tmp_path / 'o'),
                '--licence-dir',
                str(tmp_path),
            ]
        )


def test_the_notice_carries_the_three_texts(tmp_path: Path) -> None:
    text = build_points.notice_text(_licences(tmp_path))
    assert all(f'text of {name}' in text for name in build_points.LICENCE_FILES)
