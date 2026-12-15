"""``tests/_scan.scanned`` refuses an empty scan, so a repo-tree guard cannot pass on zero files."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _scan import REPO_ROOT, EmptyScanError, parsed, scanned, sources, spelling, text


def test_a_scan_that_matches_nothing_raises(tmp_path: Path) -> None:
    (tmp_path / 'a.txt').write_text('x')
    with pytest.raises(EmptyScanError, match=r'\*\*/\*\.py matched no file'):
        scanned(tmp_path, '**/*.py')


def test_a_scan_returns_the_matching_files_sorted_and_skips_folders(tmp_path: Path) -> None:
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'b.py').write_text('x')
    (tmp_path / 'a.py').write_text('x')
    (tmp_path / 'dir.py').mkdir()
    assert scanned(tmp_path, '**/*.py') == [tmp_path / 'a.py', tmp_path / 'sub' / 'b.py']


def test_the_cached_list_equals_a_fresh_walk_and_a_new_file_needs_a_cache_clear(
    tmp_path: Path,
) -> None:
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'b.py').write_text('x')
    (tmp_path / 'a.py').write_text('x')
    (tmp_path / 'c.txt').write_text('x')
    sources.cache_clear()
    first = sources(tmp_path)
    assert list(first) == sorted(tmp_path.rglob('*.py'))
    assert sources(tmp_path) is first
    (tmp_path / 'late.py').write_text('x')
    assert sources(tmp_path) == first
    sources.cache_clear()
    assert list(sources(tmp_path)) == sorted(tmp_path.rglob('*.py'))


def test_a_top_given_as_a_string_is_relative_to_the_repo_root_and_the_suffix_is_the_pattern() -> (
    None
):
    assert Path(__file__) in sources('tests')
    assert all(p.suffix == '.sh' for p in sources('scripts/lib', pattern='*.sh'))


def test_the_real_src_walk_equals_a_fresh_rglob() -> None:
    assert list(sources('src', 'scripts')) == sorted(
        [*(REPO_ROOT / 'src').rglob('*.py'), *(REPO_ROOT / 'scripts').rglob('*.py')]
    )


def test_an_empty_match_still_raises_through_sources(tmp_path: Path) -> None:
    (tmp_path / 'a.txt').write_text('x')
    with pytest.raises(EmptyScanError, match='matched no file'):
        sources(tmp_path)


def test_parsed_returns_the_same_tree_twice_and_text_is_read_once(tmp_path: Path) -> None:
    path = tmp_path / 'm.py'
    path.write_text('x = 1\n')
    parsed.cache_clear()
    text.cache_clear()
    assert parsed(path) is parsed(path)
    path.write_text('x = 2\n')
    assert text(path) == 'x = 1\n'
    assert ast.unparse(parsed(path)) == 'x = 1'


def test_spelling_yields_only_the_files_that_contain_the_needle(tmp_path: Path) -> None:
    (tmp_path / 'has.py').write_text('call(needle_name)')
    (tmp_path / 'not.py').write_text('call(other)')
    sources.cache_clear()
    text.cache_clear()
    assert spelling('needle_name', tmp_path) == (tmp_path / 'has.py',)
    assert spelling('absent_everywhere', tmp_path) == ()
