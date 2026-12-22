"""The guard against the removed model server's name: a hit outside the allow list fails."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_backend_names as guard
import pytest


if TYPE_CHECKING:
    from pathlib import Path

    from conftest import ScratchRepo


ALLOWLIST = 'scripts/codegen/backend_names_allowlist.txt'


def _allow(repo: ScratchRepo, *entries: tuple[str, str, str]) -> Path:
    return repo.write(ALLOWLIST, ''.join(f'{g}\t{r}\t{why}\n' for g, r, why in entries))


def _problems(repo: ScratchRepo) -> list[str]:
    return guard.check(repo.root, repo.root / ALLOWLIST)


def test_one_hit_fails_and_is_named(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/a.py', 'x = 1\ntriton_url = 2\n')
    _allow(scratch_repo)
    assert _problems(scratch_repo) == ['src/a.py:2: triton_url = 2']


def test_any_case_of_the_name_is_a_hit(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/a.py', '# TRITON\nclass TritonThing: ...\n')
    _allow(scratch_repo)
    assert len(_problems(scratch_repo)) == 2


def test_a_file_name_is_a_hit(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('tests/test_triton_x.py', 'x = 1\n')
    _allow(scratch_repo)
    assert _problems(scratch_repo) == ['tests/test_triton_x.py: the file name']


def test_an_allow_listed_client_import_passes(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/a.py', 'from tritonclient.utils import np_to_triton_dtype\n')
    _allow(scratch_repo, ('*', r'\btritonclient\b|\bnp_to_triton_dtype\b', 'the client package'))
    assert _problems(scratch_repo) == []


def test_an_allowed_spelling_does_not_cover_the_rest_of_its_line(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/a.py', 'import tritonclient  # talks to Triton\n')
    _allow(scratch_repo, ('*', r'\btritonclient\b', 'the client package'))
    assert _problems(scratch_repo) == ['src/a.py:1: import tritonclient  # talks to Triton']


def test_a_whole_path_entry_covers_its_lines_and_its_name_only(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('docs/design/triton_plan.md', 'Triton\n')
    scratch_repo.write('docs/other.md', 'Triton\n')
    _allow(scratch_repo, ('docs/design/*', '-', 'dated plans'))
    assert _problems(scratch_repo) == ['docs/other.md:1: Triton']


def test_only_released_changelog_sections_are_history(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'CHANGELOG.md',
        '# Changelog\n\n## [Unreleased]\n\nTriton a\n\n## [0.8.0] - 2026-01-02\n\nTriton b\n\n'
        '## [0.7.0] - 2026-01-01\n\nTriton c\n',
    )
    _allow(scratch_repo, ('CHANGELOG.md', '@released-before-0.8.0', 'history'))
    assert _problems(scratch_repo) == ['CHANGELOG.md:5: Triton a', 'CHANGELOG.md:9: Triton b']


def test_the_release_texts_of_0_8_0_may_name_it_and_nothing_newer(
    scratch_repo: ScratchRepo,
) -> None:
    """The tree's own entries: the 0.8.0 changelog section and its two release documents, not what follows."""
    release = [
        entry
        for entry in guard.load_allowlist(guard.ALLOWLIST_PATH)
        if entry.glob.startswith(('CHANGELOG.md', 'docs/releases/'))
        and not entry.reason.startswith('pending:')
    ]
    _allow(scratch_repo, *((entry.glob, entry.rule, entry.reason) for entry in release))
    scratch_repo.write(
        'CHANGELOG.md',
        '## [Unreleased]\n\nTriton a\n\n## [0.8.0] - 2026-01-02\n\nTriton b\n',
    )
    for name in (
        'v0.1.0.md',
        'v0.8.0.md',
        'upgrade_0.7.0_to_0.8.0.md',
        'v0.9.0.md',
        'RELEASE_CHECKLIST.md',
    ):
        scratch_repo.write(f'docs/releases/{name}', 'Triton\n')
    assert _problems(scratch_repo) == [
        'CHANGELOG.md:3: Triton a',
        'docs/releases/RELEASE_CHECKLIST.md:1: Triton',
        'docs/releases/v0.9.0.md:1: Triton',
    ]


def test_an_entry_that_covers_nothing_is_reported(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/a.py', 'x = 1\n')
    _allow(scratch_repo, ('src/a.py', '-', 'pending: T1'))
    (problem,) = _problems(scratch_repo)
    assert 'covers nothing' in problem


@pytest.mark.parametrize('line', ['src/a.py\t-\n', 'src/a.py\t-\t \n', 'src/a.py -  why\n'])
def test_an_entry_without_three_parts_is_refused(scratch_repo: ScratchRepo, line: str) -> None:
    scratch_repo.write(ALLOWLIST, line)
    with pytest.raises(ValueError, match='want'):
        _problems(scratch_repo)


def test_the_tree_holds_the_name_only_where_the_allow_list_says() -> None:
    assert guard.check(guard.REPO_ROOT, guard.ALLOWLIST_PATH) == []
