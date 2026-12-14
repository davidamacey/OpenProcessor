"""check_unreferenced_files.py: a tracked resource nothing reaches is rejected unless allow-listed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_unreferenced_files as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


def run(repo: ScratchRepo, allowlist: Path) -> int:
    return guard.main(['--root', str(repo.root), '--allowlist', str(allowlist)])


def test_a_script_nothing_names_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('scripts/orphan.sh', 'echo hi\n')
    scratch_repo.write('Makefile', 'all:\n\techo done\n')
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_script_a_makefile_target_calls_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('scripts/tool.sh', 'echo hi\n')
    scratch_repo.write('Makefile', 'all:\n\tscripts/tool.sh\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_python_module_is_reached_by_an_import(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('scripts/helper.py', 'X = 1\n')
    scratch_repo.write('src/app.py', 'from scripts import helper\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_script_only_a_dead_doc_names_is_dead_too(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('scripts/tool.sh', 'echo hi\n')
    scratch_repo.write('docs/orphan.md', 'Run scripts/tool.sh by hand.\n')
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_doc_a_readme_links_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('docs/guide.md', '# Guide\n')
    scratch_repo.write('README.md', 'See [guide](docs/guide.md).\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_name_only_in_a_changelog_is_not_a_reference(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('scripts/old.sh', 'echo hi\n')
    scratch_repo.write('CHANGELOG.md', 'Removed nothing about old.sh yet.\n')
    assert run(scratch_repo, baseline_file('')) == 1


@pytest.mark.parametrize(
    'path', ['docs/benchmarks/run1/result.json', 'scripts/research/exp/run.py']
)
def test_research_and_benchmark_material_is_never_a_candidate(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], path: str
) -> None:
    scratch_repo.write(path, 'x\n')
    assert run(scratch_repo, baseline_file('')) == 0


def test_an_allow_listed_file_passes_and_a_stale_entry_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('deploy/chart/templates/api.yaml', 'a: 1\n')
    assert run(scratch_repo, baseline_file('deploy/chart/*\thelm reads the layout\n')) == 0
    assert run(scratch_repo, baseline_file('deploy/gone/*\thelm reads the layout\n')) == 1
    scratch_repo.write('Makefile', 'x:\n\tapi.yaml\n')
    assert run(scratch_repo, baseline_file('deploy/chart/*\thelm reads the layout\n')) == 1


def test_an_allow_list_line_without_a_reason_is_refused(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('deploy/a.yaml', 'a: 1\n')
    assert run(scratch_repo, baseline_file('deploy/a.yaml\t\n')) == 1


def test_the_allow_list_does_not_count_as_a_reference_to_what_it_excuses(
    scratch_repo: ScratchRepo, tmp_path: Path
) -> None:
    scratch_repo.write('deploy/chart/api.yaml', 'a: 1\n')
    scratch_repo.write(
        'scripts/codegen/unreferenced_allowlist.txt', 'deploy/chart/api.yaml\thelm layout\n'
    )
    scratch_repo.write('Makefile', 'x:\n\tscripts/codegen/unreferenced_allowlist.txt\n')
    allowlist = tmp_path / 'allow.txt'
    allowlist.write_text('deploy/chart/api.yaml\thelm layout\n', encoding='utf-8')
    assert run(scratch_repo, allowlist) == 0
