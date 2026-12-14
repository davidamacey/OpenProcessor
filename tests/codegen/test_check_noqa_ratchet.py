"""check_noqa_ratchet.py: a new suppression comment of any kind, in Python or in the frontend, fails the ratchet."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_noqa_ratchet as guard
import pytest


if TYPE_CHECKING:
    from pathlib import Path

    from conftest import ScratchRepo


# Built from parts: the ratchet counts these markers in every tracked file, this one included.
NOQA = '# no' + 'qa: F401 side-effect import'
TYPE_IGNORE = '#' + ' type: ignore[no-any-return]'


def _empty_baselines(tmp_path: Path) -> Path:
    folder = tmp_path / 'baselines'
    folder.mkdir()
    for marker in guard.MARKERS:
        (folder / marker.baseline).write_text('', encoding='utf-8')
    return folder


def _run(scratch_repo: ScratchRepo, folder: Path, *extra: str) -> int:
    return guard.main(['--root', str(scratch_repo.root), '--baselines', str(folder), *extra])


@pytest.mark.parametrize(
    ('rel', 'line', 'name'),
    [
        ('a.py', f'x = 1  {NOQA}\n', 'noqa'),
        ('b.py', f'x: int = f()  {TYPE_IGNORE}\n', 'type-ignore'),
        ('frontend/src/lib/c.ts', '// eslint-disable-next-line no-console -- why\n', 'frontend'),
        (
            'frontend/src/lib/d.svelte',
            '<!-- svelte-ignore a11y_no_static_element_interactions -->\n',
            'frontend',
        ),
        ('frontend/src/lib/e.ts', '// @ts-expect-error the type is wrong upstream\n', 'frontend'),
    ],
)
def test_a_new_suppression_is_a_new_violation(
    scratch_repo: ScratchRepo,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    rel: str,
    line: str,
    name: str,
) -> None:
    scratch_repo.write(rel, line)
    assert _run(scratch_repo, _empty_baselines(tmp_path)) == 1
    assert f'{name}: {rel}' in capsys.readouterr().err


def test_a_file_without_a_suppression_passes(scratch_repo: ScratchRepo, tmp_path: Path) -> None:
    scratch_repo.write('a.py', 'x = 1\n')
    scratch_repo.write('frontend/src/lib/c.ts', 'export const y = 1;\n')
    assert _run(scratch_repo, _empty_baselines(tmp_path)) == 0


def test_a_baselined_suppression_passes_and_a_second_one_fails(
    scratch_repo: ScratchRepo, tmp_path: Path
) -> None:
    folder = _empty_baselines(tmp_path)
    (folder / 'type_ignore.txt').write_text('b.py\t1\twhy it stays\n', encoding='utf-8')
    scratch_repo.write('b.py', f'x = f()  {TYPE_IGNORE}\n')
    assert _run(scratch_repo, folder) == 0
    scratch_repo.write('b.py', f'x = f()  {TYPE_IGNORE}\ny = g()  {TYPE_IGNORE}\n')
    assert _run(scratch_repo, folder) == 1


def test_a_fixed_suppression_leaves_a_stale_baseline_line(
    scratch_repo: ScratchRepo, tmp_path: Path
) -> None:
    folder = _empty_baselines(tmp_path)
    (folder / 'noqa.txt').write_text('a.py\t1\twhy it stays\n', encoding='utf-8')
    scratch_repo.write('a.py', 'x = 1\n')
    assert _run(scratch_repo, folder) == 1
    assert _run(scratch_repo, folder, '--tighten') == 0
    assert (folder / 'noqa.txt').read_text(encoding='utf-8') == ''
