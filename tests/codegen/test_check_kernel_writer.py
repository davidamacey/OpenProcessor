"""check_kernel_writer.py: one kernel writer per wave, on temporary git repositories (plan 11 section 2.1)."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import check_kernel_writer as guard
import pytest


if TYPE_CHECKING:
    from pathlib import Path


def git(root: Path, *args: str) -> None:
    subprocess.run(
        [
            'git',
            '-c',
            'user.name=t',
            '-c',
            'user.email=t@example.com',
            '-c',
            'commit.gpgsign=false',
            *args,
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )


def commit(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    git(root, 'add', rel)
    git(root, 'commit', '-q', '-m', f'change {rel}')


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, 'init', '-q', '-b', 'int')
    commit(tmp_path, 'engine/kernels/manifest.toml', 'v1\n')
    commit(tmp_path, 'engine/crates/op_media/src/lib.rs', 'v1\n')
    return tmp_path


def lane(root: Path, name: str, rel: str) -> str:
    git(root, 'checkout', '-q', '-b', f'lane/{name}', 'int')
    commit(root, rel, f'{name}\n')
    git(root, 'checkout', '-q', 'int')
    return f'lane/{name}'


def run(root: Path, branch: str, kernel_lane: str | None) -> int:
    args = ['--repo-root', str(root), '--lane', branch, '--integration', 'int']
    if kernel_lane:
        args += ['--kernel-lane', kernel_lane]
    return guard.main(args)


@pytest.mark.parametrize(
    'path',
    [
        'engine/kernels/op-nn-kernels/src/conv.rs',
        'engine/kernels/manifests/conv.manifest',
        'engine/crates/gpu_kernels_ptx_sm80/src/lib.rs',
        'engine/crates/frame_engine_cubins/src/lib.rs',
        'engine/crates/frame_engine/kernels/resize.cu',
        'engine/crates/gpu_nn/src/kernels/embedded.rs',
    ],
)
def test_the_kernel_lane_may_change_every_kernel_path(repo: Path, path: str) -> None:
    assert run(repo, lane(repo, 'kern', path), 'kern') == 0


@pytest.mark.parametrize(
    'path',
    [
        'engine/crates/op_media/src/lib.rs',
        'engine/crates/gpu_nn/src/lib.rs',
        'src/main.py',
        'engine/kernels-notes.md',
    ],
)
def test_a_lane_that_changes_no_kernel_path_always_passes(repo: Path, path: str) -> None:
    assert run(repo, lane(repo, 'other', path), None) == 0
    assert run(repo, 'lane/other', 'kern') == 0


def test_another_lane_changing_kernels_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    branch = lane(repo, 'other', 'engine/kernels/op-nn-kernels/src/conv.rs')
    assert run(repo, branch, 'kern') == 1
    err = capsys.readouterr().err
    assert "'kern'" in err
    assert 'ask the kernel lane' in err


def test_a_wave_without_a_kernel_lane_refuses_any_kernel_change(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(repo, lane(repo, 'other', 'engine/kernels/manifest.toml'), None) == 1
    assert 'no kernel lane is named' in capsys.readouterr().err


def test_kernels_moved_on_the_integration_branch_since_the_fork_fail_the_kernel_lane_too(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    branch = lane(repo, 'kern', 'engine/kernels/manifests/conv.manifest')
    commit(repo, 'engine/crates/gpu_kernels_ptx_sm80/src/lib.rs', 'newer\n')
    assert run(repo, branch, 'kern') == 1
    err = capsys.readouterr().err
    assert 'rebase' in err
    assert 'rebuild the kernels' in err
    assert 'ask the kernel lane' not in err


def test_a_lane_without_kernel_changes_passes_even_when_the_integration_branch_moved_kernels(
    repo: Path,
) -> None:
    branch = lane(repo, 'other', 'engine/crates/op_media/src/lib.rs')
    commit(repo, 'engine/kernels/manifest.toml', 'v2\n')
    assert run(repo, branch, None) == 0


def test_the_lane_name_matches_with_or_without_the_prefix(repo: Path) -> None:
    branch = lane(repo, 'kern', 'engine/kernels/manifest.toml')
    assert run(repo, branch, 'lane/kern') == 0


def test_the_kernel_lane_may_come_from_the_environment(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch = lane(repo, 'kern', 'engine/kernels/manifest.toml')
    monkeypatch.setenv('OP_KERNEL_LANE', 'kern')
    assert guard.main(['--repo-root', str(repo), '--lane', branch, '--integration', 'int']) == 0


def test_an_unknown_branch_is_an_error_not_a_pass(repo: Path) -> None:
    assert run(repo, 'lane/missing', 'kern') == 2
