"""``ScratchFolder``: the folder one job owns under the scratch root, removed when the job ends."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.clients.storage.scratch import ScratchFolder, ScratchSpaceError, require_free_space


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / 'scratch'
    root.mkdir()
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(root))
    return root


def test_the_folder_is_made_under_jobs_and_named_by_the_job(scratch: Path) -> None:
    folder = ScratchFolder('job-1')

    assert folder.path == scratch / 'jobs' / 'job-1'
    assert folder.path.is_dir()


def test_a_folder_a_killed_run_left_is_cleared(scratch: Path) -> None:
    stale = scratch / 'jobs' / 'job-1' / 'images' / 'train'
    stale.mkdir(parents=True)
    (stale / 'left-over.jpg').write_bytes(b'old')

    folder = ScratchFolder('job-1')

    assert list(folder.path.iterdir()) == []


def test_remove_deletes_the_folder_and_a_second_remove_is_quiet(scratch: Path) -> None:
    folder = ScratchFolder('job-1')
    (folder.path / 'a.txt').write_text('x')

    folder.remove()
    folder.remove()

    assert not folder.path.exists()
    assert (scratch / 'jobs').is_dir()


def test_the_with_block_removes_the_folder_on_success_and_on_failure(scratch: Path) -> None:
    with ScratchFolder('ok') as folder:
        (folder.path / 'a.txt').write_text('x')
    assert not (scratch / 'jobs' / 'ok').exists()

    def fail_inside() -> None:
        with ScratchFolder('bad') as folder:
            (folder.path / 'a.txt').write_text('x')
            raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom'):
        fail_inside()
    assert not (scratch / 'jobs' / 'bad').exists()


@pytest.mark.parametrize('job_id', ['', '.', '..', 'a/b', '../escape', 'a\\b'])
def test_a_job_id_that_is_not_one_plain_name_is_refused(scratch: Path, job_id: str) -> None:
    with pytest.raises(ValueError, match='job id'):
        ScratchFolder(job_id)
    assert list(scratch.iterdir()) == []


def test_remove_refuses_a_path_outside_the_scratch_root(
    scratch: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = ScratchFolder('job-1')
    outside = tmp_path / 'elsewhere'
    outside.mkdir()
    (outside / 'keep.txt').write_text('keep')
    # The scratch root moves away from under the folder: what it names is no longer inside it.
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(outside))

    with pytest.raises(ValueError, match='not inside the scratch root'):
        folder.remove()

    assert (outside / 'keep.txt').read_text() == 'keep'
    assert folder.path.is_dir()


def test_free_space_is_judged_with_the_margin(scratch: Path) -> None:
    import shutil

    free = shutil.disk_usage(scratch).free
    require_free_space(scratch, 1)
    with pytest.raises(ScratchSpaceError, match='not enough free space'):
        require_free_space(scratch, free)  # fits by itself, not with the 10% margin
    require_free_space(scratch, int(free * 0.9) - 1_000_000)
