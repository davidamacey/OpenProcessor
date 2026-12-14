"""Every operation of every contract file has cases, and a read-only run leaves out the post-only families.

Neither needs a stack; the runs against two stacks are ``test_stacks.py`` (marker ``differential``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .test_stacks import families_in_scope, run_cli


if TYPE_CHECKING:
    from pathlib import Path


def test_every_operation_has_cases(tmp_path: Path) -> None:
    done = run_cli('--dry-run', '--out', str(tmp_path / 'dry.jsonl'))
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_read_only_run_leaves_out_the_family_that_only_has_posts() -> None:
    assert 'core_inference' in families_in_scope(None)
    assert 'core_inference' in families_in_scope('post')
    read_only = families_in_scope('get,head,options')
    assert 'core_inference' not in read_only
    assert 'core_health' in read_only
