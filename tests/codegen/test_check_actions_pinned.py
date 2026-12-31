"""check_actions_pinned.py: a workflow may only use an action at a commit, never at a tag or branch."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import check_actions_pinned as guard
import pytest


if TYPE_CHECKING:
    from conftest import ScratchRepo

SHA = '3d3c42e5aac5ba805825da76410c181273ba90b1'


@pytest.mark.parametrize(
    ('uses', 'passes'),
    [
        (f'actions/checkout@{SHA} # v7.0.1', True),
        (f'gradle/actions/setup-gradle@{SHA} # v5', True),
        ('./.github/actions/setup', True),
        (f'docker://alpine@sha256:{"a" * 64}', True),
        ('actions/checkout@v7', False),
        ('actions/checkout@main', False),
        (f'actions/checkout@{SHA[:7]} # v7.0.1', False),
        (f'actions/checkout@{SHA}', False),
        ('docker://alpine:3', False),
    ],
)
def test_only_a_commit_with_its_version_passes(
    scratch_repo: ScratchRepo, uses: str, passes: bool
) -> None:
    scratch_repo.write(
        '.github/workflows/ci.yml', f'jobs:\n  a:\n    steps:\n      - uses: {uses}\n'
    )
    assert guard.main(['--root', str(scratch_repo.root)]) == (0 if passes else 1)


def test_the_workflows_of_this_repository_are_read_and_pinned() -> None:
    root = Path(__file__).resolve().parents[2]
    assert len(guard.workflow_files(root)) >= 9
    assert guard.main(['--root', str(root)]) == 0
