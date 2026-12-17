"""The live harness's wipe empties the state folder but the install's maintenance folder.

A wipe that took the maintenance folder left every process of the stack reading a broken mount: the API
refused every request with 503 ``maintenance_unreadable`` and all 40 tests of the live tier failed at
setup (release round RR4, 17 Dec 2026).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from scripts.curation.seed_live_harness import KEPT_STATE, empty_folder


if TYPE_CHECKING:
    from pathlib import Path


def test_the_wipe_keeps_the_maintenance_folder_and_its_file(tmp_path: Path) -> None:
    state = tmp_path / 'state'
    (state / 'maintenance').mkdir(parents=True)
    (state / 'maintenance' / 'state.json').write_text('{}')
    (state / 'projects' / 'default').mkdir(parents=True)
    (state / 'stale.json').write_text('{}')

    empty_folder(state, keep=KEPT_STATE)

    assert sorted(p.name for p in state.iterdir()) == ['maintenance']
    assert (state / 'maintenance' / 'state.json').read_text() == '{}'


def test_a_folder_without_kept_names_is_emptied_whole(tmp_path: Path) -> None:
    projects = tmp_path / 'projects'
    (projects / 'a' / 'b').mkdir(parents=True)
    (projects / 'c.json').write_text('{}')

    empty_folder(projects)

    assert projects.is_dir()
    assert list(projects.iterdir()) == []
