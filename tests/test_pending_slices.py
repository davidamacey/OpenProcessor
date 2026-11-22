"""The pending list of chapter 2's slices: every line names a test that exists and a slice that owns it."""

from __future__ import annotations

import ast
from pathlib import Path

import pending_rust
import pytest


ROOT = Path(__file__).resolve().parents[1]
LIST = Path(__file__).with_name('pending_slices.txt')
# the lanes of chapter 2 that own a pending id (INTERFACE section 10.3); S1a-ii is the first to go
SLICES = {
    'S1a-ii', 'S2a-i', 'S2a-ii', 'S2b', 'S3', 'S4a', 'S4b', 'S5', 'S6a', 'S6c', 'S7a', 'S7b-i',
    'S7b-ii', 'S8a-i', 'S8a-ii', 'S8a-iii', 'S8b', 'S8d', 'LH',
}  # fmt: skip


def _pending() -> dict[str, str]:
    return pending_rust.read_pending(LIST)


def _function_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def test_the_list_parses_and_is_not_empty() -> None:
    assert _pending()  # a malformed or duplicate line raises


@pytest.mark.parametrize('node_id', sorted(_pending()))
def test_each_listed_id_names_a_test_function_that_exists(node_id: str) -> None:
    path, _, rest = node_id.partition('::')
    assert (ROOT / path).is_file(), f'{path} does not exist'
    function = rest.rpartition('::')[2].partition('[')[0]
    assert function in _function_names(ROOT / path), f'{path} has no {function}'


def test_every_slice_is_a_lane_of_the_chapter() -> None:
    assert set(_pending().values()) <= SLICES


def test_a_listed_test_that_passes_fails_the_run() -> None:
    """The marker is strict: an entry cannot outlive the slice that fixes it (pytest xfail, strict)."""

    class Item:
        nodeid = 'tests/live/test_live_train.py::test_fake_trainer_drives_the_run_to_finished'
        path = ROOT / 'tests/live/test_live_train.py'
        marks: list[pytest.MarkDecorator] = []

        def add_marker(self, marker: pytest.MarkDecorator) -> None:
            self.marks.append(marker)

    item = Item()
    # its own entry, so the test outlives the list (lane S9a deletes it when the chapter ends)
    marked = pending_rust.mark_pending([item], {Item.nodeid: 'S7b-i'})
    assert marked
    assert item.marks[0].kwargs['strict'] is True
    assert item.marks[0].kwargs['reason'] == 'pending S7b-i'
