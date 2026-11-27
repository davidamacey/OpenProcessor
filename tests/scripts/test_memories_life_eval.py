"""The chapter 8 memories evaluation kit (lane EK8): registered bars, the plan, the rows."""

from __future__ import annotations

import json

import pytest

from scripts.bench import library_eval_memories_life as life


def test_every_row_has_its_bars_registered_and_printed(capsys: pytest.CaptureFixture[str]) -> None:
    assert set(life.ROW_BARS) == set(life.ROWS)
    assert all(bars for bars in life.ROW_BARS.values())
    assert life.main(['--bars']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert set(printed['bars']) == set(life.ROWS)
    assert printed['traditions_expected'] == 4


def test_help_lists_every_row(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        life.main(['--help'])
    out = capsys.readouterr().out
    assert all(row in out for row in life.ROWS)
