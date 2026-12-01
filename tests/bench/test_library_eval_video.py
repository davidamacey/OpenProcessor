"""library_eval_video: every scoring function of the video gate rows, on small fixtures with a known answer."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from scripts.bench import library_eval_video as ev


if TYPE_CHECKING:
    import pytest


def _bars() -> list[ev.Threshold]:
    return [v for v in vars(ev).values() if isinstance(v, ev.Threshold)]


# --- step 1: the pre-registered bars ---------------------------------------------------------------


def test_every_bar_names_its_source_line_in_the_chapter() -> None:
    bars = _bars()
    assert len(bars) >= 30
    for bar in bars:
        assert bar.source.startswith('chapters/14_video.md section 5'), bar.name
    assert len({b.name for b in bars}) == len(bars)


def test_the_registry_lists_every_bar_once() -> None:
    assert sorted(b.name for b in ev.BARS) == sorted(b.name for b in _bars())


def test_bars_are_printed_before_anything_is_scored(capsys: pytest.CaptureFixture[str]) -> None:
    assert ev.main(['--bars']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert len(printed) == len(ev.BARS)
    assert {'name', 'op', 'bar', 'source', 'min_n'} <= set(printed[0])


def test_moment_recall_bar_needs_the_sixty_queries_of_the_chapter() -> None:
    assert ev.MOMENT_RECALL_RATIO.min_n == 60
    assert ev.HIGHLIGHT_GOOD.min_n == 40
