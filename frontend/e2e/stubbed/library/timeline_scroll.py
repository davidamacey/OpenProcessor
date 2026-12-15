"""Scroll a timeline grid to its end the way a person does: a screen at a time, never a fixed wait."""

from __future__ import annotations

from typing import Any


def scroll_through(page: Any, grid: Any) -> int:
    """Scrolls the grid to the bottom a screen at a time, returning the most tiles the page held
    at once. Waits for the scroller to settle at each step, never for a fixed time."""
    most = 0
    while True:
        done = page.evaluate(
            """el => {
              const before = el.scrollTop;
              el.scrollTop = before + el.clientHeight * 0.8;
              return el.scrollTop === before || el.scrollTop + el.clientHeight >= el.scrollHeight - 2;
            }""",
            grid.element_handle(),
        )
        page.wait_for_function(
            'el => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))',
            arg=grid.element_handle(),
        )
        most = max(most, page.get_by_test_id('photo-tile').count())
        if done:
            return most
