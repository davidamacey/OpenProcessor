"""Waits on the stub's answers and the browser's paint pipeline."""

from __future__ import annotations

import contextlib
from typing import Any

from playwright.sync_api import Error as PlaywrightError


class _Handled:
    """Context manager whose `.value` is the matched *request*, resolved only
    once the stub has answered it."""

    def __init__(self, manager):
        self._manager = manager
        self._info = None

    def __enter__(self):
        self._info = self._manager.__enter__()
        return self

    def __exit__(self, *exc):
        return self._manager.__exit__(*exc)

    @property
    def value(self):
        return self._info.value.request


def expect_handled(page, predicate, timeout=None):
    """Wait for the stub to have answered a matching request, not just for the
    browser to send it: the handlers record bodies, and on a slow runner the
    recording can trail the send."""
    return _Handled(page.expect_response(lambda resp: predicate(resp.request), timeout=timeout))


def wait_for_write(page, writes, matches, timeout=None):
    """Wait until the newest entry of a stub's write log satisfies `matches`, and return it.

    A screen shows its result (a ticked box, a heading, a toast) before the request that carries
    it has reached the stub, so `writes[-1]` read right after an action can still be the write
    before. The wait pumps Playwright's event loop (`wait_for_timeout`), which is what lets the
    route handlers that fill the log run; Python Playwright has no `expect.poll`. A write that
    never arrives fails with every write seen, so the failure names what the app sent instead."""
    from harness.constants import ACTION_TIMEOUT_MS

    def newest_matches() -> bool:
        # The write before may lack the keys the check reads: that is "not yet", not an error.
        try:
            return bool(writes) and bool(matches(writes[-1]))
        except (LookupError, TypeError):
            return False

    waited = 0
    limit = timeout or ACTION_TIMEOUT_MS
    while True:
        if newest_matches():
            return writes[-1]
        if waited >= limit:
            raise AssertionError(
                f'no write matching the check arrived within {limit} ms; writes seen: {list(writes)!r}'
            )
        page.wait_for_timeout(50)
        waited += 50


def wait_for_url_state(page, has=(), lacks=(), timeout=None) -> None:
    """Wait until the URL (colons decoded: the app writes `%3A`, a test reads `:`) holds every
    part of `has` and none of `lacks`. The URL is written by an effect after the click, so a bare
    `assert ... in page.url` can read the old one."""
    from harness.constants import ACTION_TIMEOUT_MS

    def settled(url: str) -> bool:
        url = url.replace('%3A', ':')
        return all(p in url for p in has) and not any(p in url for p in lacks)

    page.wait_for_url(settled, timeout=timeout or ACTION_TIMEOUT_MS)


def press_until_visible(page, key, locator, timeout=None, per_try_ms=500) -> None:
    """Press `key` until `locator` is visible. For a key whose effect is idempotent and has no
    signal that its handler is registered: a screen registers its keys in an effect a tick after
    it renders (and again when the project's keymap lands), so a press right after a switch can
    reach no handler and a bare press-then-wait then waits forever on a lost key."""
    from harness.constants import ACTION_TIMEOUT_MS

    waited = 0
    limit = timeout or ACTION_TIMEOUT_MS
    while True:
        page.keyboard.press(key)
        try:
            locator.wait_for(state='visible', timeout=per_try_ms)
            return
        except PlaywrightError:
            waited += per_try_ms
            if waited >= limit:
                raise AssertionError(
                    f'{key!r} did not make {locator} visible within {limit} ms'
                ) from None


def scroll_to_end(page: Any, foot_testid: str, max_steps: int = 80) -> None:
    """Scrolls the foot of a list into view until it is gone: a list reads its next page by
    itself as the foot nears the screen, and the foot leaves with the last page. Each step waits
    on the paint pipeline, not on a clock; a list that never ends fails after `max_steps`."""
    foot = page.get_by_test_id(foot_testid)
    for _ in range(max_steps):
        if foot.count() == 0:
            return
        # The foot may leave the page between the count and the scroll.
        with contextlib.suppress(PlaywrightError):
            foot.first.scroll_into_view_if_needed(timeout=2_000)
        wait_for_paint(page)
    raise AssertionError(f'{foot_testid} is still on the page after {max_steps} scrolls')


def reach_end(page: Any, feed: Any, total: int, max_steps: int = 80) -> None:
    """Scrolls a virtual list's own scroller to its end until its last item is item `total`: the
    list draws only the rows near the screen, so its length is its feed's last `aria-posinset`,
    and each step lets the next page it asks for by scrolling arrive. Each step waits on the paint
    pipeline; a list that never reaches `total` fails after `max_steps`."""
    last = feed.get_by_role('article').last
    for _ in range(max_steps):
        feed.evaluate(
            """el => {
              for (let n = el.parentElement; n; n = n.parentElement) {
                const y = getComputedStyle(n).overflowY;
                if (y === 'auto' || y === 'scroll') { n.scrollTop = n.scrollHeight; return; }
              }
            }"""
        )
        wait_for_paint(page)
        if last.get_attribute('aria-posinset') == str(total):
            return
    raise AssertionError(f'the list did not reach item {total} after {max_steps} scrolls')


def settled_box(page, locator, frames=3):
    """The locator's bounding box once it has not moved for `frames` painted frames (a zoom or a
    pan animates); the paint pipeline is the clock, not a sleep."""
    last = None
    still = 0
    while still < frames:
        wait_for_paint(page)
        box = locator.bounding_box()
        still = still + 1 if box == last else 0
        last = box
    return last


def wait_for_paint(page: Any) -> None:
    """Wait for two real animation frames instead of an arbitrary sleep.

    A handful of interactions (mid-drag Escape, rapid Escape presses) have
    no app-exposed DOM/network signal to wait on — the assertion that
    follows is about the ABSENCE of a console error, not a state change a
    selector can observe. Sleeping a fixed duration there is exactly the
    flake-under-load pattern this whole rewrite removes: this instead
    waits on the browser's own paint pipeline (two rAF callbacks
    guarantees at least one full frame was rendered), which naturally
    slows down under host contention the same way real waiting would,
    without picking an arbitrary millisecond budget.
    """
    page.evaluate(
        '() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))'
    )


def click_the_map_cell(page: Any, canvas: str) -> None:
    """Click the cell at the centre of a map once the map shows it under the pointer.

    A map hit-tests a click against what it has drawn so far, so a click made before the cell is drawn
    lands on nothing (a loaded host drew it late: three stubbed tests clicked too early). The map says the
    cell is under the pointer by turning the cursor into a pointer; the pointer is moved a pixel each
    frame until it does.
    """
    box = page.locator(canvas).bounding_box()
    assert box is not None
    x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    for attempt in range(600):
        page.mouse.move(x + attempt % 2, y)
        wait_for_paint(page)
        if page.locator(canvas).evaluate('el => el.style.cursor') == 'pointer':
            break
    else:
        raise AssertionError('the map never put the cell under the pointer')
    page.mouse.click(x, y)
