"""FE-6 (issue #513): the timeline pager does not hold on to what it has scrolled past. A long
timeline is scrolled to its end twice; the JavaScript heap, read after a forced collection through
Chrome's DevTools protocol, grows by no more than the bar on the second pass. A pager that keeps
every page it read (or every tile it drew) grows again on each pass; one that lets go stays flat.

Measurement: `HeapProfiler.collectGarbage`, then `Performance.getMetrics` `JSHeapUsedSize`
(https://playwright.dev/python/docs/api/class-cdpsession and
https://chromedevtools.github.io/devtools-protocol/tot/Performance/#method-getMetrics)."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from stub_data import LIBRARY_URL, serve_library
from timeline_scroll import scroll_through


VIEWPORT = {'width': 1440, 'height': 900}
TOTAL = 3_000
MONTHS = 30
# What the second pass may add to the collected heap. A leak of the 100 photos a month the stub
# serves would add far more than this per pass; the bar leaves room for caches that fill once.
SECOND_PASS_BAR_BYTES = 8 * 1024 * 1024


def _collected_heap_bytes(cdp) -> int:
    cdp.send('HeapProfiler.collectGarbage')
    metrics = cdp.send('Performance.getMetrics')['metrics']
    return int(next(m['value'] for m in metrics if m['name'] == 'JSHeapUsedSize'))


def test_a_second_scroll_through_a_long_timeline_does_not_grow_the_heap(stub, page, app_url):
    lib = serve_library(stub, total=TOTAL, n_months=MONTHS)
    page.set_viewport_size(VIEWPORT)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    grid = page.get_by_test_id('timeline-grid')
    cdp = page.context.new_cdp_session(page)
    cdp.send('Performance.enable')

    scroll_through(page, grid)
    page.wait_for_load_state('networkidle')
    assert {q['bucket'][0] for q in lib.photo_requests} == {m.key for m in lib.months}
    after_first = _collected_heap_bytes(cdp)

    page.evaluate('el => { el.scrollTop = 0; }', grid.element_handle())
    scroll_through(page, grid)
    page.wait_for_load_state('networkidle')
    after_second = _collected_heap_bytes(cdp)

    grew = after_second - after_first
    assert grew <= SECOND_PASS_BAR_BYTES, (
        f'the heap grew {grew / 1048576:.1f} MiB on the second pass '
        f'({after_first / 1048576:.1f} -> {after_second / 1048576:.1f} MiB); bar '
        f'{SECOND_PASS_BAR_BYTES / 1048576:.0f} MiB'
    )
