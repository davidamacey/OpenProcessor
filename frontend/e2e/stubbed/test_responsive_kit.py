"""The shared kit and the shell at every screen size: phones (360, 430), tablets (768, 1024),
laptops (1440) and large screens (1920, 2560). Measured in a real browser; the browser is a touch
screen up to 1024 px, as the audit's is (`e2e/audit/collect_controls.py`).

  * Finger targets are 44 px on a phone or tablet (WCAG 2.5.5, Apple HIG; Material says 48 dp) and
    the compact 32/26 px of a pointer above that.
  * The top bar and the navigation drawer are usable: nothing sideways, the drawer fits.
  * The page body keeps a readable width on a large screen, and a dialog fits the screen and scrolls.
"""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_a11y_axe import serve_classes
from test_projects_crud import Projects, open_projects, row_action


TOUCH_MAX = 1024
FINGER_PX = 44
CLASSES = '/p/default/classes'
EVERY = [360, 430, 768, 1024, 1440, 1920, 2560]
TOUCH = [w for w in EVERY if w <= TOUCH_MAX]
PHONES = [360, 430]


def at(widths):
    return pytest.mark.parametrize('width', widths, indirect=True, ids=[f'{w}px' for w in widths])


@pytest.fixture
def width(request) -> int:
    return request.param


@pytest.fixture
def browser_context_args(browser_context_args, width):
    return {
        **browser_context_args,
        'viewport': {'width': width, 'height': 900},
        'has_touch': width <= TOUCH_MAX,
    }


def open_classes(stub, page, app_url) -> None:
    serve_classes(stub)
    page.goto(f'{app_url}{CLASSES}')
    expect(page.locator('main table, main [data-testid=class-name]').first).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    page.wait_for_load_state('networkidle')


KIT_SIZES_JS = """
() => [...document.querySelectorAll('main .btn, main .btn-sm, main .select, main .select-sm, main .input, main .input-sm')]
  .filter((el) => el.checkVisibility() && !el.closest('.sr-only'))
  .map((el) => ({ cls: el.className.toString().split(' ')[0], h: Math.min(el.getBoundingClientRect().height, el.getBoundingClientRect().width) }))
"""


@at(EVERY)
def test_kit_controls_are_finger_sized_both_ways_on_phones_and_tablets_only(
    stub, page, app_url, width
):
    open_classes(stub, page, app_url)
    sizes = page.evaluate(KIT_SIZES_JS)
    assert sizes, 'the page has kit controls to measure'
    shortest = min(s['h'] for s in sizes)
    if width <= TOUCH_MAX:
        assert shortest >= FINGER_PX, sizes
    else:
        assert shortest < FINGER_PX, f'a laptop keeps the compact controls: {sizes}'


@at(EVERY)
def test_the_top_bar_does_not_scroll_sideways_and_its_controls_fit(stub, page, app_url, width):
    open_classes(stub, page, app_url)
    box = page.evaluate(
        """() => {
          const bar = document.querySelector('header');
          const r = bar.getBoundingClientRect();
          const cut = [...bar.querySelectorAll('button, a[href]')]
            .filter((el) => el.checkVisibility())
            .map((el) => ({ n: (el.getAttribute('aria-label') || el.textContent).trim().slice(0, 24),
                            ...(({ left, right, height }) => ({ left, right, height }))(el.getBoundingClientRect()) }))
            .filter((c) => c.right > innerWidth + 0.5 || c.left < -0.5);
          return { sw: document.documentElement.scrollWidth, vw: innerWidth, cut, h: r.height };
        }"""
    )
    assert box['sw'] <= box['vw'], box
    assert box['cut'] == [], box


@at(TOUCH)
def test_top_bar_controls_are_finger_sized_on_phones_and_tablets(stub, page, app_url, width):
    open_classes(stub, page, app_url)
    small = page.evaluate(
        """(finger) => [...document.querySelectorAll('header button, header a[href]')]
          .filter((el) => el.checkVisibility())
          .map((el) => ({ n: (el.getAttribute('aria-label') || el.textContent).trim().slice(0, 24),
                          h: el.getBoundingClientRect().height, w: el.getBoundingClientRect().width }))
          .filter((c) => Math.min(c.h, c.w) < finger)""",
        FINGER_PX,
    )
    assert small == []


@at(PHONES)
def test_the_drawer_fits_a_phone_and_its_links_are_finger_sized(stub, page, app_url, width):
    open_classes(stub, page, app_url)
    page.get_by_test_id('nav-open').click()
    drawer = page.get_by_test_id('drawer-nav')
    expect(drawer).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    panel = page.evaluate(
        """() => {
          const links = [...document.querySelectorAll('[data-testid=drawer-nav] a')];
          const r = document.querySelector('[data-testid=drawer-nav]').closest('.relative').getBoundingClientRect();
          return { right: r.right, vw: innerWidth, bottom: r.bottom, vh: innerHeight,
                   short: links.filter((a) => a.getBoundingClientRect().height < 44).length,
                   links: links.length };
        }"""
    )
    assert panel['links'] > 0
    assert panel['right'] <= panel['vw'] and panel['bottom'] <= panel['vh'], panel
    assert panel['short'] == 0, panel


@at(EVERY)
def test_the_page_body_keeps_a_readable_width_on_a_large_screen(stub, page, app_url, width):
    open_classes(stub, page, app_url)
    body = page.evaluate(
        "() => { const el = document.querySelector('[data-page-width=default]'); return el && el.getBoundingClientRect().width; }"
    )
    assert body is not None
    assert body <= 1280 + 0.5, f'{body}px wide at {width}px'
    if width <= 1280:
        assert body >= width - 1, f'the body fills a screen narrower than its cap: {body}'


@at(PHONES)
def test_a_dialog_fits_a_short_screen_and_scrolls(stub, page, app_url, width):
    page.set_viewport_size({'width': width, 'height': 240})
    reg = Projects()
    reg.referenced_by = [{'project': 'beta', 'profile': 'tags_v2'}]
    reg.install(stub)
    open_projects(page, app_url)
    row_action(page, 'delete', 'alpha').click()
    expect(page.get_by_test_id('delete-project-references')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    page.wait_for_timeout(200)
    fit = page.evaluate(
        """() => {
          const panel = document.querySelector('[role=dialog] > div.relative');
          const r = panel.getBoundingClientRect();
          return { top: r.top, bottom: r.bottom, vh: innerHeight,
                   scrolls: panel.scrollHeight > panel.clientHeight,
                   overflowY: getComputedStyle(panel).overflowY };
        }"""
    )
    assert fit['top'] >= 0 and fit['bottom'] <= fit['vh'] + 0.5, fit
    if fit['scrolls']:
        assert fit['overflowY'] in ('auto', 'scroll'), fit
