"""The export page and its training-set lists: every small control is at least 24 by 24 CSS px
(WCAG 2.2, 2.5.8) and the thumbnail's select button has a tooltip (UX audit, gate row 10).
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_export_split_counts_and_holdout_freeze import register_export_mount
from test_training_set_screen import serve as serve_training_set


MIN_TARGET_PX = 24


def _open(stub, page, app_url):
    serve_training_set(stub)
    register_export_mount(stub)
    page.goto(f'{app_url}/p/default/export')
    expect(page.get_by_test_id('training-set-total-in')).to_contain_text(
        '3', timeout=ACTION_TIMEOUT_MS
    )


def test_small_controls_are_at_least_24_px_and_the_thumbnail_button_has_a_tooltip(
    stub, page, app_url
):
    _open(stub, page, app_url)
    page.get_by_test_id('training-set-grid-in').hover()
    small = page.evaluate(
        """(min) => {
          const out = [];
          const boxes = [
            ...document.querySelectorAll('summary'),
            ...document.querySelectorAll('label:has(input[type=checkbox])'),
            ...document.querySelectorAll('[data-testid=card-hover-controls] button'),
          ];
          for (const el of boxes) {
            const r = el.getBoundingClientRect();
            if (r.width && (r.height < min || r.width < min)) {
              out.push(`${el.tagName} ${(el.textContent || el.ariaLabel || '').trim().slice(0, 40)} ${Math.round(r.width)}x${Math.round(r.height)}`);
            }
          }
          return out;
        }""",
        MIN_TARGET_PX,
    )
    assert small == [], small
    select = page.get_by_test_id('training-set-grid-in').locator('button[data-crop-id]').first
    expect(select).to_have_attribute('title', 'Select this crop')
