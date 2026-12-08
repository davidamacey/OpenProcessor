"""The accuracy audit's sample form on a project with nothing audited yet, at 430 px: it is its own
card, not inside the dashed empty-state box; its text reads from the left; and its inputs are wide
enough to show their whole placeholder. Measured in a real browser.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_paint
from playwright.sync_api import expect


EMPTY_REPORT = {
    'audited': 0,
    'pending': 0,
    'min_per_class': 30,
    'detector': [],
    'vlm': [],
    'confusion': {},
    'outcomes': {},
}

PLACEHOLDER_FITS = """el => {
  const s = getComputedStyle(el), c = document.createElement('canvas').getContext('2d');
  c.font = `${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
  const room = el.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
  return c.measureText(el.placeholder).width <= room;
}"""


def test_the_sample_form_is_a_card_of_its_own_and_shows_its_placeholders(stub, page, app_url):
    stub.on('GET', r'/audit/report(\?|$)', EMPTY_REPORT)
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    page.set_viewport_size({'width': 430, 'height': 900})
    page.goto(f'{app_url}/p/default/quality/audit')
    expect(page.get_by_test_id('audit-empty')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)
    form = page.get_by_test_id('audit-start')
    assert page.get_by_test_id('audit-empty').get_by_test_id('audit-start').count() == 0
    assert form.evaluate('el => getComputedStyle(el).textAlign') in ('start', 'left')
    for test_id in ('audit-sample-size', 'audit-min-per-class'):
        assert page.get_by_test_id(test_id).evaluate(PLACEHOLDER_FITS), test_id
