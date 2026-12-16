"""Browser-look references of the auto-label loop review screen and metrics (1440 and 430 px).

Same method as `test_visual_settings.py`: the stub of the behaviour test of the screen, then the picture
against the committed reference.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from looks import LOOKS, compare
from playwright.sync_api import expect
from test_assist_loop_review import open_review, serve_review


@LOOKS
def test_verify_queue(stub, page, app_url, assert_snapshot, look):
    serve_review(stub)
    page.set_viewport_size(look)
    open_review(page, app_url)
    expect(page.get_by_test_id('loop-metrics')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    compare(assert_snapshot, page, f'verify-{look["width"]}.png')


@LOOKS
def test_blind_audit(stub, page, app_url, assert_snapshot, look):
    serve_review(stub)
    page.set_viewport_size(look)
    open_review(page, app_url)
    page.get_by_test_id('review-tab-blind_audit').click()
    expect(page.get_by_test_id('review-card')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    compare(assert_snapshot, page, f'blind-audit-{look["width"]}.png')
