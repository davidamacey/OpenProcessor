"""Live read-only tier: the rectangles on screen are the API's boxes, on the pixels they name.

For one item of the seeded workspace, both `/review` panes are measured in the browser: every box
over the source picture against `GET {prefix}/images/{id}`, and the outline over the crop preview
against `GET {prefix}/crops/{id}/preview_box`, within one CSS pixel at a desktop and a phone width.
"""

from __future__ import annotations

from typing import Any

import pytest
from conftest import api_get, page_path
from fixtures.overlay_geometry import assert_on_picture, measure


TOLERANCE_PX = 1.0
TIMEOUT_MS = 30_000
# The most items looked at for one whose picture has boxes.
CANDIDATES = 50
SOURCE = '[data-testid="review-source-panel"]'
CROP = '[data-testid="review-crop-panel"]'


def _item_with_boxes(
    live_url: str, workspace: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The first served item whose picture has boxes, and the boxes `BoxLayer` draws for it: every
    item box, and the region boxes of the selected item alone."""
    items = api_get(live_url, workspace, f'/crops?limit={CANDIDATES}')['crops']
    for item in items:
        if not item.get('image_id') or not item.get('preview_url'):
            continue
        detail = api_get(live_url, workspace, f'/images/{item["image_id"]}')
        drawn = [b for b in detail['boxes'] if b['kind'] != 'region' or b['crop_id'] == item['id']]
        if drawn:
            return item, drawn
    raise AssertionError(
        f'none of the first {CANDIDATES} items of the seeded workspace has a box to draw'
    )


@pytest.mark.parametrize(('width', 'height'), [(1440, 900), (430, 900)])
def test_drawn_boxes_are_the_served_boxes_on_the_served_pixels(
    guarded_page: Any, live_url: str, live_workspace: dict[str, Any], width: int, height: int
) -> None:
    item, boxes = _item_with_boxes(live_url, live_workspace)
    context = api_get(live_url, live_workspace, f'/crops/{item["id"]}/preview_box?pad=0.6')
    page = guarded_page.page
    page.set_viewport_size({'width': width, 'height': height})
    path = page_path(live_workspace, f'/workspace?view=review&focus=item:{item["id"]}')
    page.goto(f'{live_url}{path}', wait_until='domcontentloaded')

    toggle = page.get_by_test_id('review-source-toggle')
    toggle.wait_for(state='attached', timeout=TIMEOUT_MS)
    if toggle.is_visible():
        toggle.click()
    source = measure(
        page,
        SOURCE,
        'img[alt="source"]',
        '[data-testid="overlay-box"]',
        len(boxes),
        TIMEOUT_MS,
    )
    assert [r['cropId'] for r in source['drawn']] == [b['crop_id'] for b in boxes]
    assert_on_picture(source, [b['bbox_norm'] for b in boxes], TOLERANCE_PX)

    crop = measure(
        page,
        CROP,
        'img[alt="crop"]',
        '[data-testid="crop-preview-outline"] rect',
        1,
        TIMEOUT_MS,
    )
    assert_on_picture(crop, [context['box']], TOLERANCE_PX)
