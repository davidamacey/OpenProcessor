"""The drawn rectangles land on the pixels of the picture, in a real layout engine.

Both panes of `/review` show a picture inside a box of another shape: the source image
(`SourceImageOverlay`, boxes as `%` of its wrapper) and the crop preview with its outline
(`CropPreviewOutline`, an SVG over an `object-contain` `<img>`). jsdom does no layout, so a
component test cannot see a wrapper that does not have the picture's shape. Here the picture has a
known natural size and each box a known `bbox_norm`, and every drawn rectangle is compared with the
pixels the browser actually painted the picture on.
"""

from __future__ import annotations

from typing import Any

import pytest
from fixtures.contract import box_view, fill, image_detail
from fixtures.overlay_geometry import assert_on_picture, measure
from fixtures.wire import make_item
from harness.constants import ACTION_TIMEOUT_MS, review_url
from playwright.sync_api import expect


BOXES: dict[str, list[float]] = {
    'top-left': [0.05, 0.1, 0.3, 0.4],
    'bottom-right': [0.65, 0.6, 0.95, 0.98],
}
PREVIEW_BOX = [0.2, 0.25, 0.7, 0.9]
# Natural sizes of the served renditions: landscape, portrait and panorama, all larger than the pane.
PICTURES = {'landscape': (1600, 1200), 'portrait': (800, 1600), 'panorama': (1600, 400)}
VIEWPORTS = {'desktop': (1440, 900), 'phone': (430, 900)}
TOLERANCE_PX = 0.5
# The least height at which a picture is a picture: the collapsed phone strip is 120 px in all.
MIN_PICTURE_PX = 40


def _svg(width: int, height: int) -> bytes:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'<rect width="{width}" height="{height}" fill="#3f3f46"/></svg>'
    ).encode()


def _open_review(stub: Any, page: Any, app_url: str, width: int, height: int) -> None:
    item = make_item(
        crop_id='crop-geo',
        image_id='img-geo',
        class_id=1,
        class_name='widget_a',
        bbox_norm=BOXES['top-left'],
        thumbnail_url='/curation/crops/crop-geo/thumbnail',
        preview_url='/curation/crops/crop-geo/preview',
        region_boxes=[],
    )
    item['reason'] = 'uncertainty'
    stub.on(
        'GET',
        r'(?<!/stats)/classes(\?|$)',
        {
            'classes': [
                {
                    'class_id': 1,
                    'class_name': 'widget_a',
                    'kind': 'item',
                    'group': 'widgets',
                    'hotkey_letter': 'w',
                    'sample_count': 1,
                    'validated_count': 1,
                    'deprecated': False,
                }
            ]
        },
    )
    stub.on('GET', r'/methods(\?|$)', {'strategies': [], 'flags': {}})
    stub.on(
        'GET',
        r'/review/(?!tabs)',
        {'items': [item], 'total': 1, 'next_cursor': None, 'limit': 30},
    )
    detail = image_detail(
        'img-geo',
        [item],
        boxes=[box_view(f'crop-{n}', n, bbox_norm=b) for n, b in BOXES.items()],
        width=width,
        height=height,
        source='fixture',
    )
    stub.on('GET', r'/images/[^/]+$', detail)
    stub.on('GET', r'/images/[^/]+/file(\?|$)', (200, _svg(width, height), 'image/svg+xml'))
    stub.on('GET', r'/crops/crop-geo/preview(\?|$)', (200, _svg(width, height), 'image/svg+xml'))
    stub.on('GET', r'/crops/[^/]+/preview_box(\?|$)', fill('CropPreviewBox', box=PREVIEW_BOX))
    page.goto(review_url(app_url, 'to_label'))


def _assert_clean(stub: Any) -> None:
    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert errors == [], errors
    assert stub.unhandled == [], stub.unhandled


@pytest.mark.parametrize('viewport', VIEWPORTS)
@pytest.mark.parametrize('shape', PICTURES)
def test_source_boxes_land_on_the_picture(stub, page, app_url, shape, viewport):
    page.set_viewport_size(dict(zip(('width', 'height'), VIEWPORTS[viewport], strict=True)))
    _open_review(stub, page, app_url, *PICTURES[shape])

    root = '[data-testid="review-source-panel"]'
    args = (root, 'img[alt="source"]', '[data-testid="overlay-box"]', len(BOXES), ACTION_TIMEOUT_MS)
    measured = measure(page, *args)
    assert measured['picture']['height'] >= MIN_PICTURE_PX, measured['picture']
    assert_on_picture(measured, list(BOXES.values()), TOLERANCE_PX)
    hide_boxes = page.get_by_test_id('review-source-panel').get_by_role('button', name='hide boxes')
    if viewport == 'phone':
        # The collapsed strip keeps its height for the picture; the expanded pane is one more
        # shape of the same container and has the controls back.
        expect(hide_boxes).to_be_hidden()
        page.get_by_test_id('review-source-toggle').click()
        assert_on_picture(measure(page, *args), list(BOXES.values()), TOLERANCE_PX)
    expect(hide_boxes).to_be_visible()
    _assert_clean(stub)


@pytest.mark.parametrize('viewport', VIEWPORTS)
@pytest.mark.parametrize('shape', PICTURES)
def test_crop_outline_lands_on_the_picture(stub, page, app_url, shape, viewport):
    page.set_viewport_size(dict(zip(('width', 'height'), VIEWPORTS[viewport], strict=True)))
    _open_review(stub, page, app_url, *PICTURES[shape])

    measured = measure(
        page,
        '[data-testid="review-crop-panel"]',
        'img[alt="crop"]',
        '[data-testid="crop-preview-outline"] rect',
        1,
        ACTION_TIMEOUT_MS,
    )
    assert_on_picture(measured, [PREVIEW_BOX], TOLERANCE_PX)
    _assert_clean(stub)
