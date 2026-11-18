"""The source image overlay of a photo found by two detectors: one switch per detector hides or
shows that detector's boxes; a photo with one detector has no switch; at 430 px nothing overflows."""

from __future__ import annotations

from fixtures.contract import box_view, fill, image_detail
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect
from test_review_view import serve


PICTURE = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480">'
    b'<rect width="640" height="480" fill="#6b7280"/></svg>'
)


def _detector(name: str, version: str | None, label: str, n_boxes: int) -> dict:
    ident = f'{name}@{version}' if version else name
    return fill('DetectorView', id=ident, name=name, version=version, label=label, n_boxes=n_boxes)


def _box(crop_id: str, detector: str | None, version: str | None, x: float) -> dict:
    return box_view(
        crop_id,
        f'{crop_id} label',
        bbox_norm=[x, 0.2, x + 0.2, 0.6],
        detector=detector,
        detector_version=version,
    )


def _open_source_image(stub, page, app_url, detail: dict) -> None:
    serve(stub)
    stub.on('GET', r'/images/[^/]+/file$', (200, PICTURE, 'image/svg+xml'))
    stub.on('GET', r'/images/[^/]+$', detail)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.goto(f'{app_url}/p/default/workspace?view=detections')
    expect(page.locator('[data-crop-id]').nth(3)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    card = (
        page.locator('[data-crop-id]')
        .nth(2)
        .locator('xpath=ancestor::div[contains(@class,"group")][1]')
    )
    card.hover()
    card.get_by_role('button', name='Expand').click()
    expect(page.get_by_role('dialog', name='Source image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _two_versions() -> dict:
    detail = image_detail(
        'img-0',
        width=640,
        height=480,
        boxes=[
            _box('v1-a', 'yolo11', '1', 0.05),
            _box('v1-b', 'yolo11', '1', 0.3),
            _box('v2-a', 'yolo11', '2', 0.55),
            _box('plates-a', 'plates', '3', 0.75),
            _box('drawn', None, None, 0.45),
        ],
    )
    detail['detectors'] = [
        _detector('yolo11', '1', 'yolo11 (1)', 2),
        _detector('yolo11', '2', 'yolo11 (2)', 1),
        _detector('plates', '3', 'plates', 1),
    ]
    return detail


def _drawn(page) -> list[str]:
    boxes = page.get_by_role('dialog').get_by_test_id('overlay-box')
    return sorted(boxes.nth(i).get_attribute('data-crop-id') for i in range(boxes.count()))


def test_a_switch_hides_only_the_boxes_of_its_detector_version(stub, page, app_url):
    _open_source_image(stub, page, app_url, _two_versions())
    toggles = page.get_by_test_id('detector-toggles')
    expect(toggles).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(toggles.get_by_role('button')).to_have_count(3)
    assert _drawn(page) == ['drawn', 'plates-a', 'v1-a', 'v1-b', 'v2-a']
    shot(page, 'detector-toggles-all-on', widths=(1440, 430))

    page.set_viewport_size({'width': 1440, 'height': 1000})
    toggles.get_by_role('button', name='yolo11 (1)').click()
    expect(toggles.get_by_role('button', name='yolo11 (1)')).to_have_attribute(
        'aria-pressed', 'false'
    )
    assert _drawn(page) == ['drawn', 'plates-a', 'v2-a']
    shot(page, 'detector-toggles-one-off', widths=(1440, 430))

    page.set_viewport_size({'width': 1440, 'height': 1000})
    toggles.get_by_role('button', name='plates').click()
    assert _drawn(page) == ['drawn', 'v2-a']
    toggles.get_by_role('button', name='yolo11 (1)').click()
    assert _drawn(page) == ['drawn', 'v1-a', 'v1-b', 'v2-a']
    assert [e for e in stub.console_errors if e.startswith('pageerror')] == []


def test_nothing_overflows_at_430_px(stub, page, app_url):
    _open_source_image(stub, page, app_url, _two_versions())
    toggles = page.get_by_test_id('detector-toggles')
    expect(toggles).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.set_viewport_size({'width': 430, 'height': 900})
    box = toggles.bounding_box()
    assert box is not None and box['x'] >= 0 and box['x'] + box['width'] <= 430
    for i in range(toggles.get_by_role('button').count()):
        b = toggles.get_by_role('button').nth(i).bounding_box()
        assert b is not None and b['x'] >= 0 and b['x'] + b['width'] <= 430
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


def test_a_photo_with_one_detector_has_no_switch(stub, page, app_url):
    detail = image_detail('img-0', width=640, height=480, boxes=[_box('only', 'yolo11', '1', 0.2)])
    detail['detectors'] = [_detector('yolo11', '1', 'yolo11', 1)]
    _open_source_image(stub, page, app_url, detail)
    expect(page.get_by_role('dialog').get_by_test_id('overlay-box')).to_have_count(
        1, timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('detector-toggles')).to_have_count(0)
    shot(page, 'detector-toggles-one-detector', widths=(1440, 430))
