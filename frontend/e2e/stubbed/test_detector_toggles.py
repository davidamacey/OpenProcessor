"""The source image overlay of a photo found by two detectors: one switch per detector hides or
shows that detector's boxes; a photo with one detector has no switch; at 430 px nothing overflows.
The image editor has the same switch: a hidden detector's boxes are not drawn, not listed and not
selectable, and a person's own box stays."""

from __future__ import annotations

from fixtures.contract import box_view, fill, image_detail
from fixtures.image_editor import Editor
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
            _box('parts-a', 'parts', '3', 0.75),
            _box('drawn', None, None, 0.45),
        ],
    )
    detail['detectors'] = [
        _detector('yolo11', '1', 'yolo11 (1)', 2),
        _detector('yolo11', '2', 'yolo11 (2)', 1),
        _detector('parts', '3', 'parts', 1),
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
    assert _drawn(page) == ['drawn', 'parts-a', 'v1-a', 'v1-b', 'v2-a']
    shot(page, 'detector-toggles-all-on', widths=(1440, 430))

    page.set_viewport_size({'width': 1440, 'height': 1000})
    toggles.get_by_role('button', name='yolo11 (1)').click()
    expect(toggles.get_by_role('button', name='yolo11 (1)')).to_have_attribute(
        'aria-pressed', 'false'
    )
    assert _drawn(page) == ['drawn', 'parts-a', 'v2-a']
    shot(page, 'detector-toggles-one-off', widths=(1440, 430))

    page.set_viewport_size({'width': 1440, 'height': 1000})
    toggles.get_by_role('button', name='parts').click()
    assert _drawn(page) == ['drawn', 'v2-a']
    toggles.get_by_role('button', name='yolo11 (1)').click()
    assert _drawn(page) == ['drawn', 'v1-a', 'v1-b', 'v2-a']
    assert [e for e in stub.console_errors if e.startswith('pageerror')] == []


def _outline(page, crop_id: str) -> str:
    return page.evaluate(
        """id => getComputedStyle(document.querySelector(
            `[role=dialog] [data-testid=overlay-box][data-crop-id="${id}"]`)).outlineColor""",
        crop_id,
    )


def test_a_chip_shows_the_colour_its_boxes_are_ringed_in(stub, page, app_url):
    _open_source_image(stub, page, app_url, _two_versions())
    toggles = page.get_by_test_id('detector-toggles')
    expect(toggles).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dots = toggles.get_by_test_id('detector-dot')
    expect(dots).to_have_count(3)
    chip_colours = [
        dots.nth(i).evaluate('el => getComputedStyle(el).backgroundColor') for i in range(3)
    ]
    assert len(set(chip_colours)) == 3, chip_colours
    assert _outline(page, 'v1-a') == _outline(page, 'v1-b') == chip_colours[0]
    assert _outline(page, 'v2-a') == chip_colours[1]
    assert _outline(page, 'parts-a') == chip_colours[2]
    # a box a person drew belongs to no detector: no ring
    assert (
        page.evaluate(
            """() => getComputedStyle(document.querySelector(
            '[role=dialog] [data-crop-id=drawn]')).outlineStyle"""
        )
        == 'none'
    )


def _label_overlaps(page) -> list[tuple[str, str]]:
    return page.evaluate(
        """() => {
            const labels = [...document.querySelectorAll(
              '[role=dialog] [data-testid=box-label]')].map(el => (
              {text: el.textContent.trim(), r: el.getBoundingClientRect()}));
            const hits = [];
            for (let i = 0; i < labels.length; i++)
              for (let j = i + 1; j < labels.length; j++) {
                const a = labels[i].r, b = labels[j].r;
                if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom)
                  hits.push([labels[i].text, labels[j].text]);
              }
            return hits;
        }"""
    )


def test_box_labels_do_not_cover_each_other_at_either_width(stub, page, app_url):
    _open_source_image(stub, page, app_url, _two_versions())
    expect(page.get_by_test_id('detector-toggles')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.get_by_test_id('box-label').count() == 5
    assert _label_overlaps(page) == []
    page.set_viewport_size({'width': 430, 'height': 900})
    page.wait_for_function(
        "document.querySelector('[role=dialog] [data-testid=detector-toggles]').getBoundingClientRect().right <= 430"
    )
    # the layout is redone when the picture's size changes
    page.wait_for_function(
        """() => {
            const ls = [...document.querySelectorAll('[role=dialog] [data-testid=box-label]')]
              .map(e => e.getBoundingClientRect());
            return ls.every((a, i) => ls.every((b, j) => i >= j || !(a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom)));
        }"""
    )
    assert _label_overlaps(page) == []
    shot(page, 'box-labels-apart', widths=(1440, 430))


def test_the_close_button_stays_inside_the_dialog_at_both_widths(stub, page, app_url):
    _open_source_image(stub, page, app_url, _two_versions())
    dialog = page.get_by_role('dialog', name='Source image')
    for width in (1440, 430):
        page.set_viewport_size({'width': width, 'height': 1000})
        close = dialog.get_by_role('button', name='Close')
        expect(close).to_be_visible()
        panel = close.locator('xpath=..').bounding_box()
        button = close.bounding_box()
        assert panel is not None and button is not None
        assert button['x'] >= panel['x'] - 0.5, (width, button, panel)
        assert button['y'] >= panel['y'] - 0.5, (width, button, panel)
        assert button['x'] + button['width'] <= panel['x'] + panel['width'] + 0.5, (
            width,
            button,
            panel,
        )
        assert button['y'] + button['height'] <= panel['y'] + panel['height'] + 0.5, (
            width,
            button,
            panel,
        )
    shot(page, 'overlay-close-inside', widths=(1440, 430))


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


def _open_editor(stub, page, app_url) -> Editor:
    ed = Editor(stub)
    ed.boxes['c1'].update(detector='yolo11', detector_version='1')
    ed.boxes['c2'].update(detector='yolo11', detector_version='2')
    ed.add_item('c3', 'bus', [0.1, 0.6, 0.3, 0.9])
    detectors = [
        _detector('yolo11', '1', 'yolo11 (1)', 1),
        _detector('yolo11', '2', 'yolo11 (2)', 1),
    ]

    def detail(request, match):
        return {**ed.detail(request, match), 'detectors': detectors}

    stub.on('GET', r'/images/img-\d$', detail)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    ed.open(page, app_url)
    return ed


def _editor_drawn(page) -> list[str]:
    boxes = page.get_by_test_id('overlay-box')
    return sorted(boxes.nth(i).get_attribute('data-crop-id') for i in range(boxes.count()))


def _editor_listed(page) -> list[str | None]:
    rows = page.get_by_test_id('object-list').locator('li[data-crop-id]')
    return [rows.nth(i).get_attribute('data-crop-id') for i in range(rows.count())]


def test_the_editor_hides_the_boxes_of_a_switched_off_detector(stub, page, app_url):
    _open_editor(stub, page, app_url)
    toggles = page.get_by_test_id('detector-toggles')
    expect(toggles.get_by_role('button')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    assert _editor_drawn(page) == ['c1', 'c2', 'c3']
    shot(page, 'editor-detector-toggles-all-on', widths=(1440, 430))

    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.keyboard.press('Tab')
    expect(page.get_by_test_id('selected-box')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    toggles.get_by_role('button', name='yolo11 (1)').click()
    expect(page.get_by_test_id('selected-box')).to_have_count(0)
    assert _editor_drawn(page) == ['c2', 'c3']
    assert _editor_listed(page) == ['c2', 'c3']
    shot(page, 'editor-detector-toggles-one-off', widths=(1440, 430))

    page.set_viewport_size({'width': 1440, 'height': 1000})
    toggles.get_by_role('button', name='yolo11 (2)').click()
    assert _editor_drawn(page) == ['c3']
    assert _editor_listed(page) == ['c3']
    toggles.get_by_role('button', name='yolo11 (1)').click()
    toggles.get_by_role('button', name='yolo11 (2)').click()
    assert _editor_drawn(page) == ['c1', 'c2', 'c3']
    assert [e for e in stub.console_errors if e.startswith('pageerror')] == []


def test_the_editor_switch_fits_at_430_px(stub, page, app_url):
    _open_editor(stub, page, app_url)
    toggles = page.get_by_test_id('detector-toggles')
    expect(toggles).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.set_viewport_size({'width': 430, 'height': 900})
    for i in range(toggles.get_by_role('button').count()):
        b = toggles.get_by_role('button').nth(i).bounding_box()
        assert b is not None and b['x'] >= 0 and b['x'] + b['width'] <= 430
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
