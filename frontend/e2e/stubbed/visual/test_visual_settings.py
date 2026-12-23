"""Browser-look references of the processing, models, plate-text and people screens (1440 and 430 px).

Each test opens the screen with the stub of the behaviour test of the same screen, then compares the
picture with the committed reference. What the screen says and does is tested beside those stubs; these
tests fail when it looks different.
"""

from __future__ import annotations

import copy

from harness.constants import ACTION_TIMEOUT_MS
from looks import LOOKS, compare
from test_bulk_ingest import _base
from test_models_page import MODELS
from test_people_faces_off import _open_off
from test_plate_text import URL as PLATE_URL, serve as serve_plate_text
from test_processing import _open as open_processing, _view


ACCURACY = {
    'warning': {
        'measured': True,
        'warning': True,
        'executor': 'tensorrt',
        'precision': 'int8',
        'text': 'This precision keeps 97.2% of the full-precision score.',
        'metric': 'mAP',
        'dataset': 'COCO val2017',
        'ratio': 0.972,
        'delta_points': -1.1,
        'measured_on': '2026-12-01',
    },
    'not_measured': {
        'measured': False,
        'warning': False,
        'executor': 'tensorrt',
        'precision': 'fp16',
        'text': 'Accuracy of this precision is not measured.',
    },
    'fine': {
        'measured': True,
        'warning': False,
        'executor': 'tensorrt',
        'precision': 'fp16',
        'text': 'Measured.',
        'ratio': 1.0,
    },
}


@LOOKS
def test_processing_photo_and_video_sections(stub, page, app_url, assert_snapshot, look):
    page.set_viewport_size(look)
    open_processing(stub, page, app_url)
    page.get_by_test_id('video-processing-custom').wait_for(timeout=ACTION_TIMEOUT_MS)
    compare(assert_snapshot, page, f'photo-{look["width"]}.png')
    page.get_by_test_id('video-processing-custom').scroll_into_view_if_needed()
    # The browser moves what it drew before the scroll or draws it again, as it finds time, and the text of
    # a select differs by a pixel between the two. Taken out and put back, the page is always drawn again.
    page.evaluate(
        """async () => {
          const main = document.querySelector('main'), top = main.scrollTop;
          main.style.display = 'none';
          await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
          main.style.display = '';
          main.scrollTop = top;
        }"""
    )
    compare(assert_snapshot, page, f'video-{look["width"]}.png')


@LOOKS
def test_skip_stages_of_the_bulk_dialog(stub, page, app_url, assert_snapshot, look):
    _base(stub)
    stub.on('GET', r'/processing$', _view())
    page.set_viewport_size(look)
    page.goto(f'{app_url}/p/default/ingest?tab=folder')
    page.get_by_test_id('bulk-path').fill('/data/archive/coco')
    page.get_by_test_id('skip-stages').get_by_text('Skip for this run').click()
    page.get_by_test_id('skip-stage-faces').check()
    compare(assert_snapshot, page, f'skip-stages-{look["width"]}.png')


@LOOKS
def test_models_page_with_the_three_accuracy_states(stub, page, app_url, assert_snapshot, look):
    models = copy.deepcopy(MODELS)
    for model, state in zip(models['models'], ('warning', 'not_measured', 'fine'), strict=True):
        model['accuracy'] = ACCURACY[state]
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/models/status(\?|$)', models)
    page.set_viewport_size(look)
    page.goto(f'{app_url}/p/default/models')
    page.get_by_test_id('model-accuracy').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    compare(assert_snapshot, page, f'models-{look["width"]}.png')


@LOOKS
def test_plate_text_groups_and_a_group(stub, page, app_url, assert_snapshot, look):
    serve_plate_text(stub)
    page.set_viewport_size(look)
    for name, path in (('groups', ''), ('group', '/group?same_text_as=crop-a%3Ab2')):
        page.goto(f'{app_url}{PLATE_URL}{path}')
        page.get_by_role('heading', name='Plate text', level=1).wait_for(timeout=ACTION_TIMEOUT_MS)
        page.wait_for_load_state('networkidle')
        compare(assert_snapshot, page, f'{name}-{look["width"]}.png')


@LOOKS
def test_people_settings_with_faces_off(stub, page, app_url, assert_snapshot, look):
    _open_off(stub, page, app_url, look)
    compare(assert_snapshot, page, f'faces-off-{look["width"]}.png')
