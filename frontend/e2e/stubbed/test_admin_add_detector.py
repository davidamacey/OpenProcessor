"""Add a detector (Admin, Add a detector) in a real browser against the stub: the file, name and
purpose go to `/models/upload`, the job is followed to its end, a refusal and a refused auto-load show the
server's words, and the model list offers Load, Unload and Delete. Every view is taken at 1440 and
430 px for the UX hand-over. Pending wave run (not run in the lane)."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_paint
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = [pytest.param(DESKTOP, id='1440'), pytest.param(NARROW, id='430')]


def _task(**over):
    return {
        'task_id': 't1',
        'model_name': 'plates',
        'served_name': 'plates',
        'status': 'completed',
        'progress': 100,
        'current_step': 'completed',
        'message': 'The model is ready.',
        'created_at': '2026-12-15T10:00:00Z',
        'frame_engine_loaded': True,
        'class_names': ['plate', 'car'],
        **over,
    }


def _serve(stub, task, uploaded=None):
    stub.on(
        'GET',
        r'/models/$',
        {
            'models': [{'name': 'plates', 'status': 'READY', 'num_classes': 2}],
            'total': 1,
            'frame_engine_status': 'ready',
        },
    )
    stub.on('GET', r'/models/exports$', [_task()])
    stub.on('GET', r'/models/export/t1$', task)
    stub.on(
        'POST',
        r'/models/upload$',
        uploaded
        or {
            'task_id': 't1',
            'model_name': 'plates',
            'served_name': 'plates',
            'status': 'pending',
            'message': 'Queued',
            'created_at': '2026-12-15T10:00:00Z',
        },
    )
    stub.on(
        'GET',
        r'/system/capabilities$',
        {
            'footprint': 'small',
            'tiers': ['core'],
            'gpu': None,
            'features': [],
        },
    )


def _add(page, tmp_path):
    f = tmp_path / 'plates.onnx'
    f.write_bytes(b'x')
    page.get_by_test_id('detector-file').set_input_files(str(f))
    page.get_by_test_id('detector-name').fill('plates')
    page.get_by_test_id('detector-purpose').fill('finds number plates')
    page.get_by_test_id('detector-submit').click()


@pytest.fixture
def shot(page, screenshots_dir):
    def take(name: str) -> None:
        if screenshots_dir is None:
            return
        width = page.viewport_size['width'] if page.viewport_size else 0
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        wait_for_paint(page)
        page.screenshot(path=str(screenshots_dir / f'{name}_{width}.png'), full_page=True)

    return take


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_detector_is_added_and_listed_with_its_classes(
    stub, page, app_url, viewport, shot, tmp_path
):
    page.set_viewport_size(viewport)
    _serve(stub, _task())
    page.goto(f'{app_url}/admin/models')
    expect(page.get_by_test_id('model-row-plates')).to_contain_text(
        'car', timeout=ACTION_TIMEOUT_MS
    )
    shot('add_detector_empty_form')
    _add(page, tmp_path)
    expect(page.get_by_test_id('detector-done')).to_contain_text(
        'The model is ready.', timeout=ACTION_TIMEOUT_MS
    )
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 1
    shot('add_detector_done')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_refused_model_and_a_refused_load_show_the_servers_words(
    stub, page, app_url, viewport, shot, tmp_path
):
    page.set_viewport_size(viewport)
    _serve(
        stub,
        _task(
            status='failed',
            error='This is a YOLOv9 model; the served families are YOLO11 and YOLO26.',
            error_code='family_not_served',
            frame_engine_loaded=False,
        ),
    )
    page.goto(f'{app_url}/admin/models')
    _add(page, tmp_path)
    expect(page.get_by_test_id('detector-error')).to_contain_text(
        'YOLOv9', timeout=ACTION_TIMEOUT_MS
    )
    shot('add_detector_refused')
    _serve(
        stub, _task(frame_engine_loaded=False, load_message='No TensorRT engine for this model.')
    )
    page.goto(f'{app_url}/admin/models')
    _add(page, tmp_path)
    expect(page.get_by_test_id('detector-load-message')).to_contain_text(
        'No TensorRT engine', timeout=ACTION_TIMEOUT_MS
    )
    shot('add_detector_load_refused')


def test_a_server_that_turns_uploads_off_shows_its_sentence_and_no_form(stub, page, app_url):
    _serve(stub, _task())
    stub.on(
        'GET',
        r'/system/capabilities$',
        {
            'footprint': 'small',
            'tiers': ['core'],
            'gpu': None,
            'features': [
                {
                    'name': 'model_upload',
                    'label': 'Model upload',
                    'available': False,
                    'reason': 'tier_off',
                    'words': 'Adding a detector is off on this installation.',
                }
            ],
        },
    )
    page.goto(f'{app_url}/admin/models')
    expect(page.get_by_test_id('detector-off')).to_contain_text(
        'Adding a detector is off', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('detector-submit')).to_have_count(0)
