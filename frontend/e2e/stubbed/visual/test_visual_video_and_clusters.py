"""Browser-look references of the video screens, the send dialog and the cluster scope (1440 and 430 px).

Same method as `test_visual_settings.py`: the stub of the behaviour test of the screen, then the picture
against the committed reference.
"""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from looks import LOOKS, compare
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_video import VIDEO_ID
from stub_video_screens import serve_video_viewer
from test_cluster_scope_toolbar import _open as open_cluster_scope, _serve as serve_clusters
from test_send_to_project import _open as open_library_for_send, _open_dialog, _select_month


VIEWER_URL = f'{LIBRARY_URL}/photo/{VIDEO_ID}'


@pytest.mark.parametrize('state', ['analysing', 'refused'])
@LOOKS
def test_video_detail_in_each_analysis_state(stub, page, app_url, assert_snapshot, look, state):
    serve_video_viewer(stub, state=state)
    page.set_viewport_size(look)
    page.goto(f'{app_url}{VIEWER_URL}')
    page.get_by_test_id('video-analysis-words').wait_for(timeout=ACTION_TIMEOUT_MS)
    compare(assert_snapshot, page, f'{state}-{look["width"]}.png')


@LOOKS
def test_analyse_with_dialog_of_a_video(stub, page, app_url, assert_snapshot, look):
    serve_video_viewer(stub, state='done')
    page.set_viewport_size(look)
    page.goto(f'{app_url}{VIEWER_URL}')
    page.get_by_test_id('video-analyse-with').click()
    page.get_by_test_id('analyse-dialog').wait_for(timeout=ACTION_TIMEOUT_MS)
    # The count of videos arrives 250 ms after the dialog opens (the preview call is debounced) and
    # enables Analyze; a picture taken before it shows a skeleton and a disabled button.
    expect(page.get_by_test_id('analyse-start')).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    compare(assert_snapshot, page, f'analyse-with-{look["width"]}.png')


@LOOKS
def test_send_to_project_dialog(stub, page, app_url, assert_snapshot, look):
    open_library_for_send(stub, page, app_url, look)
    _select_month(page)
    dialog = _open_dialog(page)
    dialog.get_by_test_id('send-classes').wait_for(timeout=ACTION_TIMEOUT_MS)
    compare(assert_snapshot, page, f'send-{look["width"]}.png')


@LOOKS
def test_cluster_scope(stub, page, app_url, assert_snapshot, look):
    serve_clusters(stub, [])
    page.set_viewport_size(look)
    open_cluster_scope(page, app_url)
    page.wait_for_load_state('networkidle')
    compare(assert_snapshot, page, f'cluster-scope-{look["width"]}.png')
