"""A library-only install refuses a workspace with one served sentence; the dialog only shows it.

The stub answers what the API answers (409 `project_tiers_off`, tests/projects/test_create_workspace_tiers_off.py)
for a workspace, and the normal create for a library.
Set OP_E2E_SHOT_DIR=<dir> to save full-page screenshots at 1440 and 430 px.
"""

from __future__ import annotations

import re
from typing import Any

from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import wait_for_write
from playwright.sync_api import expect
from test_projects_crud import API_PREFIX, Projects


WIDTHS = (1440, 430)
SENTENCE = (
    'This install has the photo library only. Workspaces for labeling and training need the '
    'tiers curation, vlm, trainer: run the installer again with '
    '--tiers core,curation,vlm,trainer,cropwright,render.'
)


def _install(stub: Any) -> Projects:
    reg = Projects()
    reg.install(stub)

    def create(request: Any, match: Any) -> Any:
        if request.post_data_json['kind'] == 'workspace':
            return (409, {'detail': {'error': 'project_tiers_off', 'message': SENTENCE}})
        return reg.create(request, match)

    # the last handler that matches answers
    stub.on('POST', rf'^{re.escape(API_PREFIX)}/projects$', create)
    return reg


def test_a_workspace_create_shows_the_sentence(stub, page, app_url):
    _install(stub)
    page.goto(f'{app_url}/projects')
    page.get_by_test_id('projects-create').click()
    page.get_by_test_id('create-project-slug').fill('cars')
    page.get_by_test_id('create-project-name').fill('Cars')
    page.get_by_test_id('create-project-submit').click()
    expect(page.get_by_test_id('create-project-error')).to_have_text(
        SENTENCE, timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('create-project-dialog')).to_be_visible()
    shot(page, 'create-workspace-tiers-off', widths=WIDTHS)


def test_a_library_create_still_succeeds(stub, page, app_url):
    reg = _install(stub)
    page.goto(f'{app_url}/projects')
    page.get_by_test_id('projects-create').click()
    page.get_by_test_id('create-project-kind').get_by_role('radio', name='Photo library').click()
    page.get_by_test_id('create-project-slug').fill('holiday')
    page.get_by_test_id('create-project-name').fill('Holiday photos')
    page.get_by_test_id('create-project-submit').click()
    page.get_by_test_id('project-row-holiday').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('create-project-error')).to_have_count(0)
    wait_for_write(page, reg.writes, lambda w: w[2]['kind'] == 'library')
