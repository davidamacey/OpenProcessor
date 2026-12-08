"""Creating a library, the project switcher, and the links between a library and a workspace.

- the create dialog asks for a photo library or a labelling workspace and posts that `kind`
- the switcher lists libraries first, each with the photo-library icon
- "Show in library" is in a workspace image's details only when a library's served `by_content`
  answer says it holds the photo; "Show objects" opens the same project's workspace on the photo
Set OP_E2E_SHOT_DIR=<dir> to save full-page screenshots at 1440 and 430 px.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from fixtures.wire import project, projects_response
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import wait_for_write
from library.stub_data import LIBRARY_SLUG, serve_library
from playwright.sync_api import expect
from test_a11y_axe import AXE_JS
from test_gallery_view import serve as serve_gallery
from test_projects_crud import Projects


WIDTHS = (1440, 430)
API = '/curation'
BY_CONTENT = rf'^{re.escape(API)}/projects/{LIBRARY_SLUG}/library/photos/by_content/([^/]+)$'


def _serve_projects(stub: Any, *, libraries: bool = True) -> None:
    rows = [project(API, 'default', is_default=True, deletable=False)]
    rows.append(project(API, 'cars', display_name='Cars'))
    if libraries:
        rows.append(project(API, LIBRARY_SLUG, display_name='Holiday photos', kind='library'))
        rows.append(project(API, 'family', display_name='Family photos', kind='library'))
    stub.on('GET', rf'^{re.escape(API)}/projects$', projects_response(API, rows))


def test_the_create_dialog_posts_the_kind_chosen(stub, page, app_url):
    reg = Projects()
    reg.install(stub)
    page.goto(f'{app_url}/projects')
    page.get_by_test_id('project-row-default').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('projects-create').click()
    kind = page.get_by_test_id('create-project-kind')
    expect(kind.get_by_role('radio', name='Labeling workspace')).to_be_checked()
    expect(page.get_by_test_id('create-project-kind-help')).to_contain_text('train a model')
    shot(page, 'create-dialog-workspace', widths=WIDTHS)

    kind.get_by_role('radio', name='Photo library').click()
    help_text = page.get_by_test_id('create-project-kind-help')
    expect(help_text).to_contain_text('read where they are')
    expect(help_text).to_contain_text('workspace')
    page.get_by_test_id('create-project-slug').fill('holiday')
    page.get_by_test_id('create-project-name').fill('Holiday photos')
    shot(page, 'create-dialog-library', widths=WIDTHS)
    with page.expect_request(lambda r: r.method == 'POST' and r.url.endswith('/projects')):
        page.get_by_test_id('create-project-submit').click()
    page.get_by_test_id('project-row-holiday').wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_write(page, reg.writes, lambda w: w[2]['kind'] == 'library')


def test_the_switcher_lists_libraries_first_with_an_icon(stub, page, app_url):
    serve_gallery(stub, [])
    # the last handler that matches answers: the library's own reads (the switch lands on its
    # home) come first, so the project list below is the one served
    serve_library(stub)
    _serve_projects(stub)
    page.goto(f'{app_url}/p/default/workspace?view=gallery')
    page.get_by_test_id('project-switcher-trigger').click()
    page.get_by_test_id('project-option-default').wait_for(timeout=ACTION_TIMEOUT_MS)
    options = page.get_by_test_id('project-switcher-list').get_by_role('option')
    slugs = [o.get_attribute('data-testid') for o in options.all()]
    assert slugs == [
        f'project-option-{LIBRARY_SLUG}',
        'project-option-family',
        'project-option-default',
        'project-option-cars',
    ]
    for slug in (LIBRARY_SLUG, 'family'):
        expect(page.get_by_test_id(f'project-kind-library-{slug}')).to_be_visible()
    expect(page.get_by_test_id('project-kind-workspace-cars')).to_be_visible()
    expect(page.get_by_test_id('project-kind-library-cars')).to_have_count(0)
    # two labelled groups: the library rows under "Photo libraries", the rest under "Workspaces"
    libraries = page.get_by_role('group', name='Photo libraries')
    workspaces = page.get_by_role('group', name='Workspaces')
    expect(libraries.get_by_role('option')).to_have_count(2)
    expect(workspaces.get_by_role('option')).to_have_count(2)
    shot(page, 'switcher', widths=WIDTHS)

    page.keyboard.press('Enter')
    page.wait_for_url(re.compile(rf'/p/{LIBRARY_SLUG}/'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('project-switcher-trigger')).to_have_attribute(
        'aria-label', re.compile(r'^Library '), timeout=ACTION_TIMEOUT_MS
    )


def _open_details(page, app_url):
    page.set_viewport_size({'width': 1600, 'height': 900})
    page.goto(f'{app_url}/p/default/workspace?view=gallery')
    expect(page.get_by_test_id('image-card').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('image-card-open').nth(1).click()
    expect(page.get_by_test_id('image-details')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _serve_by_content(stub, *, held_by: str | None) -> list[str]:
    asked: list[str] = []

    def answer(request, match):
        asked.append(request.url)
        return (200, {'image_id': f'lib-{match.group(1)}', 'present': held_by is not None})

    stub.on('GET', BY_CONTENT, answer)
    stub.on(
        'GET',
        rf'^{re.escape(API)}/projects/family/library/photos/by_content/([^/]+)$',
        (200, {'image_id': 'x', 'present': False}),
    )
    return asked


def test_show_in_library_appears_only_when_a_library_holds_the_photo(stub, page, app_url):
    serve_gallery(stub, [])
    _serve_projects(stub)
    asked = _serve_by_content(stub, held_by=LIBRARY_SLUG)
    _open_details(page, app_url)
    link = page.get_by_test_id('show-in-library')
    expect(link).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert link.get_attribute('href') == f'/p/{LIBRARY_SLUG}/library/photo/lib-img-1'
    assert asked
    shot(page, 'workspace-details-held', widths=(1440,))
    page.set_viewport_size({'width': 430, 'height': 1000})
    page.goto(f'{app_url}/p/default/workspace?view=gallery')
    page.get_by_test_id('image-card-open').nth(1).click()
    expect(page.get_by_test_id('show-in-library')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert link.bounding_box()['height'] >= 24
    shot(page, 'workspace-details-held-430')


def test_show_in_library_is_absent_when_no_library_holds_it(stub, page, app_url):
    serve_gallery(stub, [])
    _serve_projects(stub)
    asked = _serve_by_content(stub, held_by=None)
    _open_details(page, app_url)
    expect(page.get_by_test_id('scope-image')).to_be_visible()
    expect(page.get_by_test_id('show-in-library')).to_have_count(0)
    assert asked
    shot(page, 'workspace-details-not-held', widths=(1440,))


def test_show_in_library_is_absent_with_no_library_at_all(stub, page, app_url):
    serve_gallery(stub, [])
    _serve_projects(stub, libraries=False)
    _open_details(page, app_url)
    expect(page.get_by_test_id('scope-image')).to_be_visible()
    expect(page.get_by_test_id('show-in-library')).to_have_count(0)


# -- the views, for the axe check below and for the UX audit (`audit/states.py`) ----------------


def serve_create(stub: Any) -> None:
    Projects().install(stub)


def open_create_dialog(page: Any) -> None:
    page.get_by_test_id('projects-create').click()
    page.get_by_test_id('create-project-kind').wait_for(timeout=ACTION_TIMEOUT_MS)


def refuse_create(page: Any) -> None:
    """Open the dialog and submit a slug the server already has, so it shows the served refusal."""
    open_create_dialog(page)
    page.get_by_test_id('create-project-slug').fill('alpha')
    page.get_by_test_id('create-project-name').fill('Another alpha')
    page.get_by_test_id('create-project-submit').click()
    page.get_by_test_id('create-project-error').wait_for(timeout=ACTION_TIMEOUT_MS)


def serve_switcher(stub: Any) -> None:
    serve_gallery(stub, [])
    _serve_projects(stub)


def open_switcher(page: Any) -> None:
    page.get_by_test_id('project-switcher-trigger').click()
    page.get_by_test_id(f'project-option-{LIBRARY_SLUG}').wait_for(timeout=ACTION_TIMEOUT_MS)


def serve_held(stub: Any) -> None:
    serve_gallery(stub, [])
    _serve_projects(stub)
    _serve_by_content(stub, held_by=LIBRARY_SLUG)


def serve_not_held(stub: Any) -> None:
    serve_gallery(stub, [])
    _serve_projects(stub)
    _serve_by_content(stub, held_by=None)


def open_details(page: Any) -> None:
    page.get_by_test_id('image-card-open').nth(1).click()
    page.get_by_test_id('image-details').wait_for(timeout=ACTION_TIMEOUT_MS)


def open_held_details(page: Any) -> None:
    open_details(page)
    page.get_by_test_id('show-in-library').wait_for(timeout=ACTION_TIMEOUT_MS)


VIEWS = [
    (
        'create-dialog',
        '/projects',
        serve_create,
        '[data-testid=project-row-default]',
        open_create_dialog,
    ),
    (
        'switcher',
        '/p/default/workspace?view=gallery',
        serve_switcher,
        '[data-testid=image-card]',
        open_switcher,
    ),
    (
        'workspace-details-held',
        '/p/default/workspace?view=gallery',
        serve_held,
        '[data-testid=image-card]',
        open_held_details,
    ),
]


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(
    ('path', 'setup', 'ready', 'reveal'), [v[1:] for v in VIEWS], ids=[v[0] for v in VIEWS]
)
def test_the_views_have_no_axe_violations(stub, page, app_url, width, path, setup, ready, reveal):
    setup(stub)
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(f'{app_url}{path}')
    expect(page.locator(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    reveal(page)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
