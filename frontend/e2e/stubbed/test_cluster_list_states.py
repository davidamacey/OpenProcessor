"""The cluster list's loading, failed and filtered-empty states use the product's building blocks
and plain words (UX audit of the needs-review filter, gate row 10): a skeleton while it loads, the
shared error block when it fails, and no internal words in the empty state.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_cluster_list_filters import serve


LIST = '/p/default/workspace?view=clusters'


def test_a_loading_list_draws_a_skeleton_not_a_line_of_text(stub, page, app_url):
    serve(stub, [])
    stub.page.route('**/clusters?*', lambda route: None)
    page.goto(f'{app_url}{LIST}')
    loading = page.locator('[data-testid=workspace-view] [role=status][aria-label=Loading]')
    expect(loading).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_list_uses_the_shared_error_block(stub, page, app_url):
    serve(stub, [])
    stub.on('GET', r'/clusters(\?|$)', (500, {'detail': 'The clusters could not be read.'}))
    page.goto(f'{app_url}{LIST}')
    error = page.get_by_test_id('clusters-error').get_by_test_id('error-state')
    expect(error).to_contain_text('Could not load clusters', timeout=ACTION_TIMEOUT_MS)
    expect(error.get_by_test_id('error-state-message')).to_have_text(
        'The clusters could not be read.'
    )


def test_the_filtered_empty_state_has_no_internal_words(stub, page, app_url):
    serve(stub, [])
    stub.on(
        'GET',
        r'/clusters(\?|$)',
        (200, {'items': [], 'total': 0, 'representatives_limit': 24, 'sort': 'size_desc'}),
    )
    page.goto(f'{app_url}{LIST}&needs_review=true')
    empty = page.get_by_test_id('clusters-filtered-empty')
    expect(empty).to_contain_text('No clusters match these filters', timeout=ACTION_TIMEOUT_MS)
    assert 'serving partition' not in empty.inner_text()
