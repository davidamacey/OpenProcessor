"""Text on objects, Search: the text and the match kind go to the crops list; the text stays out of
the address; an empty answer says why in the server's words; a failed search says so and retries.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect
from test_identity_text import URL, serve


def search(page, text: str, match: str | None = None) -> None:
    page.get_by_test_id('text-search-input').fill(text)
    if match:
        page.get_by_role('radio', name=match).click()
    page.get_by_test_id('text-search-submit').click()


def test_a_search_sends_the_reading_and_the_match_kind_and_keeps_the_text_out_of_the_address(
    stub, page, app_url
):
    seen = serve(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{URL}/search')
    submit = page.get_by_test_id('text-search-submit')
    expect(submit).to_be_disabled(timeout=ACTION_TIMEOUT_MS)
    # the page's own match kinds; the top bar's Library | Workspace switch is a radio group too
    expect(page.get_by_role('main').get_by_role('radio')).to_have_text(
        ['Exact', 'Close', 'Part of the text']
    )
    shot(page, 'identity-text-search-empty', widths=(1440, 430))
    page.set_viewport_size({'width': 1440, 'height': 900})

    search(page, ' AB01 ')
    expect(page.get_by_test_id('photo-tile')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    assert seen.crops[-1]['region_text'] == ['AB01']
    assert seen.crops[-1]['region_text_match'] == ['exact']
    assert 'AB01' not in page.url
    shot(page, 'identity-text-search-results', widths=(1440, 430))
    page.set_viewport_size({'width': 1440, 'height': 900})

    search(page, 'AB01', 'Part of the text')
    expect(page.get_by_test_id('photo-tile')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    assert seen.crops[-1]['region_text_match'] == ['fragment']


def test_no_match_says_the_servers_reason(stub, page, app_url):
    serve(stub)
    page.goto(f'{app_url}{URL}/search')
    search(page, 'NOTHING')
    expect(page.get_by_text('No photo has a box with that text.')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('photo-tile')).to_have_count(0)
    shot(page, 'identity-text-search-none', widths=(1440, 430))


def test_a_refused_search_shows_the_served_sentence_and_retries(stub, page, app_url):
    serve(stub)
    answers: list[int] = []

    def crops(_request, _m):
        answers.append(1)
        if len(answers) == 1:
            return 422, {
                'detail': 'Close and part-of-the-text searches need at least 3 characters.'
            }
        return {'total': 0, 'next_cursor': None, 'limit': 60, 'crops': []}

    stub.on('GET', r'/crops(\?|$)', crops)
    page.goto(f'{app_url}{URL}/search')
    search(page, 'AB', 'Close')
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        'Close and part-of-the-text searches need at least 3 characters.',
        timeout=ACTION_TIMEOUT_MS,
    )
    page.get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('error-state')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
