"""Plate text: the groups, the photos of one text, and the privacy mode (workspace project).

  1. `test_groups_open_one_group_and_back` -- the cards, each opening its photos by the box that
     stands for the group (the text is never in the address), and the way back.
  2. `test_off_mode_says_nothing_is_stored_on_every_tab` -- no reading, no request for photos.
  3. `test_the_privacy_mode_saves_against_the_revision_and_shows_a_refusal` -- the served modes,
     the PUT body, the served sentence of a stale revision and of a mode above the ceiling.
  4. `test_a_failed_groups_read_says_why_and_retries`, `test_every_tab_fits_a_430px_phone`.

Responses are built from the generated library wire models (`fixtures.wire.plate_text_*`).
Screenshots go to `$OP_E2E_SHOT_DIR` when it is set. The routes are pending in the endpoint
catalog until the backend lands them, so these tests are the only check of the pages' calls.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fixtures.wire import (
    make_item,
    plate_text_group,
    plate_text_groups,
    plate_text_off,
    privacy_settings,
)
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect


PHOTO = (
    Path(__file__).resolve().parents[1] / 'fixtures' / 'ingest' / 'batch1' / 'a.jpg'
).read_bytes()
URL = '/p/default/plate_text'
READING = 'AB0112XYZ987'
OTHER_READING = 'ZX9988QWE123'


def groups_page():
    return plate_text_groups(
        [
            plate_text_group(READING, 14, 'crop-a'),
            plate_text_group(OTHER_READING, 3, 'crop-d'),
        ]
    )


def photo(crop_id: str):
    return make_item(
        crop_id=crop_id,
        image_id=f'img-{crop_id}',
        class_id=1,
        class_name='widget',
        thumbnail_url=f'/curation/crops/{crop_id}/thumbnail',
    )


def photos_page(*crop_ids: str, **over):
    return {
        'total': len(crop_ids),
        'next_cursor': None,
        'limit': 60,
        'crops': [photo(c) for c in crop_ids],
        **over,
    }


class Seen:
    """What the page asked the stub for, in order."""

    def __init__(self) -> None:
        self.crops: list[dict[str, list[str]]] = []
        self.puts: list[dict] = []
        self.policy = privacy_settings()


def serve(stub, *, policy=None, groups=None, photos=None) -> Seen:
    """The classes the shell reads, the privacy settings, the groups and the crops list of a group or a search."""
    seen = Seen()
    if policy is not None:
        seen.policy = policy
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/privacy$', lambda _r, _m: seen.policy)

    def put_policy(request, _m):
        body = request.post_data_json or {}
        seen.puts.append(body)
        if body['expected_revision'] != seen.policy['revision']:
            return 409, {
                'detail': {
                    'error': 'revision_conflict',
                    'message': 'Someone else changed this setting.',
                }
            }
        if body['plate_mode'] == 'raw' and seen.policy['ceiling'] == 'off':
            return 422, {
                'detail': {
                    'error': 'plate_text_mode_above_ceiling',
                    'message': 'The deployment ceiling is off; the mode cannot be raw.',
                }
            }
        seen.policy = privacy_settings(
            plate_mode=body['plate_mode'],
            effective_mode=body['plate_mode'],
            raw_retention_days=body['raw_retention_days'],
            faces=body['faces'],
            plates=body['plates'],
            revision=seen.policy['revision'] + 1,
        )
        return seen.policy

    stub.on('PUT', r'/privacy$', put_policy)
    stub.on('GET', r'/plate_text/groups(\?|$)', groups if groups is not None else groups_page())

    def crops(request, _m):
        query = parse_qs(urlparse(request.url).query)
        seen.crops.append(query)
        if photos is not None:
            return photos(query)
        if query.get('same_text_as') == ['crop-a:b2']:
            return photos_page('crop-a', 'crop-b', 'crop-c')
        if query.get('region_text') == ['AB01']:
            return photos_page('crop-a', 'crop-b')
        return photos_page(empty_message='No photo has a box with that text.')

    stub.on('GET', r'/crops(\?|$)', crops)
    stub.on('GET', r'/crops/[^/]+/(region_)?thumbnail(\?|$)', (200, PHOTO, 'image/jpeg'))
    return seen


def test_groups_open_one_group_and_back(stub, page, app_url):
    seen = serve(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_role('heading', name='Plate text')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    cards = page.get_by_test_id('group-card')
    expect(cards).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('groups-total')).to_have_text('2 groups, in text order')
    expect(cards.first).to_contain_text(READING)
    expect(cards.first).to_contain_text('14 photos')
    shot(page, 'plate-text-groups', widths=(1440, 430))
    page.set_viewport_size({'width': 1440, 'height': 900})

    cards.first.click()
    page.wait_for_url('**/plate_text/group?same_text_as=crop-a%3Ab2', timeout=ACTION_TIMEOUT_MS)
    assert READING not in page.url
    expect(page.get_by_test_id('photo-tile')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('photos-total')).to_have_text('3 photos')
    assert seen.crops[-1]['same_text_as'] == ['crop-a:b2']
    expect(page.locator('[data-tab="groups"]')).to_have_attribute('aria-current', 'page')
    shot(page, 'plate-text-group-photos', widths=(1440, 430))
    page.set_viewport_size({'width': 1440, 'height': 900})

    page.get_by_test_id('group-back').click()
    expect(page.get_by_test_id('group-card')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)


def test_a_photo_tile_opens_the_item_in_the_workspace(stub, page, app_url):
    serve(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{URL}/group?same_text_as=crop-a%3Ab2')
    tile = page.get_by_test_id('photo-tile').first
    expect(tile).to_have_attribute(
        'href', '/p/default/workspace?view=gallery&focus=item%3Acrop-a', timeout=ACTION_TIMEOUT_MS
    )


def test_a_group_page_without_a_group_says_to_open_one(stub, page, app_url):
    seen = serve(stub)
    page.goto(f'{app_url}{URL}/group')
    expect(page.get_by_text('No group chosen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert seen.crops == []


def test_off_mode_says_nothing_is_stored_on_every_tab(stub, page, app_url):
    seen = serve(
        stub,
        policy=plate_text_off(),
        groups=plate_text_groups([], effective_mode='off'),
    )
    page.set_viewport_size({'width': 1440, 'height': 900})
    for path in ('', '/search', '/group?same_text_as=crop-a%3Ab2'):
        page.goto(f'{app_url}{URL}{path}')
        expect(page.get_by_text('Plate text is not stored')).to_be_visible(
            timeout=ACTION_TIMEOUT_MS
        )
        expect(page.get_by_test_id('group-card')).to_have_count(0)
        expect(page.get_by_test_id('photo-tile')).to_have_count(0)
    shot(page, 'plate-text-off', widths=(1440, 430))
    assert seen.crops == []
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.get_by_test_id('plate-text-open-privacy').click()
    page.wait_for_url('**/plate_text/privacy', timeout=ACTION_TIMEOUT_MS)


def test_the_privacy_mode_saves_against_the_revision_and_shows_a_refusal(stub, page, app_url):
    seen = serve(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{URL}/privacy')
    # the page's own modes; the top bar's Library | Workspace switch is a radio group too
    modes = page.get_by_test_id('privacy-mode').get_by_role('radio')
    expect(modes).to_have_text(['Do not keep text', 'Keep the text'], timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('privacy-effective')).to_have_text('Keep the text')
    expect(page.get_by_test_id('privacy-retention')).to_have_value('90')
    # Shares and exports are offered only while the server covers what leaves the account
    # (`outbound_covers`, read only; parked in 207368b1ab).
    for subject in ('faces', 'plates'):
        expect(page.get_by_test_id(f'privacy-{subject}-in_app').get_by_role('radio')).to_have_text(
            ['Show', 'Blur', 'Hide']
        )
        for surface in ('shares', 'exports'):
            expect(page.get_by_test_id(f'privacy-{subject}-{surface}')).to_have_count(0)
    shot(page, 'plate-text-privacy', widths=(1440, 430))
    page.set_viewport_size({'width': 1440, 'height': 900})

    page.get_by_test_id('privacy-mode').get_by_role('radio', name='Do not keep text').click()
    page.get_by_test_id('privacy-plates-in_app').get_by_role('radio', name='Blur').click()
    page.get_by_role('button', name='Save').click()
    expect(page.get_by_test_id('privacy-effective')).to_have_text('Do not keep text')
    assert seen.puts == [
        {
            'plate_mode': 'off',
            'raw_retention_days': 90,
            'faces': seen.policy['faces'],
            'plates': {**seen.policy['plates'], 'in_app': 'blur'},
            'expected_revision': 3,
        }
    ]
    expect(page.get_by_test_id('privacy-retention')).to_have_count(0)

    seen.policy = {**seen.policy, 'revision': 9}
    page.get_by_test_id('privacy-mode').get_by_role('radio', name='Keep the text').click()
    page.get_by_role('button', name='Save').click()
    error = page.get_by_test_id('privacy-error')
    expect(error).to_contain_text('Someone else changed this setting.')
    page.get_by_role('button', name='Reload the settings').click()
    expect(page.get_by_test_id('privacy-error')).to_have_count(0)


def test_shares_and_exports_are_offered_when_the_server_covers_what_leaves(stub, page, app_url):
    serve(stub, policy=privacy_settings(outbound_covers=True))
    page.goto(f'{app_url}{URL}/privacy')
    for subject in ('faces', 'plates'):
        for surface in ('in_app', 'shares', 'exports'):
            expect(
                page.get_by_test_id(f'privacy-{subject}-{surface}').get_by_role('radio')
            ).to_have_text(['Show', 'Blur', 'Hide'], timeout=ACTION_TIMEOUT_MS)


def test_a_mode_above_the_ceiling_cannot_be_picked(stub, page, app_url):
    serve(
        stub,
        policy=privacy_settings(plate_mode='off', ceiling='off', effective_mode='off'),
    )
    page.goto(f'{app_url}{URL}/privacy')
    raw = page.get_by_test_id('privacy-mode').get_by_role('radio', name='Keep the text')
    expect(raw).to_be_disabled(timeout=ACTION_TIMEOUT_MS)
    expect(raw).to_have_attribute('title', 'This installation allows at most: Do not keep text')
    expect(page.get_by_test_id('privacy-ceiling').locator('dd')).to_have_text('Do not keep text')


def test_a_failed_groups_read_says_why_and_retries(stub, page, app_url):
    serve(stub)
    attempts: list[int] = []

    def groups(_request, _m):
        attempts.append(1)
        if len(attempts) < 2:
            return 422, {'detail': 'The groups could not be read just now.'}
        return groups_page()

    stub.on('GET', r'/plate_text/groups(\?|$)', groups)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        'The groups could not be read just now.', timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('group-card')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)


def test_every_tab_fits_a_430px_phone(stub, page, app_url):
    serve(stub)
    page.set_viewport_size({'width': 430, 'height': 900})
    for path in ('', '/search', '/privacy', '/group?same_text_as=crop-a%3Ab2'):
        page.goto(f'{app_url}{URL}{path}')
        # The privacy tab's section carries the same name as the page, so name the page title.
        expect(page.get_by_role('heading', name='Plate text', level=1)).to_be_visible(
            timeout=ACTION_TIMEOUT_MS
        )
        page.wait_for_timeout(200)
        overflow = page.evaluate(
            'Math.max(...[...document.querySelectorAll("*")].map(e => e.scrollWidth - e.clientWidth))'
        )
        sideways = page.evaluate('document.documentElement.scrollWidth - window.innerWidth')
        assert sideways <= 0, (path, sideways, overflow)
