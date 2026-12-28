"""K2 (configurable keyboard shortcuts plan):
the served keymap applies to real keypresses end to end.

  1. `test_keymap_absent_when_404` — the default stub (harness/stub.py's
     shared `GET {prefix}/keymap` 404) means `/settings` shows no
     "Keyboard shortcuts" section, and the default key (`d`) still
     discards on `/review`.
  2. `test_keymap_rebind_persists_and_applies_live` — a served keymap
     document is rebound on `/settings` (Discard: d -> x), saved through
     a real validate+PUT round trip with the exact request bodies
     asserted, then on `/review` pressing `x` discards the current item
     and `d` does nothing.
  3. `test_keymap_per_context_override` (K2b, plan §0 decision 4 + §5.4):
     detaching `cluster.discard` from the `discard` group on `/settings`
     — leaving `review.queue.discard` at its default `d` — writes only
     `cluster.discard` in the PUT body, then `/review` still discards on
     `d` while `/clusters/[id]` discards on the new key and ignores `d`.
"""

from __future__ import annotations

import copy
import json

from fixtures.contract import cluster_card, cluster_list, item_cluster
from fixtures.wire import make_item
from harness.constants import ACTION_TIMEOUT_MS, review_url
from harness.waits import wait_for_paint
from playwright.sync_api import expect


CLASSES = [
    {
        'class_id': 1,
        'class_name': 'widget',
        'kind': 'item',
        'group': None,
        'hotkey_letter': None,
        'sample_count': 10,
        'validated_count': 5,
        'deprecated': False,
    },
]

METHODS = {'strategies': [], 'flags': {}}


def review_item(i: int) -> dict:
    item = make_item(
        crop_id=f'crop-{i}',
        image_id=f'img-{i}',
        class_id=1,
        class_name='widget',
        proposed_class_id=1,
        proposed_class_name='widget',
        label_validated=False,
        class_validated=False,
        label_source='model_suggestion',
        thumbnail_url=f'/curation/crops/crop-{i}/thumbnail',
    )
    item['reason'] = 'uncertainty'
    return item


def _base_keymap_actions() -> list[dict]:
    """A minimal-but-real subset of the served action list (plan §4.2) —
    just enough for `/settings`'s editor and `/review`'s discard/skip to
    round-trip; a real backend serves all 46."""
    return [
        {
            'id': 'global.shortcuts_overlay',
            'context': 'global',
            'group': None,
            'label': 'Toggle this panel',
            'description': '',
            'default': ['~', '`', 'shift+~'],
            'keys': ['~', '`', 'shift+~'],
            'modifiable': True,
            'available': True,
        },
        {
            'id': 'global.close_overlay',
            'context': 'global',
            'group': 'cancel',
            'label': 'Close this panel / cancel',
            'description': '',
            'default': ['escape'],
            'keys': ['escape'],
            'modifiable': False,
            'available': True,
            'locked_keys': ['escape'],
        },
        {
            'id': 'review.skip',
            'context': 'review',
            'group': 'skip',
            'label': 'Skip',
            'description': '',
            'default': ['n'],
            'keys': ['n'],
            'modifiable': True,
            'available': True,
        },
        {
            'id': 'review.undo',
            'context': 'review',
            'group': 'undo',
            'label': 'Undo last',
            'description': '',
            'default': ['z'],
            'keys': ['z'],
            'modifiable': True,
            'available': True,
        },
        {
            'id': 'review.queue.confirm',
            'context': 'review.queue',
            'group': 'confirm',
            'label': 'Confirm proposed & advance (or search classes if blank)',
            'description': '',
            'default': ['enter'],
            'keys': ['enter'],
            'modifiable': True,
            'available': True,
            'locked_keys': ['enter'],
        },
        {
            'id': 'review.queue.discard',
            'context': 'review.queue',
            'group': 'discard',
            'label': 'Discard',
            'description': '',
            'default': ['d'],
            'keys': ['d'],
            'modifiable': True,
            'available': True,
        },
        {
            'id': 'review.queue.class_picker',
            'context': 'review.queue',
            'group': None,
            'label': 'Search all classes…',
            'description': '',
            'default': ['/'],
            'keys': ['/'],
            'modifiable': True,
            'available': True,
        },
        {
            'id': 'review.queue.prev',
            'context': 'review.queue',
            'group': 'prev',
            'label': 'Previous item',
            'description': '',
            'default': ['arrowleft'],
            'keys': ['arrowleft'],
            'modifiable': True,
            'available': True,
            'locked_keys': ['arrowleft'],
        },
        {
            'id': 'review.queue.next',
            'context': 'review.queue',
            'group': 'next',
            'label': 'Next item',
            'description': '',
            'default': ['arrowright'],
            'keys': ['arrowright'],
            'modifiable': True,
            'available': True,
            'locked_keys': ['arrowright'],
        },
        {
            'id': 'cluster.discard',
            'context': 'cluster',
            'group': 'discard',
            'label': 'Discard selected',
            'description': '',
            'default': ['d'],
            'keys': ['d'],
            'modifiable': True,
            'available': True,
        },
        {
            'id': 'cluster.confirm',
            'context': 'cluster',
            'group': 'confirm',
            'label': 'Confirm selected & advance',
            'description': '',
            'default': ['enter'],
            'keys': ['enter'],
            'modifiable': True,
            'available': True,
            'locked_keys': ['enter'],
        },
    ]


def served_keymap_doc(revision: int = 1) -> dict:
    return {
        'scope': 'project',
        'project': 'default',
        'revision': revision,
        'etag': f'keymap:{revision}',
        'is_default': True,
        'updated_at': None,
        'grammar': {
            'locked_keys': ['escape', 'enter', 'arrowleft', 'arrowright', 'arrowup', 'arrowdown'],
            'max_combos_per_action': 3,
        },
        'groups': [
            {'id': 'cancel', 'label': 'Cancel or close'},
            {'id': 'skip', 'label': 'Skip'},
            {'id': 'undo', 'label': 'Undo'},
            {'id': 'confirm', 'label': 'Confirm'},
            {'id': 'discard', 'label': 'Discard'},
            {'id': 'prev', 'label': 'Previous item'},
            {'id': 'next', 'label': 'Next item'},
        ],
        'contexts': [
            {
                'id': 'global',
                'label': 'Everywhere',
                'description': '',
                'includes': [],
                'class_hotkeys_live': True,
            },
            {
                'id': 'review',
                'label': 'Review (every tab)',
                'description': '',
                'includes': ['global'],
                'class_hotkeys_live': True,
            },
            {
                'id': 'review.queue',
                'label': 'Review queue',
                'description': '',
                'includes': ['review'],
                'class_hotkeys_live': True,
            },
            {
                'id': 'cluster',
                'label': 'Cluster',
                'description': '',
                'includes': ['global'],
                'class_hotkeys_live': True,
            },
        ],
        'actions': _base_keymap_actions(),
        'overrides': {},
        'reserved_hotkeys': ['d', 'n', 'z', '/'],
        'issues': [],
    }


def register_common(stub) -> None:
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/methods(\?|$)', METHODS)
    stub.on('GET', r'/scores/coverage(\?|$)', {'coverage': {}})
    stub.on('GET', r'/scores/status(\?|$)', {'status': 'idle'})


def test_keymap_absent_when_404(stub, page, app_url):
    register_common(stub)
    # The shared default stub (harness/stub.py) already serves a 404 for
    # `GET {prefix}/keymap` — no override needed to exercise that path.

    page.goto(f'{app_url}/p/default/settings', wait_until='domcontentloaded')
    page.wait_for_selector('[data-testid="sidebar-nav"]', timeout=ACTION_TIMEOUT_MS)
    # Real wait for the page to finish firing its on-mount requests
    # (including the 404'd GET /keymap this assertion depends on) instead
    # of an arbitrary settle sleep.
    page.wait_for_load_state('networkidle', timeout=ACTION_TIMEOUT_MS)
    # Keyboard shortcuts stays in the sidebar (a client preference); its page says the
    # backend does not serve the keymap.
    page.get_by_test_id('sidebar-nav').get_by_role('link', name='Keyboard shortcuts').click()
    expect(page.get_by_test_id('keymap-unavailable')).to_be_visible(timeout=ACTION_TIMEOUT_MS)

    dismiss_calls: list[str] = []

    def review_handler(_request, _match):
        return (200, {'items': [review_item(0)], 'total': 1, 'next_cursor': None, 'limit': 30})

    def dismiss_handler(request, match):
        dismiss_calls.append(match.string)
        return (200, review_item(0))

    stub.on('GET', r'/review/to_label(\?|$)', review_handler)
    stub.on(
        'POST',
        r'/crops/[^/]+/review_dismiss$',
        dismiss_handler,
    )

    page.goto(review_url(app_url, 'to_label'), wait_until='domcontentloaded')
    page.wait_for_selector('img', timeout=ACTION_TIMEOUT_MS)
    # The hint strip renders from the same registrations the key handler
    # uses, so once it shows the discard hint the key is live.
    page.wait_for_selector('text=discard', timeout=ACTION_TIMEOUT_MS)
    with page.expect_response(
        lambda r: r.request.method == 'POST' and '/review_dismiss' in r.url,
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.keyboard.press('d')
    assert len(dismiss_calls) == 1

    stub.assert_fail_closed()


def test_keymap_rebind_persists_and_applies_live(stub, page, app_url):
    register_common(stub)

    doc_holder = {'doc': served_keymap_doc(revision=1)}
    put_calls: list[dict] = []
    validate_calls: list[dict] = []

    def keymap_get(_request, _match):
        return (200, doc_holder['doc'])

    def keymap_validate(request, _match):
        body = json.loads(request.post_data or '{}')
        validate_calls.append(body)
        return (200, {'ok': True, 'errors': [], 'warnings': [], 'force_allowed': False})

    def keymap_put(request, _match):
        body = json.loads(request.post_data or '{}')
        put_calls.append(body)
        assert body['expected_revision'] == doc_holder['doc']['revision']
        new_doc = copy.deepcopy(doc_holder['doc'])
        new_doc['revision'] += 1
        new_doc['is_default'] = False
        overrides = body['overrides']
        for action in new_doc['actions']:
            if action['id'] in overrides:
                action['keys'] = overrides[action['id']]
        doc_holder['doc'] = new_doc
        return (200, new_doc)

    stub.on('GET', r'/keymap(\?|$)', keymap_get)
    stub.on('POST', r'/keymap/validate(\?|$)', keymap_validate)
    stub.on('PUT', r'/keymap(\?|$)', keymap_put)

    page.goto(f'{app_url}/p/default/settings/keyboard', wait_until='domcontentloaded')
    expect(page.get_by_role('heading', name='Keyboard shortcuts')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )

    # The groups start collapsed: open Discard, then use its own row: remove 'd', add 'x'.
    page.locator('[data-testid="group-discard"] > summary').click()
    discard_row = page.locator('[data-testid="group-discard"] tr').first
    discard_row.get_by_role('button', name='remove d').click()
    expect(discard_row.get_by_role('button', name='remove d')).to_have_count(
        0, timeout=ACTION_TIMEOUT_MS
    )
    discard_row.get_by_role('button', name='Change').click()
    page.wait_for_selector('[data-capture]', timeout=ACTION_TIMEOUT_MS)
    # The validate call is debounced (~350ms) — wait for the real request
    # instead of guessing a duration past the debounce.
    with page.expect_response(
        lambda r: r.request.method == 'POST' and '/keymap/validate' in r.url,
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.keyboard.press('x')

    assert any('review.queue.discard' in v.get('overrides', {}) for v in validate_calls)

    page.get_by_role('button', name='Save', exact=True).first.click()
    page.wait_for_selector('text=Save keyboard shortcuts?', timeout=ACTION_TIMEOUT_MS)
    with page.expect_response(
        lambda r: r.request.method == 'PUT' and r.url.endswith('/keymap'), timeout=ACTION_TIMEOUT_MS
    ):
        page.get_by_role('dialog').get_by_role('button', name='Save', exact=True).click()

    assert len(put_calls) == 1
    assert put_calls[0]['overrides']['review.queue.discard'] == ['x']
    assert put_calls[0]['expected_revision'] == 1

    # Now confirm the new key applies live on /review, and the old one
    # does nothing.
    dismiss_calls: list[str] = []

    def review_handler(_request, _match):
        return (200, {'items': [review_item(0)], 'total': 1, 'next_cursor': None, 'limit': 30})

    def dismiss_handler(request, match):
        dismiss_calls.append(match.string)
        return (200, review_item(0))

    stub.on('GET', r'/review/to_label(\?|$)', review_handler)
    stub.on('POST', r'/crops/[^/]+/review_dismiss$', dismiss_handler)

    page.goto(review_url(app_url, 'to_label'), wait_until='domcontentloaded')
    page.wait_for_selector('img', timeout=ACTION_TIMEOUT_MS)
    # The hint strip's own key glyph proves the rebound keymap has loaded
    # before either key is tested below.
    page.wait_for_selector("kbd:has-text('X')", timeout=ACTION_TIMEOUT_MS)

    page.keyboard.press('d')
    # 'd' is a no-op now; let its (non-)handling settle onto the DOM/event
    # loop via a real paint tick rather than an arbitrary sleep before
    # checking the negative.
    wait_for_paint(page)
    assert len(dismiss_calls) == 0, 'the old key must no longer discard'

    with page.expect_response(
        lambda r: r.request.method == 'POST' and '/review_dismiss' in r.url,
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.keyboard.press('x')
    assert len(dismiss_calls) == 1

    stub.assert_fail_closed()


CLUSTER_UID = 'cl-fixture-0001'
CLUSTER_LIST = cluster_list(cluster_card(CLUSTER_UID, size=3, dominant_class_name='widget'))


def cluster_crop(i: int) -> dict:
    return make_item(
        crop_id=f'ccrop-{i}',
        image_id=f'cimg-{i}',
        class_id=1,
        class_name='widget',
        cluster=item_cluster(CLUSTER_UID),
        label_validated=False,
        label_source='model_suggestion',
        thumbnail_url=f'/curation/crops/ccrop-{i}/thumbnail',
    )


def test_keymap_per_context_override(stub, page, app_url):
    """K2b: detach `cluster.discard` from the `discard` group on
    `/settings`, leaving `review.queue.discard` at its default `d`.
    Saving writes only `cluster.discard` in the PUT body; afterwards
    `/review` still discards on `d`, and `/clusters/[id]` discards on the
    new key and ignores `d`.
    """
    register_common(stub)

    doc_holder = {'doc': served_keymap_doc(revision=1)}
    put_calls: list[dict] = []

    def keymap_get(_request, _match):
        return (200, doc_holder['doc'])

    def keymap_validate(_request, _match):
        return (200, {'ok': True, 'errors': [], 'warnings': [], 'force_allowed': False})

    def keymap_put(request, _match):
        body = json.loads(request.post_data or '{}')
        put_calls.append(body)
        new_doc = copy.deepcopy(doc_holder['doc'])
        new_doc['revision'] += 1
        new_doc['is_default'] = False
        overrides = body['overrides']
        for action in new_doc['actions']:
            if action['id'] in overrides:
                action['keys'] = overrides[action['id']]
        doc_holder['doc'] = new_doc
        return (200, new_doc)

    stub.on('GET', r'/keymap(\?|$)', keymap_get)
    stub.on('POST', r'/keymap/validate(\?|$)', keymap_validate)
    stub.on('PUT', r'/keymap(\?|$)', keymap_put)

    page.goto(f'{app_url}/p/default/settings/keyboard', wait_until='domcontentloaded')
    expect(page.get_by_role('heading', name='Keyboard shortcuts')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )

    # The groups start collapsed: open the 'discard' verb group, then its
    # "Customize per page" disclosure, and rebind only the cluster.discard member row.
    group_details = page.locator('[data-testid="group-discard"]')
    group_details.locator('> summary').click()
    group_details.get_by_text('Customize per page').click()
    member_row = page.locator('[data-testid="member-cluster.discard"]')
    member_row.get_by_role('button', name='remove d').click()
    expect(member_row.get_by_role('button', name='remove d')).to_have_count(
        0, timeout=ACTION_TIMEOUT_MS
    )
    member_row.get_by_role('button', name='Change').click()
    page.wait_for_selector('[data-capture]', timeout=ACTION_TIMEOUT_MS)
    # The validate call is debounced (~350ms) — wait for the real request.
    with page.expect_response(
        lambda r: r.request.method == 'POST' and '/keymap/validate' in r.url,
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.keyboard.press('x')

    # The detached marker shows on the cluster row, not the review row.
    # The cluster marker proves the answer is drawn; only then does the review row's absence say anything.
    expect(page.locator('[data-testid="detached-cluster.discard"]')).to_have_count(
        1, timeout=ACTION_TIMEOUT_MS
    )
    expect(page.locator('[data-testid="detached-review.queue.discard"]')).to_have_count(0)

    page.get_by_role('button', name='Save', exact=True).first.click()
    page.wait_for_selector('text=Save keyboard shortcuts?', timeout=ACTION_TIMEOUT_MS)
    with page.expect_response(
        lambda r: r.request.method == 'PUT' and r.url.endswith('/keymap'), timeout=ACTION_TIMEOUT_MS
    ):
        page.get_by_role('dialog').get_by_role('button', name='Save', exact=True).click()

    assert len(put_calls) == 1
    assert put_calls[0]['overrides']['cluster.discard'] == ['x']
    assert 'review.queue.discard' not in put_calls[0]['overrides']

    # /review still discards on the group's default 'd'.
    dismiss_calls: list[str] = []

    def review_handler(_request, _match):
        return (200, {'items': [review_item(0)], 'total': 1, 'next_cursor': None, 'limit': 30})

    def dismiss_handler(request, match):
        dismiss_calls.append(match.string)
        return (200, review_item(0))

    stub.on('GET', r'/review/to_label(\?|$)', review_handler)
    stub.on('POST', r'/crops/[^/]+/review_dismiss$', dismiss_handler)

    page.goto(review_url(app_url, 'to_label'), wait_until='domcontentloaded')
    page.wait_for_selector('img', timeout=ACTION_TIMEOUT_MS)
    with page.expect_response(
        lambda r: r.request.method == 'POST' and '/review_dismiss' in r.url,
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.keyboard.press('d')
    assert len(dismiss_calls) == 1, "the untouched context must keep the group's default key"

    # /clusters/[id] discards on the new key ('x') and ignores 'd'.
    discard_calls: list[tuple[str, str]] = []

    def discard_handler(request, match):
        discard_calls.append((request.method, match.string))
        return (200, cluster_crop(1))

    stub.on('GET', r'/clusters(\?|$)', CLUSTER_LIST)
    stub.on(
        'GET',
        r'/crops(\?|$)',
        {
            'total': 3,
            'next_cursor': None,
            'limit': 60,
            'crops': [cluster_crop(i) for i in range(3)],
        },
    )
    stub.on('POST', r'/crops/([^/]+)/discard$', discard_handler)
    stub.on(
        'POST',
        r'/crops/discard_batch$',
        lambda req, m: (200, {'items': [], 'discarded': 0, 'conflicts': [], 'not_found': []}),
    )

    page.goto(
        f'{app_url}/p/default/workspace?view=clusters&scope=cluster:{CLUSTER_UID}',
        wait_until='domcontentloaded',
    )
    page.wait_for_selector('img', timeout=ACTION_TIMEOUT_MS)
    page.locator('img').nth(1).click()
    expect(page.get_by_text('1 selected').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)

    page.keyboard.press('d')
    # 'd' is a no-op in this detached context; let it settle via a real
    # paint tick, then prove the app is still live and listening with the
    # real key below rather than sleeping and hoping.
    wait_for_paint(page)
    assert len(discard_calls) == 0, "the detached context's old default key must no longer discard"

    with page.expect_response(
        lambda r: r.request.method == 'POST' and '/discard' in r.url, timeout=ACTION_TIMEOUT_MS
    ):
        page.keyboard.press('x')
    assert len(discard_calls) == 1

    stub.assert_fail_closed()
