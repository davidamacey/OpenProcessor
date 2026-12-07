"""Review view and top-nav fixes from the visual audit.

- R1: the slot-bound region class (most validated) topped the `/` picker
  and was the first quick-assign chip, so `/` + Enter labeled an item as
  a region.
- R2: at 800px the Confirm/Skip/Discard row sat below the fold.
- Narrow nav: at 800px the primary nav scrolled with no hint that links
  sat off-screen.
- R3: an empty queue said only "Queue empty.".
"""

from __future__ import annotations

import copy
import re
import struct
import zlib

from fixtures.wire import (
    REGION_CLASS,
    REGION_TAB_LABEL,
    REGION_TAB_URL_ID,
    make_box,
    make_item,
    review_tab,
    review_tabs,
)
from harness.constants import ACTION_TIMEOUT_MS, review_url
from harness.waits import wait_for_paint
from test_dataset_import import FORMATS


CLASSES = [
    {
        'class_id': 80,
        'class_name': REGION_CLASS,
        'kind': 'region',
        'group': 'special',
        'hotkey_letter': None,
        'sample_count': 5614,
        'validated_count': 163,
        'deprecated': False,
    },
    {
        'class_id': 1,
        'class_name': 'miata',
        'kind': 'item',
        'group': 'cars',
        'hotkey_letter': None,
        'sample_count': 35,
        'validated_count': 35,
        'deprecated': False,
    },
    {
        'class_id': 2,
        'class_name': 'touringbike',
        'kind': 'item',
        'group': 'bikes',
        'hotkey_letter': None,
        'sample_count': 3,
        'validated_count': 0,
        'deprecated': False,
    },
    {
        'class_id': 3,
        'class_name': 'zz_old',
        'kind': 'item',
        'group': 'cars',
        'hotkey_letter': None,
        'sample_count': 0,
        'validated_count': 0,
        'deprecated': True,
    },
]

TABS = review_tabs(
    review_tab('regions', REGION_TAB_LABEL),
    review_tab(
        'disagreements',
        'Disagreements',
        description='High active-learning probe entropy',
    ),
    review_tab('new_class_proposals', 'New class proposals', count=7),
)


def review_item(i: int, **over) -> dict:
    item = make_item(
        crop_id=f'crop-{i}',
        image_id=f'img-{i}',
        class_id=None,
        class_name=None,
        proposed_class_id=2,
        proposed_class_name='touringbike',
        label_validated=False,
        class_validated=False,
        label_source='vlm',
        thumbnail_url=f'/curation/crops/crop-{i}/thumbnail',
        **over,
    )
    item['reason'] = 'needs human review'
    return item


def _png(width: int, height: int) -> bytes:
    """A solid grey PNG — real pixel dimensions, so the source/crop panels
    lay out the way they do with a live image (the default stub image is
    1x1, which hides every "pushed below the fold" layout bug)."""
    row = b'\x00' + b'\x80\x80\x80' * width
    raw = zlib.compress(row * height)

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))

    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', raw) + chunk(b'IEND', b'')


def _stub_review(
    stub,
    *,
    empty_uncertainty: bool = False,
    empty_reason: str | None = None,
    empty_state: dict | None = None,
    sort_options: list[dict] | None = None,
    sort_applied: str = 'atypicality',
) -> None:
    source_png = _png(640, 427)
    crop_png = _png(300, 140)
    stub.on('GET', r'thumbnail(/|$|\?)', (200, crop_png, 'image/png'))
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    # The review source panel's image (server-burned bbox overlay).
    stub.on('GET', r'/images/[^/]+/file$', (200, source_png, 'image/png'))

    def review_handler(request, _match):
        if empty_uncertainty and '/review/disagreements' in request.url:
            body = {
                'items': [],
                'total': 0,
                'next_cursor': None,
                'limit': 30,
                'sort_applied': sort_applied,
                'sort_fallback_reason': "no item has 'probe_pred_entropy' yet",
            }
            if sort_options is not None:
                body['sort_options'] = sort_options
            if empty_reason is not None:
                body['empty_reason'] = empty_reason
            return (200, body)
        items = [review_item(i) for i in range(3)]
        return (200, {'items': items, 'total': 3, 'next_cursor': None, 'limit': 30})

    stub.on('GET', r'/review/(?!tabs)', review_handler)
    tabs = dict(TABS)
    if empty_state is not None:
        tabs = {**TABS, 'empty_state': empty_state}
    stub.on('GET', r'/review/tabs(\?|$)', tabs)


def test_picker_and_quick_assign_never_offer_the_region_class(stub, page, app_url):
    """R1: item-class targets only, the item's own proposal ranked first."""
    _stub_review(stub)
    page.set_viewport_size({'width': 1600, 'height': 1000})
    page.goto(review_url(app_url, 'to_label'))
    page.get_by_test_id('queue-counter').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('button', name='Confirm', exact=True).wait_for(timeout=ACTION_TIMEOUT_MS)

    quick = page.locator('button[title^="Assign "]')
    quick.first.wait_for(timeout=10000)
    names = [t.strip() for t in quick.all_inner_texts()]
    assert REGION_CLASS not in names, names
    assert names[0] == 'touringbike', names  # the item's own proposal, first

    page.keyboard.press('/')
    search = page.get_by_placeholder('Search all 2 classes…')
    search.wait_for(timeout=5000)
    rows = page.get_by_role('dialog', name='Search classes').locator('li button')
    row_names = [' '.join(r.split()) for r in rows.all_inner_texts()]
    assert all(REGION_CLASS not in r for r in row_names), row_names
    assert 'touringbike' in row_names[0], row_names


def test_narrow_review_nav_shows_every_link_and_the_actions_stay_on_screen(stub, page, app_url):
    """R2 + narrow nav: no link sits behind a scroll, the page never overflows, and the
    actions stay on screen."""
    _stub_review(stub)
    page.set_viewport_size({'width': 800, 'height': 1000})
    page.goto(review_url(app_url, REGION_TAB_URL_ID))
    page.get_by_test_id('queue-counter').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)

    # The primary nav wraps: every link is on screen, none behind a scroll.
    vw = page.evaluate('window.innerWidth')
    for link in page.get_by_test_id('primary-nav').get_by_role('link').all():
        lbox = link.bounding_box()
        assert lbox and lbox['x'] >= 0 and lbox['x'] + lbox['width'] <= vw + 1, lbox

    overflow = page.evaluate('document.documentElement.scrollWidth - window.innerWidth')
    assert overflow <= 1, overflow

    # Action row within the viewport without scrolling.
    page.goto(review_url(app_url, 'to_label'))
    confirm = page.get_by_role('button', name='Confirm', exact=True)
    confirm.wait_for(timeout=ACTION_TIMEOUT_MS)
    cbox = confirm.bounding_box()
    assert cbox and cbox['y'] + cbox['height'] <= 1000, cbox


def test_empty_queue_explains_itself(stub, page, app_url):
    """R3: an empty queue gives the served description + fallback reason."""
    _stub_review(stub, empty_uncertainty=True)
    page.set_viewport_size({'width': 1600, 'height': 1000})
    page.goto(review_url(app_url, 'disagreements'))
    empty = page.get_by_test_id('queue-empty')
    empty.wait_for(timeout=ACTION_TIMEOUT_MS)
    # The panel mounts before the served tab description arrives; wait for it.
    empty.get_by_text('High active-learning probe entropy').wait_for(timeout=ACTION_TIMEOUT_MS)
    text = empty.inner_text()
    assert 'The Disagreements queue is empty.' in text, text
    assert 'High active-learning probe entropy' in text, text
    assert "no item has 'probe_pred_entropy' yet" in text, text
    assert 'Queue empty.' not in text


def test_an_empty_queue_shows_its_served_sort_and_leaves_no_item_open(stub, page, app_url):
    """Moving from a queue with items to an empty one: the Sort select shows the sort the server
    applied (a fallback order is among the served options) and the details panel does not keep
    the item of the queue before."""
    fallback = 'detector_disagreement_default'
    _stub_review(
        stub,
        empty_uncertainty=True,
        sort_applied=fallback,
        sort_options=[
            {
                'id': 'disagreement_entropy_asc',
                'label': 'Model disagreement (most confident first)',
            },
            {'id': fallback, 'label': 'Least VLM confidence first, then detector confidence'},
        ],
    )
    page.set_viewport_size({'width': 1600, 'height': 1000})
    page.goto(review_url(app_url, 'to_label'))
    page.get_by_role('button', name='Confirm', exact=True).wait_for(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_url(re.compile(r'focus=item'), timeout=ACTION_TIMEOUT_MS)

    page.get_by_test_id('queue-disagreements').click()
    page.get_by_test_id('queue-empty').wait_for(timeout=ACTION_TIMEOUT_MS)

    assert page.get_by_test_id('review-sort').input_value() == fallback
    page.wait_for_function(
        '() => !new URL(location.href).searchParams.has("focus")', timeout=ACTION_TIMEOUT_MS
    )


def test_the_sort_fallback_reason_keeps_a_readable_width_at_430(stub, page, app_url):
    """At 430 px the Sort select took the whole row and squeezed the served fallback reason into a
    one-character column at the right edge: the reason now wraps under the select."""
    _stub_review(
        stub,
        empty_uncertainty=True,
        sort_options=[
            {
                'id': 'detector_disagreement_default',
                'label': 'Least VLM confidence first, then detector confidence',
            },
        ],
        sort_applied='detector_disagreement_default',
    )
    page.set_viewport_size({'width': 430, 'height': 900})
    page.goto(review_url(app_url, 'disagreements'))
    reason = page.get_by_test_id('sort-fallback')
    reason.wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)
    box = reason.bounding_box()
    select = page.get_by_test_id('review-sort').bounding_box()
    assert box and select, (box, select)
    assert box['width'] >= 200, box
    assert box['x'] >= 0 and box['x'] + box['width'] <= 430, box
    assert box['y'] >= select['y'] + select['height'] - 1, (box, select)  # under the select


def test_empty_queue_shows_served_empty_reason_and_links_to_the_probe_control(stub, page, app_url):
    """#36 item 9: GET {API_PREFIX}/review/{tab} serves empty_reason directly
    when total == 0, and /review/tabs serves a top-level empty_state saying
    whether a probe has ever run. The empty message must show the served
    reason (over the raw sort-fallback string) and link to /train when
    empty_state says no probe predictions exist at all."""
    _stub_review(
        stub,
        empty_uncertainty=True,
        empty_reason='no probe predictions — run a probe',
        empty_state={'has_probe_predictions': False, 'has_item_scores': True},
    )
    page.set_viewport_size({'width': 1600, 'height': 1000})
    page.goto(review_url(app_url, 'disagreements'))
    empty = page.get_by_test_id('queue-empty')
    empty.wait_for(timeout=ACTION_TIMEOUT_MS)
    # The panel mounts before the served reason arrives; wait for it.
    empty.get_by_text('no probe predictions — run a probe').wait_for(timeout=ACTION_TIMEOUT_MS)
    text = empty.inner_text()
    assert 'no probe predictions — run a probe' in text, text
    assert "no item has 'probe_pred_entropy' yet" not in text, text

    link = empty.get_by_role('link', name='Run a probe on /train')
    link.wait_for(timeout=5000)
    assert link.get_attribute('href') == '/p/default/train'


_EMBED_REQUEST = {
    'targets': {'filter': {'embedding_state': ['not_selected', 'failed']}},
    'scopes': ['embed'],
    'embed': {'only_missing': True},
    'dry_run': True,
}


def test_empty_queue_offers_embed_them_only_when_served_and_relevant(stub, page, app_url):
    """v0.4.0: an empty queue whose served reason says items have no vector
    offers the served `suggested_reprocess` as "Embed them"; the same
    empty_state with an unrelated reason offers nothing."""
    _stub_review(
        stub,
        empty_uncertainty=True,
        empty_reason='12 items have no embedding, so this queue skips them: embed them',
        empty_state={
            'has_probe_predictions': True,
            'has_item_scores': True,
            'has_unembedded_items': True,
            'suggested_reprocess': _EMBED_REQUEST,
        },
    )
    # Reprocess is present only while the deployment serves the import/reprocess vocabulary.
    stub.on('GET', r'/datasets/formats(\?|$)', copy.deepcopy(FORMATS))
    page.set_viewport_size({'width': 1600, 'height': 1000})
    page.goto(review_url(app_url, 'disagreements'))
    empty = page.get_by_test_id('queue-empty')
    empty.wait_for(timeout=ACTION_TIMEOUT_MS)
    empty.get_by_role('button', name='Embed them').wait_for(timeout=ACTION_TIMEOUT_MS)


def test_empty_queue_hides_embed_them_for_an_unrelated_reason(stub, page, app_url):
    _stub_review(
        stub,
        empty_uncertainty=True,
        empty_reason='no probe predictions — run a probe',
        empty_state={
            'has_probe_predictions': False,
            'has_item_scores': True,
            'has_unembedded_items': True,
            'suggested_reprocess': _EMBED_REQUEST,
        },
    )
    page.goto(review_url(app_url, 'disagreements'))
    empty = page.get_by_test_id('queue-empty')
    empty.wait_for(timeout=ACTION_TIMEOUT_MS)
    empty.get_by_role('link', name='Run a probe on /train').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert empty.get_by_role('button', name='Embed them').count() == 0


_CANDIDATE_BBOX = [0.15, 0.25, 0.55, 0.75]

STATUSES = {
    'statuses': [
        {
            'value': 'detected',
            'label': 'detected (region visible)',
            'role': 'positive',
            'terminal': True,
            'human_writable': True,
            'clears_box': False,
            'wants_reason': False,
        },
        {
            'value': 'verify_rejected',
            'label': 'rejected (bad detection)',
            'role': 'rejected',
            'terminal': True,
            'human_writable': True,
            'clears_box': False,
            'wants_reason': True,
        },
    ],
    'confirm_status': 'detected',
    'reject_status': 'verify_rejected',
    'false_positive_status': None,
}

VOCABULARY = {
    'detectors': [],
    'region_sources': [],
    'chain_actors': [],
    'text_choices': [],
    'text_rules': None,
    'rejection_reasons': [
        {
            'id': 'verifier_no_verdict',
            'label': 'Verifier gave no verdict — needs human review',
            'kind': 'needs_human',
            'match': 'exact',
            'label_template': None,
        }
    ],
}


def test_region_panel_shows_served_rejection_label_and_neutral_text_placeholder(
    stub, page, app_url
):
    """R6: a served machine rejection reason used to sit raw in an editable
    box ("verifier_no_verdict"). R9: the empty region-text field's
    placeholder looked exactly like a reading ("ABC123")."""
    _stub_review(stub)
    stub.on('GET', r'/regions/statuses(\?|$)', STATUSES)
    stub.on('GET', r'/regions/vocabulary(\?|$)', VOCABULARY)
    item = make_item(
        crop_id='crop-r1',
        image_id='img-r1',
        class_id=1,
        class_name='miata',
        thumbnail_url='/curation/crops/crop-r1/thumbnail',
        region_status='verify_rejected',
        region_boxes=[
            make_box(
                'b1',
                state='rejected',
                bbox_norm=_CANDIDATE_BBOX,
                bbox_in_parent=_CANDIDATE_BBOX,
                score=0.42,
                rejection_reason='verifier_no_verdict',
                text=None,
            )
        ],
        region_count=1,
        region_rejected_count=1,
    )
    item['reason'] = 'needs human review'
    stub.on(
        'GET',
        r'/review/regions(\?|$)',
        {'items': [item], 'total': 1, 'next_cursor': None, 'limit': 30},
    )
    page.set_viewport_size({'width': 1600, 'height': 1000})
    page.goto(review_url(app_url, REGION_TAB_URL_ID))
    # the reason lives on the rejected box and renders as its served
    # label in the Reason row, not as a raw id in an editable input.
    served = page.get_by_text('Verifier gave no verdict').first
    served.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert served.inner_text().startswith('Verifier gave no verdict'), served.inner_text()
    values = page.locator('input').evaluate_all('els => els.map(e => e.value)')
    assert 'verifier_no_verdict' not in values, values

    placeholders = page.locator('input[placeholder]').evaluate_all(
        'els => els.map(e => e.placeholder)'
    )
    assert 'type the text…' in placeholders, placeholders
    assert 'ABC123' not in placeholders, placeholders
