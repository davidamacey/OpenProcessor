"""`GET {API_PREFIX}/review/tabs`
gains `filter_specs` — a self-describing enum filter per tab (e.g. the
region tab's `region_status`: all / detected only / verifier-rejected
candidates only). `/review`'s filter bar renders one generic `<select>`
per served spec (no tab/param-specific markup), and picking a value
forwards it as `?region_status=` on `GET {API_PREFIX}/review/regions` —
proves the real browser-rendered control actually drives the query, not
just that it renders (mirrors test_region_gallery_status_filter.py's pattern for
the /clusters region gallery's equivalent control).

Also covers the companion wording rule (backend live-check, 2026-09-24):
a slot-tab item's own `region_rejection_reason` is rendered through the
served `rejection_reasons` vocabulary, never the generic per-item
`reason` string (which always reads "verifier rejected this candidate
(...)" — wrong wording for a `needs_human` item like
`verifier_no_verdict`, which never received a verdict at all).
"""

from __future__ import annotations

import re

from fixtures.wire import REGION_CLASS, REGION_TAB_LABEL, REGION_TAB_URL_ID, make_item
from harness.constants import ACTION_TIMEOUT_MS, review_url
from harness.waits import expect_handled
from playwright.sync_api import expect


CLASSES = [
    {
        'class_id': 1,
        'class_name': REGION_CLASS,
        'kind': 'region',
        'group': 'widgets',
        'hotkey_letter': 'l',
        'sample_count': 40,
        'validated_count': 12,
        'deprecated': False,
    },
]

REVIEW_TABS = {
    'empty_state': {'has_probe_predictions': True, 'has_item_scores': True},
    'tabs': [
        {
            'id': 'regions',
            'label': REGION_TAB_LABEL,
            'description': '',
            'count': 0,
            'count_capped': False,
            'count_unknown': False,
            'available': True,
            'unavailable_reason': None,
            'filters': ['text', 'region_status'],
            'filter_defaults': {'region_status': 'all'},
            'filter_specs': [
                {
                    'param': 'region_status',
                    'kind': 'enum',
                    'label': 'Status',
                    'options': [
                        {'value': 'all', 'label': 'All (accepted + rejected candidates)'},
                        {'value': 'detected', 'label': 'Detected only'},
                        {
                            'value': 'verify_rejected',
                            'label': 'Verifier-rejected candidates only',
                        },
                    ],
                    'min': None,
                    'max': None,
                    'description': '',
                    'default': 'all',
                    'allows_unset': False,
                },
            ],
        },
    ],
}

# Labeled region_rejection_reason vocabulary.
REJECTION_REASONS = [
    {
        'id': 'region_visible_elsewhere',
        'label': 'Verifier: the box is wrong (region is elsewhere)',
        'kind': 'model_verdict',
        'match': 'exact',
        'label_template': None,
    },
    {
        'id': 'sanity_reject:',
        'label': 'Box failed the geometry check',
        'kind': 'automatic',
        'match': 'prefix',
        'label_template': 'Box failed the geometry check ({detail})',
    },
    {
        'id': 'verifier_no_verdict',
        'label': 'Verifier gave no verdict — needs human review',
        'kind': 'needs_human',
        'match': 'exact',
        'label_template': None,
    },
]

VOCABULARY = {
    'detectors': [
        {'id': 'sam3', 'label': 'SAM3', 'role': 'segmenter', 'filterable': True},
    ],
    'region_sources': [],
    'chain_actors': [],
    'text_choices': [],
    'text_rules': None,
    'rejection_reasons': REJECTION_REASONS,
}

_CANDIDATE_BBOX = [0.15, 0.25, 0.55, 0.75]


def needs_human_item() -> dict:
    # a rejected
    # box the verifier never actually judged — no separate "candidate"
    # shape, just a SlotBox with state: 'rejected' and its own
    # rejection_reason. The live backend fact this adoption is pinned
    # against (18 total under region_status=verify_rejected: 13
    # model_verdict + 5 verifier_no_verdict).
    item = make_item(
        crop_id='tag-needs-human-1',
        image_id='img-1',
        class_id=1,
        class_name=REGION_CLASS,
        thumbnail_url='/curation/crops/tag-needs-human-1/thumbnail',
        region_status='verify_rejected',
        region_verified=False,
        region_validated=False,
        region_auto_confirmed=False,
        region_boxes=[
            {
                'box_id': 'b1',
                'state': 'rejected',
                'bbox_norm': _CANDIDATE_BBOX,
                'bbox_in_parent': _CANDIDATE_BBOX,
                'score': 0.42,
                'detector': 'sam3',
                'detector_version': '3.0.0',
                'source': 'segmenter',
                'bbox_correct': None,
                'confidence': None,
                'rejection_reason': 'verifier_no_verdict',
                'text': None,
                'text_raw': None,
                'text_confidence': None,
                'text_source': None,
                'text_frame': None,
                'text_conf_char_min': None,
                'text_reader': None,
                'text_reader_version': None,
                'text_vlm': None,
                'text_ocr': None,
                'text_disagreement': None,
                'text_choice': None,
                'text_vlm_invalid': None,
                'cluster_partition_id': None,
                'cluster_uid': None,
                'cluster_score': None,
                'cluster_margin': None,
                'cluster_assigned_by': None,
                'detected_at': '2026-05-06T07:08:09Z',
                'thumbnail_url': '/curation/crops/tag-needs-human-1/region_thumbnail?box_id=b1',
            }
        ],
    )
    # Every /review/{tab} row also carries the generic `reason` key (m4
    # mismatches) — the backend fact this test pins: it always reads
    # "verifier rejected this candidate (...)" even for a needs_human
    # item, so the frontend must not render it verbatim once the box's
    # own rejection reason is present.
    item['reason'] = 'verifier rejected this candidate (verifier_no_verdict) — needs human review'
    return item


def test_region_status_filter_forwards_the_param_and_needs_human_reason_never_reads_rejected(
    stub, page, app_url
):
    region_calls: list[str] = []

    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/review/tabs(\?|$)', REVIEW_TABS)
    stub.on('GET', r'/regions/vocabulary(\?|$)', VOCABULARY)
    stub.on('GET', r'/images/[^/]+/file$', (200, b'', 'image/jpeg'))

    def review_handler(request, _match):
        region_calls.append(request.url)
        return (
            200,
            {'items': [needs_human_item()], 'total': 1, 'next_cursor': None, 'limit': 30},
        )

    stub.on('GET', r'/review/regions(\?|$)', review_handler)

    page.goto(review_url(app_url, REGION_TAB_URL_ID))
    counter = page.get_by_test_id('queue-counter')
    counter.first.wait_for(timeout=ACTION_TIMEOUT_MS)

    # The served label renders (not a raw param name), and the label
    # ("Needs review") is never worded as a rejection for this
    # needs_human item — the raw `reason` string ("verifier rejected
    # this candidate (...)") must not appear anywhere on the page.
    page.get_by_text('Needs review', exact=False).first.wait_for(timeout=10000)
    assert 'candidate · needs review' in page.content()
    assert 'verifier rejected this candidate' not in page.content()
    page.get_by_text('Verifier gave no verdict', exact=False).first.wait_for(timeout=10000)

    select = page.locator('label:has-text("Status") select')
    select.wait_for(timeout=10000)
    option_values = select.locator('option').evaluate_all('opts => opts.map(o => o.value)')
    assert option_values == ['all', 'detected', 'verify_rejected'], option_values

    region_calls.clear()
    with page.expect_response(
        lambda r: (
            r.request.method == 'GET'
            and '/review/regions' in r.url
            and 'region_status=verify_rejected' in r.url
        ),
        timeout=ACTION_TIMEOUT_MS,
    ):
        select.select_option('verify_rejected')

    assert region_calls, (
        'picking a status must trigger a fresh GET {API_PREFIX}/review/regions call'
    )
    assert any('region_status=verify_rejected' in url for url in region_calls), region_calls

    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, f'no pageerror expected in the region_status filter flow: {errors[:3]}'


def test_region_status_from_the_url_reaches_the_queue_request(stub, page, app_url):
    # Live regression (2026-09-24): loading /review?tab=regions&region_status=
    # verify_rejected directly showed the unfiltered queue. _filter() only
    # forwards params the tab's served filter_specs declare, and the refetch
    # effect keyed on the raw URL-seeded values, so when /review/tabs landed
    # after the first queue fetch nothing refetched with the param.
    region_calls: list[str] = []

    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/review/tabs(\?|$)', REVIEW_TABS)
    stub.on('GET', r'/regions/vocabulary(\?|$)', VOCABULARY)
    stub.on('GET', r'/images/[^/]+/file$', (200, b'', 'image/jpeg'))

    def review_handler(request, _match):
        region_calls.append(request.url)
        return (
            200,
            {'items': [needs_human_item()], 'total': 1, 'next_cursor': None, 'limit': 30},
        )

    stub.on('GET', r'/review/regions(\?|$)', review_handler)

    # The URL-seeded filter reaches the queue only once /review/tabs lands and the refetch effect
    # re-runs: wait for the stub to answer the refetch that carries the param.
    with expect_handled(
        page,
        lambda r: '/review/regions' in r.url and 'region_status=verify_rejected' in r.url,
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.goto(review_url(app_url, REGION_TAB_URL_ID, region_status='verify_rejected'))
    page.get_by_test_id('queue-counter').first.wait_for(timeout=ACTION_TIMEOUT_MS)

    assert region_calls, 'the region queue must be fetched'
    assert 'region_status=verify_rejected' in region_calls[-1], region_calls
    select = page.locator('label:has-text("Status") select')
    expect(select).to_have_value('verify_rejected', timeout=ACTION_TIMEOUT_MS)


def test_the_review_pane_and_the_details_panel_do_not_both_show_the_rejection(stub, page, app_url):
    # The live server repeats the box's reason on the item, so both panels had a "Needs review" row.
    item = {**needs_human_item(), 'region_rejection_reason': 'verifier_no_verdict'}
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/review/tabs(\?|$)', REVIEW_TABS)
    stub.on('GET', r'/regions/vocabulary(\?|$)', VOCABULARY)
    stub.on('GET', r'/images/[^/]+/file$', (200, b'', 'image/jpeg'))
    stub.on('GET', r'/crops/tag-needs-human-1$', (200, item))
    stub.on(
        'GET',
        r'/review/regions(\?|$)',
        {'items': [item], 'total': 1, 'next_cursor': None, 'limit': 30},
    )
    page.set_viewport_size({'width': 1600, 'height': 1000})
    page.goto(review_url(app_url, REGION_TAB_URL_ID))
    details = page.get_by_test_id('details-panel')
    expect(details.locator('dt', has_text='Validation')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    row = page.locator('dt', has_text=re.compile(r'^\s*(Needs review|Rejection)\s*$'))
    expect(row).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('review-meta-pane').locator(row)).to_have_count(1)
