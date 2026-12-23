"""Live read-only tier: the UI shows what the API actually serves.

Every test here reads a number or a set of labels off the real rendered
page and compares it against a direct `GET {prefix}/...` call, scoped to
the default project's own served prefix (`live_project`, conftest.py) —
never a bare unscoped path, since the projects cutover removed the
unscoped alias entirely. A concurrent actor (another agent's UI-write
smoke test, per this task's brief) can change dataset-derived counts
between our API read and the browser's — `agrees_with_retry`
(conftest.py) re-reads the API once on a mismatch and accepts either
value, so this suite only goes red on a genuine frontend/backend
disagreement, not a race with someone else's writes.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from conftest import agrees_with_retry, api_get, int_field, page_path, wait_for_stable_text
from fixtures.wire import REGION_TAB_URL_ID


COUNTER = '[data-testid="queue-counter"]'
TOTAL_RE = re.compile(r'^#[\d,]+ of ([\d,]+)$')  # "#1 of 18"; an empty queue shows "—"


def review_queue_path(queue: str, **query: str) -> str:
    """The Workspace URL of one Review queue, with any queue-only filter."""
    return '&'.join(
        ['/workspace?view=review', f'queue={queue}', *(f'{k}={v}' for k, v in query.items())]
    )


def _wait_for_queue_total(page: Any, served_total: int) -> None:
    """Wait until the Review header shows the queue's total (or, for an empty queue, the empty
    state), then until its text stops changing: a URL-seeded filter arrives before the served
    filter specs, and the counter first shows the unfiltered total."""
    if served_total:
        page.wait_for_function(
            """
            () => {
              const el = document.querySelector('[data-testid="queue-counter"]');
              return !!el && /^#[\\d,]+ of /.test(el.textContent.trim());
            }
            """,
            timeout=15_000,
        )
    else:
        page.wait_for_selector('[data-testid="queue-empty"]', timeout=15_000)
    wait_for_stable_text(page, COUNTER)


def _queue_total(page: Any) -> int:
    text = page.locator(COUNTER).inner_text().strip()
    if text == '—':
        return 0
    m = TOTAL_RE.match(text)
    assert m, f"queue-counter text didn't match the expected '#N of TOTAL' shape: {text!r}"
    return int(m.group(1).replace(',', ''))


def test_dashboard_cluster_count_agrees_with_stats_dataset(
    guarded_page: Any, live_url: str, live_project: dict[str, Any]
) -> None:
    served = int_field(
        api_get(live_url, live_project, '/stats/dataset'), 'clusters', 'cluster_count'
    )
    if served == 0:
        pytest.skip('the live project has no clusters yet; nothing to agree on')
    page = guarded_page.page
    page.goto(f'{live_url}{page_path(live_project, "/dashboard")}', wait_until='domcontentloaded')
    # The cluster count sits in the collapsed "Pipeline details" block.
    page.locator('[data-testid="pipeline-details"] > summary').click()
    count = page.locator('[data-testid="dataset-cluster-count"]')
    count.wait_for(timeout=15_000)
    # SSE-pushed; the first snapshot frame can take a beat past DOM mount.
    page.wait_for_function(
        """
        () => {
          const el = document.querySelector('[data-testid="dataset-cluster-count"]');
          const text = el && el.textContent.trim();
          return !!text && text !== '0';
        }
        """,
        timeout=15_000,
    )
    displayed = int(count.inner_text().strip().replace(',', ''))

    ok, first, second = agrees_with_retry(
        live_url, live_project, '/stats/dataset', ('clusters', 'cluster_count'), displayed
    )
    assert ok, (
        f"dashboard 'Clusters (total now)' showed {displayed}, but "
        f'GET {{prefix}}/stats/dataset clusters.cluster_count was '
        f'{first} (and, on retry, {second})'
    )


def test_dashboard_labeled_total_is_the_served_total_and_its_rows_add_up(
    guarded_page: Any, live_url: str, live_project: dict[str, Any]
) -> None:
    served = api_get(live_url, live_project, '/stats/dataset')['labeled']
    assert sum(r['count'] for r in served['rows']) == served['total'], served
    page = guarded_page.page
    page.goto(f'{live_url}{page_path(live_project, "/dashboard")}', wait_until='domcontentloaded')
    total_el = page.locator('[data-testid="labeled-total"]')
    total_el.wait_for(timeout=15_000)
    wait_for_stable_text(page, '[data-testid="labeled-total"]')
    displayed = int(total_el.inner_text().replace('total', '').strip().replace(',', ''))

    ok, first, second = agrees_with_retry(
        live_url, live_project, '/stats/dataset', ('labeled', 'total'), displayed
    )
    assert ok, (
        f"dashboard 'Labeled by source' showed {displayed}, but GET {{prefix}}/stats/dataset "
        f'labeled.total was {first} (and, on retry, {second})'
    )


def test_region_queue_total_agrees_with_review_regions(
    guarded_page: Any,
    live_url: str,
    live_project: dict[str, Any],
    require_region_profile: dict[str, Any],
) -> None:
    served = int_field(api_get(live_url, live_project, '/review/regions'), 'total')
    page = guarded_page.page
    page.goto(
        f'{live_url}{page_path(live_project, review_queue_path(REGION_TAB_URL_ID))}',
        wait_until='domcontentloaded',
    )
    page.wait_for_selector(COUNTER, timeout=15_000)
    _wait_for_queue_total(page, served)
    displayed = _queue_total(page)

    ok, first, second = agrees_with_retry(
        live_url, live_project, '/review/regions', ('total',), displayed
    )
    assert ok, (
        f'the {REGION_TAB_URL_ID} queue-counter showed total={displayed}, but '
        f'GET {{prefix}}/review/regions total was {first} (and, on retry, {second})'
    )


def test_region_queue_total_agrees_with_filtered_region_status(
    guarded_page: Any,
    live_url: str,
    live_project: dict[str, Any],
    require_region_profile: dict[str, Any],
) -> None:
    served = int_field(
        api_get(live_url, live_project, '/review/regions?region_status=verify_rejected'), 'total'
    )
    page = guarded_page.page
    path = review_queue_path(REGION_TAB_URL_ID, region_status='verify_rejected')
    page.goto(f'{live_url}{page_path(live_project, path)}', wait_until='domcontentloaded')
    page.wait_for_selector(COUNTER, timeout=15_000)
    _wait_for_queue_total(page, served)
    displayed = _queue_total(page)

    ok, first, second = agrees_with_retry(
        live_url,
        live_project,
        '/review/regions?region_status=verify_rejected',
        ('total',),
        displayed,
    )
    assert ok, (
        f'{path} queue-counter showed total={displayed}, but GET {{prefix}}/review/regions?'
        f'region_status=verify_rejected total was {first} (and, on retry, {second})'
    )


def test_region_tab_label_is_the_served_display_name(
    guarded_page: Any,
    live_url: str,
    live_project: dict[str, Any],
    live_region_profile: dict[str, Any] | None,
) -> None:
    """naming-w2: the region queue exists exactly when the project's scoped `/health` serves a
    region profile, and its Review heading reads the served label (the `/review/tabs` entry for
    `regions` when there is one, else the profile's display_name). With no region profile the
    first served queue's heading is its served label."""
    served = {
        t['id']: t.get('label') for t in api_get(live_url, live_project, '/review/tabs')['tabs']
    }
    if live_region_profile is None:
        assert served, 'the backend serves no review queue'
        queue, expected = next(iter(served.items()))
    else:
        queue = REGION_TAB_URL_ID
        expected = served.get(queue) or live_region_profile['display_name']
    page = guarded_page.page
    page.goto(
        f'{live_url}{page_path(live_project, review_queue_path(queue))}',
        wait_until='domcontentloaded',
    )
    heading = page.get_by_test_id('review-queue-label')
    heading.wait_for(state='attached', timeout=15_000)
    # The heading first shows a static fallback and swaps to the served label once the
    # vocabulary loads.
    page.wait_for_function(
        """(expected) => {
          const el = document.querySelector('[data-testid="review-queue-label"]');
          return !!el && el.textContent.trim() === expected;
        }""",
        arg=expected,
        timeout=15_000,
    )
    assert heading.text_content().strip() == expected, (heading.text_content(), expected)


def test_regions_filter_spec_select_matches_served_options(
    guarded_page: Any, live_url: str, live_project: dict[str, Any]
) -> None:
    tabs = api_get(live_url, live_project, '/review/tabs')['tabs']
    regions_tab = next((t for t in tabs if t['id'] == 'regions'), None)
    if regions_tab is None or not regions_tab.get('filter_specs'):
        pytest.skip('backend serves no filter_specs for the regions tab right now')
    # Only `enum` specs carry options; bool/number/text/class_names/multi_enum
    # render other controls (checked by their own stubbed tests).
    specs = [s for s in regions_tab['filter_specs'] if s.get('kind', 'enum') == 'enum']
    if not specs:
        pytest.skip('backend serves no enum filter_specs for the regions tab right now')

    page = guarded_page.page
    page.goto(
        f'{live_url}{page_path(live_project, review_queue_path(REGION_TAB_URL_ID))}',
        wait_until='domcontentloaded',
    )
    page.wait_for_selector(COUNTER, timeout=15_000)

    for spec in specs:
        select = page.locator(f'label:has-text("{spec["label"]}") select')
        select.wait_for(timeout=15_000)
        rendered_labels = select.locator('option').all_inner_texts()
        served_labels = [opt['label'] for opt in spec['options']]
        # The select renders exactly the served options (the backend serves an
        # explicit Any option where an unset state exists); nothing is invented.
        assert rendered_labels == served_labels, (
            f'filter_specs[{spec["param"]}]: rendered options {rendered_labels} != '
            f'served options {served_labels}'
        )


def _resolve_reason_label(reason_id: str, vocab_entries: list[dict]) -> str | None:
    """Mirror `regionVocabularyStore.rejectionReasonLabel` (src/lib/
    stores/regionVocabulary.svelte.ts): exact match first, then
    longest-prefix among `match: "prefix"` entries, filling
    `label_template`'s `{detail}`. Returns None (never the raw id) when
    nothing in the vocabulary matches — a free-text human reason, which
    this live dataset isn't exercising today.
    """
    for entry in vocab_entries:
        if entry['match'] == 'exact' and entry['id'] == reason_id:
            return entry['label']
    best: dict | None = None
    for entry in vocab_entries:
        if (
            entry['match'] == 'prefix'
            and reason_id.startswith(entry['id'])
            and (best is None or len(entry['id']) > len(best['id']))
        ):
            best = entry
    if best is None:
        return None
    detail = reason_id[len(best['id']) :]
    template = best.get('label_template')
    return template.format(detail=detail) if template else best['label']


def test_rejection_reason_label_renders_for_a_live_item(
    guarded_page: Any,
    live_url: str,
    live_project: dict[str, Any],
    require_region_profile: dict[str, Any],
) -> None:
    vocab = api_get(live_url, live_project, '/regions/vocabulary')
    vocab_entries = vocab.get('rejection_reasons', [])
    if not vocab_entries:
        pytest.skip('backend serves no rejection_reasons vocabulary right now')

    rejected = api_get(
        live_url, live_project, '/review/regions?region_status=verify_rejected&limit=50'
    )
    items = rejected.get('items', [])
    if not items:
        pytest.skip('no verify_rejected items in the live dataset right now')

    expected_labels = {
        _resolve_reason_label(item['region_rejection_reason'], vocab_entries)
        for item in items
        if item.get('region_rejection_reason')
    }
    expected_labels.discard(None)
    if not expected_labels:
        pytest.skip('no verify_rejected item resolves to a served rejection_reasons label')

    page = guarded_page.page
    path = review_queue_path(REGION_TAB_URL_ID, region_status='verify_rejected')
    page.goto(f'{live_url}{page_path(live_project, path)}', wait_until='domcontentloaded')
    page.wait_for_selector(COUNTER, timeout=15_000)
    # The pane's own row: the details panel beside it leaves out a reason the pane shows.
    reason_dd = page.get_by_test_id('review-meta-pane').locator(
        'xpath=//dt[contains(text(),"Needs review") or contains(text(),"Rejection")]'
        '/following-sibling::dd[1]'
    )
    reason_dd.wait_for(timeout=15_000)
    displayed = reason_dd.inner_text().strip()

    assert displayed, 'the reason/needs-review row rendered empty text'
    assert displayed in expected_labels, (
        f'displayed rejection/needs-review label {displayed!r} is not one of the '
        f'labels {sorted(expected_labels)} the served rejection_reasons vocabulary '
        f"maps this cohort's items to"
    )


def test_ingest_status_agrees(
    guarded_page: Any, live_url: str, live_project: dict[str, Any]
) -> None:
    """Ingest UI plan B.5 —
    the /ingest status table's total agrees with GET {prefix}/ingest/status."""
    page = guarded_page.page
    page.goto(f'{live_url}{page_path(live_project, "/ingest")}', wait_until='domcontentloaded')
    total_el = page.locator('[data-testid="ingest-status-total"]')
    total_el.wait_for(timeout=15_000)
    wait_for_stable_text(page, '[data-testid="ingest-status-total"]')
    displayed = int(total_el.inner_text().strip().replace(',', ''))

    ok, first, second = agrees_with_retry(
        live_url, live_project, '/ingest/status', ('total',), displayed
    )
    assert ok, (
        f'/ingest status table showed total={displayed}, but GET '
        f'{{prefix}}/ingest/status total was {first} (and, on retry, {second})'
    )


def test_region_drain_agrees(
    guarded_page: Any,
    live_url: str,
    live_project: dict[str, Any],
    require_region_profile: dict[str, Any],
) -> None:
    """The /ingest region-drain panel's total_unfinished agrees with GET
    {prefix}/ingest/region_drain. Uses wait_for_stable_text — the value
    moves during a live cascade, per the plan. The worklog lives on the Activity tab."""
    page = guarded_page.page
    page.goto(
        f'{live_url}{page_path(live_project, "/ingest?tab=activity")}',
        wait_until='domcontentloaded',
    )
    el = page.locator('[data-testid="region-drain-total-unfinished"]')
    el.wait_for(timeout=15_000)
    wait_for_stable_text(page, '[data-testid="region-drain-total-unfinished"]')
    displayed = int(el.inner_text().strip().replace(',', ''))

    ok, first, second = agrees_with_retry(
        live_url, live_project, '/ingest/region_drain', ('total_unfinished',), displayed
    )
    assert ok, (
        f'/ingest region-drain panel showed total_unfinished={displayed}, but GET '
        f'{{prefix}}/ingest/region_drain total_unfinished was {first} (and, on '
        f'retry, {second})'
    )


def test_gallery_total_agrees_with_images_total(
    guarded_page: Any, live_url: str, live_project: dict[str, Any]
) -> None:
    served = int_field(api_get(live_url, live_project, '/images?limit=1'), 'total')
    if served == 0:
        pytest.skip('the live project has no images yet; nothing to agree on')
    page = guarded_page.page
    page.goto(
        f'{live_url}{page_path(live_project, "/workspace?view=gallery")}',
        wait_until='domcontentloaded',
    )
    page.locator('[data-testid="gallery-total"]').wait_for(timeout=15_000)
    page.locator('[data-testid="image-card"]').first.wait_for(timeout=15_000)
    displayed = int(page.locator('[data-testid="gallery-total"]').inner_text().replace(',', ''))
    assert displayed == served, f'Gallery showed {displayed} images, GET /images total is {served}'
    # A card thumbnail draws every item box the card served and no region box (a region box draws
    # only for the selected item, BoxLayer `allRegions`); the page was fetched with the same default
    # limit, so compare the first page.
    cards = api_get(live_url, live_project, '/images')['items']
    for card in cards:
        card_boxes = page.locator(
            f'[data-image-id="{card["image_id"]}"] [data-testid="overlay-box"]'
        )
        served_items = [b for b in card['boxes'] if b['kind'] != 'region']
        assert card_boxes.count() == len(served_items), card['image_id']
