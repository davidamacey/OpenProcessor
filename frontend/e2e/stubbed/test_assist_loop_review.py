"""The auto-label loop review screen and metrics block: the two queues, the blind audit that never
shows a class, the batch a person's answers go out in, the refusal sentence for a locked item and
the metrics with their units."""

from __future__ import annotations

import json

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_assist_loop_panel import METRICS, PENDING, open_panel, serve_loop


SERVED_AT = '2026-12-16T10:00:00+00:00'
THUMB = '/curation/projects/default/crops/{id}/thumbnail?v=1&c=aaaaaaaaaaaa'


def item(crop_id: str, *, klass: str | None, source: str | None) -> dict:
    return {
        'crop_id': crop_id,
        'thumbnail_url': THUMB.format(id=crop_id),
        'proposed_class_name': klass,
        'source': source,
        'served_at': SERVED_AT,
    }


def page(queue: str, items: list[dict]) -> dict:
    return {'queue': queue, 'items': items, 'next_cursor': None, 'pending': PENDING}


VERIFY = [
    item('a' * 32, klass='widget_a', source='propagated'),
    item('b' * 32, klass='widget_a', source='direct'),
]
BLIND = [item('c' * 32, klass=None, source=None), item('d' * 32, klass=None, source=None)]


def serve_review(stub, answer=None) -> list[dict]:
    """Serve both queues; collect the decision bodies a person's answers send."""
    serve_loop(stub, 'completed')
    sent: list[dict] = []

    def queue_page(request, match):
        return page(
            'blind_audit' if 'queue=blind_audit' in request.url else 'verify',
            BLIND if 'queue=blind_audit' in request.url else VERIFY,
        )

    def decide(request, _match):
        body = json.loads(request.post_data)
        sent.append(body)
        if answer is not None:
            return answer(body)
        return {
            'results': [
                {
                    'item_id': d['item_id'],
                    'queue': d['queue'],
                    'status': 'recorded',
                    'reason': None,
                    'decision': d['decision'],
                    'class_name': d['class_name'],
                }
                for d in body['decisions']
            ],
            'op_id': 'op1',
            'recorded': len(body['decisions']),
            'repeated': 0,
            'refused': 0,
        }

    stub.on('GET', r'/assist/loops/loop_abc123/review(\?|$)', queue_page)
    stub.on('POST', r'/assist/loops/loop_abc123/review$', decide)
    stub.on(
        'GET',
        r'(?<!/stats)/classes(\?|$)',
        {
            'classes': [
                {
                    'class_id': 1,
                    'class_name': 'widget_a',
                    'display_name': 'widget_a',
                    'group': '',
                    'sample_count': 5,
                    'validated_count': 5,
                    'deprecated': False,
                    'added_at': None,
                    'hotkey_letter': None,
                    'adequacy': 'ok',
                    'kind': 'item',
                    'trainable': 5,
                    'trainable_gap': 0,
                },
                {
                    'class_id': 2,
                    'class_name': 'widget_b',
                    'display_name': 'widget_b',
                    'group': '',
                    'sample_count': 5,
                    'validated_count': 5,
                    'deprecated': False,
                    'added_at': None,
                    'hotkey_letter': None,
                    'adequacy': 'ok',
                    'kind': 'item',
                    'trainable': 5,
                    'trainable_gap': 0,
                },
            ]
        },
    )
    return sent


def wait_sent(page_, sent: list) -> None:
    """Wait, bounded, until the stub has received a decision batch."""
    for _ in range(ACTION_TIMEOUT_MS // 100):
        if sent:
            return
        page_.wait_for_timeout(100)
    raise AssertionError('no decision batch reached the server')


def open_review(page_, app_url) -> None:
    page_.goto(f'{app_url}/p/default/workspace?view=clusters')
    open_panel(page_)
    expect(page_.get_by_test_id('loop-review-pending')).to_contain_text(
        '12 to verify', timeout=ACTION_TIMEOUT_MS
    )
    page_.get_by_test_id('loop-review-open').click()
    expect(page_.get_by_test_id('review-card')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_metrics_show_units_the_wilson_range_and_not_measured(stub, page, app_url):
    serve_review(stub)
    page.goto(f'{app_url}/p/default/workspace?view=clusters')
    open_panel(page)
    expect(page.get_by_test_id('metric-labels-per-hour')).to_contain_text(
        '1840', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('metric-precision-range')).to_contain_text('83.5 percent to')
    expect(page.get_by_test_id('metric-audit-agreement')).to_contain_text('not measured yet')
    expect(page.get_by_test_id('metric-review-minutes')).to_contain_text('not measured yet')
    assert METRICS['precision_vs_human']['n'] == 40


def test_verify_queue_shows_the_class_and_sends_a_batch_with_served_at(stub, page, app_url):
    sent = serve_review(stub)
    open_review(page, app_url)
    expect(page.get_by_test_id('review-proposed')).to_contain_text('widget_a')
    page.get_by_test_id('review-accept').click()
    page.keyboard.press('r')
    wait_sent(page, sent)
    decisions = sent[0]['decisions']
    assert [(d['decision'], d['served_at']) for d in decisions] == [
        ('accept', SERVED_AT),
        ('reject', SERVED_AT),
    ]
    assert all(isinstance(d['active_ms'], int) and d['active_ms'] >= 0 for d in decisions)
    expect(page.get_by_test_id('review-done')).to_be_visible()


def test_blind_audit_never_shows_a_class(stub, page, app_url):
    sent = serve_review(stub)
    open_review(page, app_url)
    page.get_by_test_id('review-tab-blind_audit').click()
    expect(page.get_by_test_id('loop-review')).to_have_attribute('data-queue', 'blind_audit')
    expect(page.get_by_test_id('review-card')).to_be_visible()
    expect(page.get_by_test_id('review-proposed')).to_have_count(0)
    expect(page.get_by_test_id('review-accept')).to_have_count(0)
    page.get_by_test_id('review-correct').click()
    page.get_by_test_id('review-class-select').select_option('widget_b')
    page.get_by_test_id('review-apply').click()
    page.get_by_test_id('review-skip').click()
    wait_sent(page, sent)
    first = sent[0]['decisions'][0]
    assert (first['queue'], first['decision'], first['class_name']) == (
        'blind_audit',
        'correct',
        'widget_b',
    )


def test_a_locked_item_shows_the_refusal_and_is_not_counted(stub, page, app_url):
    def answer(body):
        results = [
            {
                'item_id': d['item_id'],
                'queue': d['queue'],
                'status': 'refused',
                'reason': 'item_locked',
                'decision': None,
                'class_name': None,
            }
            for d in body['decisions']
        ]
        return {
            'results': results,
            'op_id': None,
            'recorded': 0,
            'repeated': 0,
            'refused': len(results),
        }

    serve_review(stub, answer)
    open_review(page, app_url)
    page.get_by_test_id('review-accept').click()
    page.get_by_test_id('review-accept').click()
    expect(page.get_by_test_id('review-refusals')).to_contain_text(
        'owns', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('review-count')).to_contain_text('0 answers recorded')
