"""Views of the exclusion screens (lane L-BF1), on `library/exclusions_stub.py`: the rule list,
a rule's page, the review of its candidates, the new-rule form, the reset question and the
notice in the photo viewer. Each view has its full, empty, loading and failed states where it
has them. `build()` is called by `states.all_views()`; it imports `states` at call time because
`states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    stub_module = load('library.exclusions_stub')
    places = load('library.stub_places_search')
    base = load('library.stub_data').LIBRARY_URL
    wait_ms = 15_000

    def served(**kw: Any) -> Callable[[Any], None]:
        return lambda stub: stub_module.serve_exclusions(stub, **kw)

    def held(path_regex: str, *, fail: bool, **kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            stub_module.serve_exclusions(stub, **kw)
            places.hold(stub, path_regex, fail=fail)

        return run

    def press(testid: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(testid).click()
            page.locator(shows).first.wait_for(state='visible', timeout=wait_ms)

        return run

    def new_rule(kind: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id('exclusions-new').click()
            page.get_by_test_id('rule-kind').select_option(kind)
            page.get_by_test_id('rule-preview').wait_for(state='visible', timeout=wait_ms)

        return run

    def filled_form(page: Any) -> None:
        page.get_by_test_id('exclusions-new').click()
        page.get_by_test_id('rule-kind').select_option('date_range')
        page.get_by_test_id('subject-from').fill('2019-06-01')
        page.get_by_test_id('subject-to').fill('2019-06-30')
        page.get_by_test_id('rule-preview-surfaces').wait_for(state='visible', timeout=wait_ms)

    rows = '[data-testid=rule-row]'
    list_reads = r'/library/exclusions$'
    rule = f'{base}/exclusions/rule-001'
    rule_reads = r'/library/exclusions/rule-001$'
    review = f'{rule}/review'
    review_reads = r'/exclusions/rule-001/candidates$'
    photo = f'{base}/photo/p202412-00002'

    def viewer(rules: list[dict[str, Any]]) -> Callable[[Any], None]:
        return lambda stub: stub_module.serve_excluded_viewer(stub, rules)

    covered = [
        {'rule_id': 'rule-001', 'level': 'hide', 'reason_label': 'Ana'},
        {'rule_id': 'rule-003', 'level': 'block', 'reason_label': 'June 1, 2019 to June 30, 2019'},
    ]
    return [
        View(
            'library-exclusions',
            f'{base}/exclusions',
            (
                State('full', served(), rows),
                State('empty', served(rules=[]), '[data-testid=empty-state]'),
                State('loading', held(list_reads, fail=False), '[data-testid=exclusions-loading]'),
                State(
                    'failed',
                    held(list_reads, fail=True),
                    '[data-testid=error-state]',
                    expects_failures=True,
                ),
                State('new-person', served(), rows, new_rule('person')),
                State('new-class', served(), rows, new_rule('class')),
                State('new-text', served(), rows, new_rule('text')),
                State('new-date-range', served(), rows, new_rule('date_range')),
                State('new-annual-date', served(), rows, new_rule('annual_date')),
                State('new-place', served(), rows, new_rule('place')),
                State('new-album', served(), rows, new_rule('album')),
                State('new-preview', served(), rows, filled_form),
                State(
                    'reset-question',
                    served(),
                    rows,
                    press('exclusions-reset', '[data-testid=reset-count]'),
                ),
            ),
        ),
        View(
            'library-exclusions-prefilled',
            f'{base}/exclusions?new=person&person=person-000',
            (State('full', served(), '[data-testid=rule-preview-surfaces]'),),
        ),
        View(
            'library-exclusion',
            rule,
            (
                State('full', served(), '[data-testid=coverage-facts]'),
                State('loading', held(rule_reads, fail=False), '[data-testid=rule-loading]'),
                State(
                    'failed',
                    held(rule_reads, fail=True),
                    '[data-testid=error-state]',
                    expects_failures=True,
                ),
                State(
                    'coverage-failed',
                    held(r'/coverage$', fail=True),
                    '[data-testid=coverage-error]',
                    expects_failures=True,
                ),
            ),
        ),
        View(
            'library-exclusion-waiting',
            f'{base}/exclusions/rule-004',
            (State('full', served(), '[data-testid=coverage-waiting]'),),
        ),
        View(
            'library-exclusion-review',
            review,
            (
                State('full', served(), '[data-testid=review-yes]'),
                State('empty', served(candidates=0), '[data-testid=empty-state]'),
                State('loading', held(review_reads, fail=False), '[data-testid=review-loading]'),
                State(
                    'failed',
                    held(review_reads, fail=True),
                    '[data-testid=error-state]',
                    expects_failures=True,
                ),
            ),
        ),
        View(
            'library-photo-excluded',
            photo,
            (
                State('banner', viewer(covered), '[data-testid=excluded-banner]'),
                State('single-rule', viewer(covered[:1]), '[data-testid=excluded-banner]'),
            ),
        ),
    ]
