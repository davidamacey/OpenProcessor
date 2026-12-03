"""Every crafted input the evaluation kit plants (`scripts/bench/_share_rows_roles.py`, CRAFTED, 30
of them) is drawn as text where a person's words appear on the recipient's screens: a comment, an
author's name, an album's title and description, a file name. Nothing becomes an element, runs, or
widens the page."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from fixtures.wire import library_model
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


sys.path.insert(0, str(Path(__file__).resolve().parent / 'sharing'))

from recipient_stub import SHARE_ID, serve_recipient


SOURCE = Path(__file__).resolve().parents[3] / 'scripts' / 'bench' / '_share_rows_roles.py'


COMMENT_MAX_CHARACTERS = 2000


def _value(node: ast.expr) -> str | int:
    """A string, a number, `w.COMMENT_MAX_CHARACTERS`, or a sum or product of them."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Attribute) and node.attr == 'COMMENT_MAX_CHARACTERS':
        return COMMENT_MAX_CHARACTERS
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _value(node.left) * _value(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _value(node.left) + _value(node.right)
    raise AssertionError(f'unexpected {ast.dump(node)}')


def crafted() -> list[str]:
    """The kit's own list, read from its source so there is one copy."""
    for node in ast.parse(SOURCE.read_text()).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, 'id', '') == 'CRAFTED':
            assert isinstance(node.value, ast.Tuple)
            return [str(_value(e)) for e in node.value.elts]
    raise AssertionError('CRAFTED not found')


ALBUM = f'/shared/albums/{SHARE_ID}'
INPUTS = crafted()


def test_the_kit_plants_thirty_inputs():
    assert len(INPUTS) == 30


def test_every_crafted_input_is_text_in_comments_names_titles_and_details(stub, page, app_url):
    s = serve_recipient(
        stub,
        album_over={'title': INPUTS[0], 'description': INPUTS[1]},
    )
    s.detail_over = {'file_name': INPUTS[2], 'place': INPUTS[3]}
    s.photos[0]['added_by'] = {'kind': 'guest', 'name': INPUTS[4]}
    s.activity.extend(
        library_model(
            'ShareActivityItem',
            activity_id=f'c{i}',
            body=text,
            author={'kind': 'guest', 'name': INPUTS[(i + 5) % len(INPUTS)]},
            can_delete=False,
        )
        for i, text in enumerate(INPUTS)
    )
    page.set_viewport_size({'width': 430, 'height': 900})
    page.add_init_script('window.__owned = 0')
    page.goto(f'{app_url}{ALBUM}')
    expect(page.get_by_test_id('shared-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('open-activity').click()
    items = page.get_by_test_id('activity-item')
    expect(items).to_have_count(30)
    for i, text in enumerate(INPUTS):
        assert items.nth(i).locator('p').nth(1).text_content() == text
    # Nothing a person typed became an element of the page: no element an input would create sits
    # in the album's own content, and no element anywhere carries an event attribute.
    content = (
        '[data-testid=activity-panel], [data-testid=shared-grid], h1, [data-testid=album-acts]'
    )
    assert (
        page.evaluate(
            """(content) => [...document.querySelectorAll(content)].flatMap((root) => [
                ...root.querySelectorAll('script, iframe, style, marquee, details, input, a[href^=javascript]'),
            ]).filter((el) => !el.closest('[data-testid=comment-composer]')).length""",
            content,
        )
        == 0
    )
    assert (
        page.evaluate(
            """() => [...document.body.querySelectorAll('*')].filter(
                (el) => [...el.attributes].some((a) => a.name.startsWith('on'))
            ).length"""
        )
        == 0
    )
    assert page.evaluate('window.__owned') == 0
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    page.keyboard.press('Escape')
    heading = page.get_by_role('heading', level=1)
    assert heading.text_content() == INPUTS[0]
    expect(page.get_by_test_id('added-by').first).to_have_text(INPUTS[4])
    page.get_by_test_id('shared-photo').first.click()
    facts = page.get_by_test_id('viewer-facts')
    expect(facts).to_contain_text(INPUTS[2])
    assert facts.locator('dd').filter(has_text=INPUTS[3]).count() == 1
