"""Kit fixes for narrow panes and touch screens: a breadcrumb that ends in an ellipsis, a
table that stacks on the width of its pane, labelled cells in a stacked row, the reason a button
is off drawn on a touch screen, and finger-sized checkbox rows.

Each test is measured in a real browser at the widths the audit saw the fault."""

from __future__ import annotations

import pytest
from fixtures.image_editor import Editor
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_export_yolo_synchronous import serve_blocked_export
from test_ingest_policy import _stub_policy
from test_region_profiles import open_editor, serve_profiles
from test_served_sort_and_cohort_counts import _summary
from test_train_gpus import register_train_mount


FINGER_PX = 44


@pytest.fixture
def width(request) -> int:
    return request.param


@pytest.fixture
def browser_context_args(browser_context_args, width):
    return {
        **browser_context_args,
        'viewport': {'width': width, 'height': 900},
        'has_touch': width <= 1024,
    }


def at(*widths):
    return pytest.mark.parametrize('width', widths, indirect=True, ids=[f'{w}px' for w in widths])


@at(1440)
def test_a_breadcrumb_ends_in_an_ellipsis_not_a_mid_word_cut(stub, page, app_url, width):
    serve_profiles(stub)
    open_editor(page, app_url)
    crumbs = page.locator('nav[aria-label=Breadcrumb] a')
    expect(crumbs.first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    cut = crumbs.evaluate_all(
        """(links) => links.map((a) => {
          const text = a.firstElementChild;
          const s = text && getComputedStyle(text);
          return { label: a.textContent.trim(),
                   ok: !!s && s.textOverflow === 'ellipsis' && s.display === 'block' && s.overflow === 'hidden' };
        }).filter((c) => !c.ok)"""
    )
    assert cut == []


def _table_display(page) -> str:
    return page.locator('[data-testid=data-table] table').first.evaluate(
        'el => getComputedStyle(el).display'
    )


@at(768, 1440)
def test_a_table_with_row_acts_stacks_when_its_pane_is_narrow(stub, page, app_url, width):
    serve_profiles(stub)
    page.goto(f'{app_url}/p/default/settings/region-profiles')
    expect(page.locator('[data-testid=data-table] table').first).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    # at 768 the pane is 686 px and the table needs about 890: no Clone or Delete may sit off its
    # edge; at 1440 the pane is wide and the table stays a table
    if width == 768:
        assert _table_display(page) == 'block'
        frame = page.get_by_test_id('data-table').first
        assert frame.evaluate('el => el.scrollWidth <= el.clientWidth + 1')
    else:
        assert _table_display(page) == 'table'


@at(430)
def test_the_cells_of_a_stacked_cohort_card_are_labelled(stub, page, app_url, width):
    register_train_mount(stub)
    stub.on('GET', r'/training_cohorts/summary(\?|$)', _summary())
    stub.on('GET', r'/crops(\?|$)', {'total': 0, 'next_cursor': None, 'limit': 24, 'crops': []})
    page.goto(f'{app_url}/p/default/train')
    cohorts = page.get_by_test_id('training-cohorts')
    expect(cohorts.get_by_role('button', name='Preview 120 Validated for Ducati')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    labels = (
        cohorts.locator('tbody tr')
        .first.locator('td')
        .evaluate_all('tds => tds.map((td) => td.getAttribute("data-label"))')
    )
    assert labels and all(labels), labels
    assert (
        cohorts.locator('tbody tr').first.evaluate('tr => getComputedStyle(tr).display') == 'block'
    )


@at(430, 1440)
def test_why_a_button_is_off_is_read_out_and_told_as_a_toast_on_press(stub, page, app_url, width):
    # the reason is never drawn beside the button (a drawn caption joined the parent's layout):
    # assistive tech reads it, and a press on the off button says it as a toast
    _stub_policy(stub, lambda _req, _m: {})
    page.goto(f'{app_url}/p/default/settings/ingest-policy')
    # the preview's table comes in above the button and moves it: a forced click does not wait for that
    expect(page.get_by_test_id('policy-preview-summary')).to_contain_text(
        'would be embedded', timeout=ACTION_TIMEOUT_MS
    )
    save = page.get_by_test_id('policy-save')
    expect(save).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    reason = page.locator('.btn-reason')
    expect(reason).to_have_text('There are no changes to save.')
    assert reason.evaluate('el => el.getBoundingClientRect().width') <= 1
    expect(save).to_have_attribute('aria-disabled', 'true')
    save.click(force=True)
    toast = page.locator('[aria-live=polite] > div').filter(
        has_text='There are no changes to save.'
    )
    expect(toast).to_be_visible(timeout=ACTION_TIMEOUT_MS)


@at(360)
def test_checkbox_rows_and_disclosures_are_finger_sized_on_a_phone(stub, page, app_url, width):
    serve_profiles(stub)
    open_editor(page, app_url)
    small = page.evaluate(
        """(finger) => [...document.querySelectorAll(
            'main label:has(input[type=checkbox]), main summary')]
          .filter((el) => el.checkVisibility() && !el.closest('.sr-only'))
          .map((el) => ({ n: el.textContent.trim().slice(0, 30), h: el.getBoundingClientRect().height }))
          .filter((c) => c.h < finger)""",
        FINGER_PX,
    )
    assert small == []


@at(1440)
def test_the_chosen_object_row_says_it_is_pressed_inside_a_named_group(stub, page, app_url, width):
    # the press audit pressed a row that the overlay box press had already selected and found
    # "nothing visible"; the rows are one choice in a group, and the chosen one is pressed
    Editor(stub).open(page, app_url)
    group = page.get_by_role('group', name='Choose the object to edit')
    rows = group.locator('[data-testid=object-list] li > button')
    expect(rows.first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    rows.first.click()
    expect(rows.first).to_have_attribute('aria-pressed', 'true')
    pressed = group.locator('[data-testid=object-list] li > button[aria-pressed=true]')
    expect(pressed).to_have_count(1)


@at(430)
def test_a_reason_caption_is_never_drawn_in_a_row(stub, page, app_url, width):
    # the Save panel keeps Save and Discard in one row: the caption of the off Save used to be
    # drawn beside them; it is now only read out (one pixel), so it takes no room in the row
    serve_profiles(stub)
    open_editor(page, app_url)
    drawn = page.evaluate(
        """() => [...document.querySelectorAll('.btn-reason')]
          .map((r) => ({ text: r.textContent.trim(), box: r.getBoundingClientRect() }))
          .filter((x) => x.box.width > 1 || x.box.height > 1)
          .map((x) => x.text)"""
    )
    assert drawn == []
    assert page.locator('.btn-reason').count() > 0


@at(360, 768)
def test_the_editor_and_card_controls_are_finger_sized_on_touch(stub, page, app_url, width):
    Editor(stub).open(page, app_url)
    expect(page.get_by_test_id('tool-strip')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    small = page.evaluate(
        """(finger) => [...document.querySelectorAll(
            '[data-testid=tool-strip] button, [data-testid=objects-toggle], [data-testid=editor-back]')]
          .filter((el) => el.checkVisibility())
          .map((el) => ({ n: el.getAttribute('aria-label') || el.textContent.trim().slice(0, 20),
                          h: el.getBoundingClientRect().height, w: el.getBoundingClientRect().width }))
          .filter((c) => c.h < finger || c.w < finger)""",
        FINGER_PX,
    )
    assert small == []


@at(768, 1440)
def test_the_editor_lists_its_objects_beside_the_photo_once_it_is_wide_enough(
    stub, page, app_url, width
):
    # the layout follows the editor's own width, 768 px here: the objects list is not folded behind
    # a bar at a tablet width that has room for it
    Editor(stub).open(page, app_url)
    expect(page.get_by_test_id('tool-strip')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('objects-toggle')).to_be_hidden()
    expect(page.locator('[data-testid=object-list]')).to_be_visible()
    rail = page.get_by_test_id('tool-strip').locator('xpath=..')
    assert rail.evaluate('el => el.getBoundingClientRect().width') >= 56


@at(360, 768, 1440)
def test_why_export_is_off_is_printed_once_beside_the_button(stub, page, app_url, width):
    serve_blocked_export(stub)
    page.goto(f'{app_url}/p/default/export')
    button = page.get_by_role('button', name='Export', exact=True)
    expect(button).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    drawn = page.get_by_text('nothing to export: 0 items are class_validated').evaluate_all(
        'els => els.filter((e) => e.getBoundingClientRect().width > 2).length'
    )
    assert drawn == 1
    note = page.get_by_test_id('export-no-downloads')
    expect(note).to_be_visible()
    # the note belongs to the button: in its row, or the line the row wraps to, never below the
    # filter disclosure further down
    gap = note.evaluate('el => el.getBoundingClientRect().top') - button.evaluate(
        'el => el.getBoundingClientRect().bottom'
    )
    assert gap < 100, gap
