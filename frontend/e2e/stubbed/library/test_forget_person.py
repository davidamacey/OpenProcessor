"""Forget a person: the dialog shows the served counts of a dry run and asks once; the
confirmation sends the count back; the backend's own sentence about models appears only when
copies are kept for them; Escape and Cancel erase nothing."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import KEPT_SENTENCE, serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}


def _open_dialog(page, app_url, data, name='Ana'):
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/people/{data.person(name).id}')
    page.get_by_test_id('person-menu').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('person-menu').click()
    page.get_by_test_id('person-menu-forget').click()
    dialog = page.get_by_role('dialog', name=f'Forget {name}')
    dialog.wait_for(timeout=ACTION_TIMEOUT_MS)
    return dialog


def _non_dry_forgets(stub):
    return [b for m, p, b in stub.calls if p.endswith('/forget') and not b['dry_run']]


def test_the_dialog_shows_the_served_counts_before_anything_is_erased(stub, page, app_url):
    data = serve_people(stub)
    ana = data.person('Ana')
    dialog = _open_dialog(page, app_url, data)
    counts = dialog.get_by_test_id('forget-counts')
    expect(counts).to_contain_text('Faces erased')
    expect(counts).to_contain_text(f'{len(ana.faces):,}')
    expect(counts).to_contain_text(f'{ana.photo_count:,}')
    expect(counts).to_contain_text('Smart album rules that use this person')
    expect(dialog.get_by_role('button', name='Forget Ana')).to_be_enabled()
    assert _non_dry_forgets(stub) == []
    assert any(b['dry_run'] for m, p, b in stub.calls if p.endswith('/forget'))


def test_the_model_sentence_shows_only_when_copies_are_kept(stub, page, app_url):
    data = serve_people(stub, kept_photos=5)
    dialog = _open_dialog(page, app_url, data)
    expect(dialog.get_by_test_id('forget-kept')).to_have_text(KEPT_SENTENCE)


def test_no_model_sentence_when_nothing_is_kept(stub, page, app_url):
    data = serve_people(stub)
    dialog = _open_dialog(page, app_url, data)
    expect(dialog.get_by_test_id('forget-counts')).to_be_visible()
    expect(dialog.get_by_test_id('forget-kept')).to_have_count(0)


def test_confirming_sends_the_count_and_leaves_for_the_people_list(stub, page, app_url):
    data = serve_people(stub)
    ana = data.person('Ana')
    n_faces = len(ana.faces)
    dialog = _open_dialog(page, app_url, data)
    dialog.get_by_role('button', name='Forget Ana').click()
    expect(page.get_by_text(f'Ana is being forgotten: {n_faces} faces erased')).to_be_visible()
    page.wait_for_url(f'**{LIBRARY_URL}/people')
    assert _non_dry_forgets(stub) == [{'dry_run': False, 'confirm_count': n_faces}]
    assert data.forgotten == [ana.id]
    page.get_by_test_id('person-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(
        page.get_by_test_id('person-tile').locator('a span.truncate').filter(has_text='Ana')
    ).to_have_count(0)


def test_cancel_and_escape_erase_nothing_and_return_focus(stub, page, app_url):
    data = serve_people(stub)
    dialog = _open_dialog(page, app_url, data)
    dialog.get_by_role('button', name='Cancel').click()
    expect(page.get_by_role('dialog')).to_have_count(0)
    page.get_by_test_id('person-menu').click()
    page.get_by_test_id('person-menu-forget').click()
    page.get_by_role('dialog', name='Forget Ana').wait_for()
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog')).to_have_count(0)
    assert _non_dry_forgets(stub) == []
    expect(page.get_by_test_id('person-menu')).to_be_focused()


def test_a_failed_count_shows_the_reason_and_cannot_be_confirmed(stub, page, app_url):
    data = serve_people(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/people/{data.person("Ana").id}')
    page.get_by_test_id('person-menu').wait_for(timeout=ACTION_TIMEOUT_MS)
    stub.on(
        'POST',
        r'/forget$',
        (503, {'detail': 'The faces could not be counted. Try again in a moment.'}),
    )
    page.get_by_test_id('person-menu').click()
    page.get_by_test_id('person-menu-forget').click()
    dialog = page.get_by_role('dialog', name='Forget Ana')
    expect(dialog.get_by_test_id('forget-error')).to_have_text(
        'The faces could not be counted. Try again in a moment.'
    )
    expect(dialog.get_by_role('button', name='Forget Ana')).to_be_disabled()
    assert _non_dry_forgets(stub) == []


@pytest.mark.parametrize('width', [1440, 430])
def test_a_failed_forget_says_why_inside_the_dialog_above_its_buttons(stub, page, app_url, width):
    data = serve_people(stub)
    dialog = _open_dialog(page, app_url, data)
    page.set_viewport_size({'width': width, 'height': 900})
    expect(dialog.get_by_test_id('forget-counts')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    sentence = 'The faces could not be erased. Nothing was changed; try again in a moment.'
    stub.on('POST', r'/forget$', (503, {'detail': sentence}))
    dialog.get_by_role('button', name='Forget Ana').click()
    error = dialog.get_by_role('alert').filter(has_text=sentence)
    expect(error).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    box = error.bounding_box()
    confirm = dialog.get_by_role('button', name='Forget Ana').bounding_box()
    assert box['y'] + box['height'] <= confirm['y'], (box, confirm)
    expect(dialog).to_be_visible()
    expect(dialog.get_by_role('button', name='Forget Ana')).to_be_enabled()
