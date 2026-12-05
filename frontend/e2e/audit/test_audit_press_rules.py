"""Which controls the press audit presses, skips or samples, on small fixture pages.

No app, no stub: each page is set as HTML, so a failure here is the tool's, not the product's.
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')
press_controls = importlib.import_module('press_controls')


def press(page, html: str) -> dict:
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(html)
    return {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}


SELECTED_ON_THE_WAY_PAGE = """
<main>
  <button style="width:140px;height:32px"
    onclick="document.querySelectorAll('[data-row]').forEach((b) =>
      b.setAttribute('aria-pressed', String(b.dataset.row === 'two')))">Pick it on the photo</button>
  <div role="group" aria-label="Choose the object">
    <button data-row="one" aria-pressed="false" disabled style="width:100px;height:32px">One</button>
    <button data-row="two" aria-pressed="false" style="width:100px;height:32px"
      onclick="document.querySelectorAll('[data-row]').forEach((b) =>
        b.setAttribute('aria-pressed', String(b === this)))">Two</button>
  </div>
</main>
"""


def test_a_row_chosen_by_an_earlier_press_is_skipped_as_already_chosen(page):
    # "Two" was unpressed when the controls were collected; pressing the photo's box chose it, so
    # by the time its own turn comes it is the chosen one and pressing it changes nothing, by design.
    records = press(page, SELECTED_ON_THE_WAY_PAGE)
    assert records['Pick it on the photo']['changed'] is True
    assert 'already chosen' in records['Two']['skipped']
    assert press_controls.press_failures(records['Two']) == []


MAP_PAGE = """
<main>
  <canvas role="region" aria-label="Map" tabindex="0" width="300" height="120"
    style="display:block;width:300px;height:120px"></canvas>
  <button style="width:100px;height:32px">Zoom in</button>
</main>
"""


def test_a_region_canvas_is_not_a_control_to_press_by_its_role(page):
    # MapLibre's canvas is role=region with tabindex 0: a surface to pan and zoom, so a press that
    # changes nothing is no finding. The rule is the role, not the screen.
    records = press(page, MAP_PAGE)
    assert 'landmark' in records['Map']['skipped']
    assert press_controls.press_failures(records['Map']) == []
    assert records['Zoom in']['skipped'] == ''


FOCUSABLE_LIST_PAGE = """
<main>
  <div role="list" aria-label="Results" tabindex="0" style="display:grid;width:300px">
    <div role="listitem" tabindex="0" aria-label="Card" style="width:100px;height:60px">
      <button aria-pressed="false" style="width:100px;height:60px"
        onclick="this.setAttribute('aria-pressed', 'true')">Select one</button>
    </div>
  </div>
</main>
"""


def test_a_focusable_list_and_its_items_are_containers_whose_controls_are_pressed(page):
    # A drag-and-drop zone makes its list a tab stop. Pressing the middle of it presses whichever
    # item lies there, then the item's own turn finds nothing left to change.
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(FOCUSABLE_LIST_PAGE)
    records = press_controls.press_all(page, collect_controls.PageLog(page))
    by_role = {r['role']: r for r in records}
    for container in ('list', 'listitem'):
        assert 'landmark' in by_role[container]['skipped']
        assert press_controls.press_failures(by_role[container]) == []
    assert by_role['button']['changed'] is True


def _controls(*kinds: tuple[str, str, int]) -> list[dict]:
    out: list[dict] = []
    for element, role, count in kinds:
        for _ in range(count):
            out.append(
                {'audit_id': len(out), 'element': element, 'role': role, 'name': f'n{len(out)}'}
            )
    return out


def test_repeats_of_one_kind_keep_the_first_three_and_the_last_to_press():
    controls = _controls(('a[card]', 'link', 10))
    sampled = press_controls.sampled_repeats(controls)
    assert sorted(sampled) == [3, 4, 5, 6, 7, 8]
    assert set(sampled.values()) == {0}


def test_a_kind_of_four_or_fewer_is_all_pressed():
    assert press_controls.sampled_repeats(_controls(('a[card]', 'link', 4))) == {}
    assert sorted(press_controls.sampled_repeats(_controls(('a[card]', 'link', 5)))) == [3]


def test_a_class_descriptor_or_another_role_makes_no_kind():
    # a sidebar's links share a class name but go to different screens; none is a repeat
    controls = _controls(('a.flex', 'link', 22), ('a[card]', 'link', 9), ('a[card]', 'button', 2))
    sampled = press_controls.sampled_repeats(controls)
    assert all(
        controls[p]['element'] == 'a[card]' and controls[p]['role'] == 'link' for p in sampled
    )
    assert len(sampled) == 5
    assert set(sampled.values()) == {22}


def test_two_kinds_are_sampled_each_by_its_own_first():
    controls = _controls(('a[card]', 'link', 6)) + _controls(('a[tile]', 'link', 6))
    for i, c in enumerate(controls):
        c['audit_id'] = i
    sampled = press_controls.sampled_repeats(controls)
    assert {sampled[p] for p in (3, 4)} == {0}
    assert {sampled[p] for p in (9, 10)} == {6}


LIST_PAGE = """
<main>
  <ul style="list-style:none;padding:0">
    {cards}
  </ul>
  <button style="width:100px;height:32px" onclick="this.textContent='Pressed'">Act</button>
</main>
"""


def test_a_long_list_is_sampled_in_the_records_never_dropped(page):
    cards = ''.join(
        f'<li><a data-testid="card" href="#c{i}" style="display:block;width:120px;height:32px">'
        f'Card {i}</a></li>'
        for i in range(10)
    )
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(LIST_PAGE.format(cards=cards))
    records = press_controls.press_all(page, collect_controls.PageLog(page))
    assert len(records) == 11
    by_name = {r['name']: r for r in records}
    pressed = [n for n, r in by_name.items() if r['skipped'] == '']
    assert pressed == ['Card 0', 'Card 1', 'Card 2', 'Card 9', 'Act']
    assert by_name['Card 5']['skipped'] == 'sampled: same kind as 0'
    assert press_controls.press_failures(by_name['Card 5']) == []
    assert press_controls.budget_failures(records, 240) == []


def test_the_sampled_count_reaches_the_progress_line_and_is_absent_when_none():
    entry = {'view': 'v', 'state': 'full', 'width': 430, 'failures': [], 'sampled': 6}
    assert (
        collect_controls.progress_line(entry, 12.4)
        == 'v/full at 430 px: 0 failures, 6 sampled, 12 s\n'
    )
    entry['sampled'] = 0
    assert collect_controls.progress_line(entry, 12.4) == 'v/full at 430 px: 0 failures, 12 s\n'


class _FakePage:
    """A page whose dialog closes on Escape and whose focus is on the body or on a control."""

    def __init__(self, focus_on_control: bool) -> None:
        self.focus_on_control = focus_on_control
        self.keyboard = self

    def press(self, _key: str) -> None:
        pass

    def wait_for_function(self, script: str, arg=None, timeout: int = 0) -> None:
        if 'querySelectorAll' in script:
            return  # the dialog count check: closed
        # Only the "any control" check can pass; the opener and its twin are not on this page.
        if 'documentElement' not in script or not self.focus_on_control:
            raise collect_controls.PlaywrightError('timeout')

    def evaluate(self, script: str, arg=None) -> bool:
        return 'documentElement' in script and self.focus_on_control


class _FakeTarget:
    """The opener, gone from the page."""

    def __init__(self, page: _FakePage) -> None:
        self.page = page

    def element_handle(self, timeout: int = 0):
        return None


def _closed_record(left_screen: bool, focus_on_control: bool) -> dict:
    page = _FakePage(focus_on_control)
    record = {'left_screen': left_screen, 'closed_on_escape': None, 'focus_returned': None}
    press_controls._close_with_escape(page, _FakeTarget(page), record, 0, {})
    return record


def test_after_leaving_the_screen_focus_on_any_control_counts_as_returned():
    # The opener is on the screen left behind; the destination's own dialog cannot return to it.
    record = _closed_record(left_screen=True, focus_on_control=True)
    assert record['focus_returned'] is True


def test_after_leaving_the_screen_focus_on_the_page_is_still_a_failure():
    record = _closed_record(left_screen=True, focus_on_control=False)
    assert record['focus_returned'] is False
    failing = {
        'role': 'link',
        'element': 'a',
        'name': 'Go',
        'skipped': '',
        'changed': True,
        'left_screen': True,
        'destination_loaded': True,
        'dialog_opened': True,
        'closed_on_escape': True,
        'focus_returned': False,
        'new_log_failures': [],
    }
    assert any('focus does not return' in f for f in press_controls.press_failures(failing))


def test_on_the_same_screen_focus_on_another_control_is_not_the_opener():
    record = _closed_record(left_screen=False, focus_on_control=True)
    assert record['focus_returned'] is False


OPEN_SECTION_PAGE = """
<main>
  <details open>
    <summary style="height:32px">Schedule and what is copied</summary>
    <label><input type="checkbox"> Back up on schedule</label>
    <label>Hour <input type="number" value="3"></label>
    <label><input type="checkbox"> Photos you uploaded</label>
    <button style="width:100px;height:32px" onclick="this.textContent = 'Saved'">Save</button>
  </details>
</main>
"""


def test_pressing_the_heading_of_an_open_section_leaves_its_controls_there_to_press(page):
    # The heading of a section that starts open collapses it when pressed, and every control
    # collected from inside was then skipped as "covered" after a five second wait.
    records = press(page, OPEN_SECTION_PAGE)
    assert records['Schedule and what is copied']['changed']
    assert page.locator('details').evaluate('(d) => d.open') is True
    for name in ('Back up on schedule', 'Photos you uploaded', 'Save'):
        assert records[name]['skipped'] == '', name
        assert records[name]['changed'], name


def test_a_control_an_earlier_press_hid_is_skipped_as_hidden_at_once(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(
        '<main><button style="width:140px;height:32px" '
        'onclick="document.getElementById(\'gone\').hidden = true">Hide it</button>'
        '<button id="gone" style="width:100px;height:32px">Gone</button></main>'
    )
    started = time.monotonic()
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert records['Gone']['skipped'].startswith('hidden')
    assert time.monotonic() - started < press_controls.DESTINATION_WAIT_MS / 1000
