"""Which controls the press audit presses, skips or samples, on small fixture pages.

No app, no stub: each page is set as HTML, so a failure here is the tool's, not the product's.
"""

from __future__ import annotations

import importlib
import sys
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
