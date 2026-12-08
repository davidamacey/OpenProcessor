"""The focus ring the audit pictures on a view's main acts, on small fixture pages.

No app, no stub: each page is set as HTML, so a failure here is the tool's, not the product's.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')


FOCUS_ACTS = (
    '<style>button:focus-visible{outline:3px solid #f0f}</style><main>'
    '<button class="btn-primary" style="width:90px;height:44px">Save</button>'
    '<button class="btn-danger" style="width:90px;height:44px">Delete</button>'
    '<button style="width:90px;height:44px">Cancel</button></main>'
)


def test_the_focus_ring_is_pictured_on_each_main_act_not_only_the_first_tab_stop(page, tmp_path):
    # T2
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(FOCUS_ACTS)
    found = collect_controls.capture_focus_acts(page, tmp_path, 'full-1440')
    assert [f['control'].split(':')[0] for f in found] == ['button', 'button']
    assert [f['control'].split(': ')[1] for f in found] == ['Save', 'Delete']
    assert all((tmp_path / f['picture']).stat().st_size > 0 for f in found)
    assert [f['ring'] for f in found] == [True, True]


def test_a_view_with_no_marked_main_act_is_shown_by_the_first_controls_of_its_content(
    page, tmp_path
):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<nav><button style="width:90px;height:44px">Menu</button></nav><main>'
        '<button style="width:90px;height:44px">Open</button><a href="/x">Next</a></main>'
    )
    found = collect_controls.capture_focus_acts(page, tmp_path, 'full-1440')
    assert [f['control'].split(': ')[1] for f in found] == ['Open', 'Next']


def test_a_control_the_keyboard_cannot_reach_is_not_picked_as_a_main_act(page):
    # Tabs under 768 px keep their strip in the page, `invisible` and `inert`, beside the select that
    # replaces it: focusing such a button does nothing, so the audit recorded the previous focus.
    page.set_viewport_size({'width': 360, 'height': 600})
    page.set_content(
        '<main><div style="visibility:hidden;position:absolute;height:0;overflow:hidden" inert>'
        '<button style="width:90px;height:44px">Photos</button></div>'
        '<div inert><button style="width:90px;height:44px">Videos</button></div>'
        '<select aria-label="Kind"><option>Photos</option></select>'
        '<button style="width:90px;height:44px">Open</button></main>'
    )
    picked = page.evaluate(collect_controls.MAIN_ACTS_JS, 4)
    names = page.evaluate(
        '(ids) => ids.map((i) => document.querySelector(`[data-audit-act="${i}"]`).innerText)',
        picked,
    )
    assert names == ['Open']


def test_a_main_act_with_no_focus_ring_is_recorded_as_having_none(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<style>button{outline:none}</style><main>'
        '<button class="btn-primary" style="width:90px;height:44px">Save</button></main>'
    )
    (found,) = collect_controls.capture_focus_acts(page, tmp_path, 'full-1440')
    assert found['ring'] is False


def test_a_main_act_with_no_visible_focus_ring_is_a_failure_and_one_with_a_ring_is_not(
    page, tmp_path
):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<style>button{outline:none}.kit:focus-visible{outline:2px solid #f0f}</style><main>'
        '<button class="btn-primary kit" style="width:90px;height:44px">Save</button>'
        '<button class="btn-danger" style="width:90px;height:44px">Delete</button></main>'
    )
    acts = collect_controls.capture_focus_acts(page, tmp_path, 'full-1440')
    assert collect_controls.focus_act_failures(acts) == ['button: Delete: focus ring not visible']
