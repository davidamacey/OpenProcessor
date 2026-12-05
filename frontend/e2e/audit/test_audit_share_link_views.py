"""The audit's views of the public link page: the refusals it answers on purpose are declared, and the
viewer's details open on a phone, where they sit behind a toggle. No app: a fixture page."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit_support import view_of


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')

# The viewer as the app draws it: the details are beside the photo from 768 px on and behind a
# toggle below that.
VIEWER_PAGE = """
<main>
  <button data-testid="link-photo" style="width:80px;height:40px"
    onclick="document.getElementById('viewer').hidden = false">Photo</button>
  <div id="viewer" hidden>
    <button data-testid="link-viewer-details-toggle" style="width:40px;height:40px"
      onclick="document.getElementById('details').hidden = !document.getElementById('details').hidden">i</button>
    <aside id="details" data-testid="link-viewer-details" hidden>Details</aside>
  </div>
</main>
<script>
  if (window.innerWidth >= 768) document.getElementById('details').hidden = false;
</script>
"""


def _open_viewer(page, width):
    page.set_viewport_size({'width': width, 'height': 800})
    page.set_content(VIEWER_PAGE)
    view_of(states, 'share-link-key').state('viewer').reveal(page)


def test_the_viewer_step_opens_the_details_behind_the_toggle_on_a_phone(page):
    _open_viewer(page, 430)
    assert page.get_by_test_id('link-viewer-details').is_visible()


def test_the_viewer_step_leaves_the_details_beside_the_photo_alone_on_a_wide_screen(page):
    _open_viewer(page, 1440)
    assert page.get_by_test_id('link-viewer-details').is_visible()


def test_the_refusal_states_declare_the_status_they_answer_on_purpose():
    by_id = {v.id: v for v in states.all_views()}
    key, visit = by_id['share-link-key'], by_id['share-link-visit']
    assert key.state('refused').refusals == (404,)
    assert key.state('expired').refusals == (410,)
    assert visit.state('gone').refusals == (404,)
    assert key.state('refused').quiet is False
