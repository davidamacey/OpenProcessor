"""The audit tooling's tests of the states a person really sees (held and failed reads, missing
originals, confirmations, capped totals), the stubs a press reaches, and the pictures and checks.

No app: the views' real stubs answer on a fixture origin, so a failure here is the tool's.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from audit_support import CLEAN, ICON, SITE, failures_of, media_matches, serve_site


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')
press_controls = importlib.import_module('press_controls')
states = importlib.import_module('states')


# ---- the states a person really sees: held and failed reads (UX-T3 A1, A4, A5)


def answer_of(page, path: str) -> tuple[int, str]:
    """What the page's fetch of `path` gets, on a page whose own address is served."""
    return page.evaluate(
        'async (p) => { const r = await fetch(p); return [r.status, await r.text()]; }', path
    )


def open_served_state(page, view_id: str, state_name: str):
    """The real stub of `view_id`'s `state_name` on a fixture origin; the page answers its own `/`."""
    serve_site(page, {'/': '<main>fixture</main>'})
    page.goto(f'{SITE}/')
    stub = states.load('harness.stub').Stub(page)
    view = {v.id: v for v in states.all_views()}[view_id]
    view.state(state_name).serve(stub)
    return stub


def test_a_failed_read_says_what_failed_and_what_to_do_not_the_word_failed(page):
    stub = open_served_state(page, 'library-duplicates', 'failed')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/p/near_duplicates/groups')
    assert status == 500
    detail = json.loads(body)['detail']
    assert detail != 'failed'
    assert 'could not be read' in detail
    assert 'Try again' in detail


def test_the_projects_page_own_list_read_fails_in_the_failed_state_and_the_root_read_is_served(
    page,
):
    # The root load reads the list bare and must succeed or the page never mounts; the page's own
    # read carries a query and is the one that fails.
    stub = open_served_state(page, 'projects', 'failed')
    assert answer_of(page, f'{stub.api_prefix}/projects')[0] == 200
    status, body = answer_of(page, f'{stub.api_prefix}/projects?limit=50')
    assert status == 500
    assert 'could not be read' in json.loads(body)['detail']


def test_the_projects_page_own_list_read_is_served_in_full_and_held_in_loading(page):
    stub = open_served_state(page, 'projects', 'full')
    own = f'{stub.api_prefix}/projects?limit=50'
    assert answer_of(page, f'{stub.api_prefix}/projects')[0] == 200
    assert answer_of(page, own)[0] == 200
    page.unroute_all()
    stub = open_served_state(page, 'projects', 'loading')
    assert answer_of(page, f'{stub.api_prefix}/projects')[0] == 200
    held = page.evaluate(
        """async (p) => {
          const ctl = new AbortController();
          setTimeout(() => ctl.abort(), 700);
          try { await fetch(p, { signal: ctl.signal }); return 'answered'; } catch { return 'held'; }
        }""",
        own,
    )
    assert held == 'held'


@pytest.mark.parametrize(
    ('view_id', 'path', 'subject'),
    [
        ('library-person', 'library/people/person-000', 'person'),
        ('library-person-faces', 'library/people/person-000/faces', 'faces'),
        ('library-person-review', 'library/people/person-000/suggestions', 'suggestions'),
    ],
)
def test_each_people_failure_names_its_own_subject(page, view_id, path, subject):
    stub = open_served_state(page, view_id, 'failed')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/holiday/{path}')
    assert status == 500
    detail = json.loads(body)['detail']
    assert subject in detail
    assert 'people' not in detail


# ---- more states: the missing original, the File section, confirmations, capped totals (A2, A3, A6, A7, A13)


def view_of(view_id: str):
    return {v.id: v for v in states.all_views()}[view_id]


def test_the_orphan_photo_is_served_as_a_missing_original_and_the_others_as_present(page):
    bundles = states.load('library.bundles_stub')
    stub = open_served_state(page, 'library-photo-orphan-file', 'full')
    data = states.load('library.stub_data')
    first = data.photo_id('2024-12', bundles.ORPHAN)
    other = data.photo_id('2024-12', bundles.RAW)
    served = f'{data.LIBRARY_PREFIX}/library/photos'
    assert json.loads(answer_of(page, f'{served}/{first}')[1])['source_state'] == 'missing'
    assert json.loads(answer_of(page, f'{served}/{other}')[1])['source_state'] == 'present'
    assert stub.handler_errors == []


@pytest.mark.parametrize(
    'view_id', ['library-photo-raw', 'library-photo-bundle-files', 'library-photo-orphan-file']
)
def test_the_file_section_of_a_bundle_photo_has_a_state_scrolled_to_it(view_id):
    state = view_of(view_id).state('files')
    assert state is not None
    assert state.reveal is not None


def test_the_refused_send_waits_for_the_served_sentence_not_the_check_skeleton():
    from unittest.mock import MagicMock

    fake = MagicMock()
    view_of('library-send-to-project').state('failed').reveal(fake)
    assert fake.get_by_test_id.call_args_list[-1].args == ('send-error',)


def test_the_confirmation_views_are_registered_once_each():
    ids = [v.id for v in states.all_views()]
    assert len(ids) == len(set(ids))
    for wanted in (
        'library-trash-empty-confirm',
        'library-trash-emptied',
        'library-trash-restored',
        'library-person-forget-busy',
        'library-person-forget-failed',
        'library-album-delete',
        'library-album-edit',
        'library-keyword-menu',
        'library-keyword-new',
        'library-smart-album-delete',
        'library-search-selecting',
    ):
        assert wanted in ids


class RecordedRoute:
    def __init__(self, body: dict):
        self.request = type('Req', (), {'post_data_json': body})()
        self.done: list[str] = []

    def fallback(self):
        self.done.append('fallback')

    def fulfill(self, **kw):
        self.done.append(f'{kw["status"]}:{kw["body"]}')


def test_forgetting_counts_are_the_stubs_own_and_the_erasure_is_held_or_refused():
    confirm_views = importlib.import_module('confirm_views')
    dry = RecordedRoute({'dry_run': True})
    confirm_views.forget_answer(hold=False)(dry)
    assert dry.done == ['fallback']
    held = RecordedRoute({'dry_run': False})
    confirm_views.forget_answer(hold=True)(held)
    assert held.done == []
    refused = RecordedRoute({'dry_run': False})
    confirm_views.forget_answer(hold=False)(refused)
    assert refused.done[0].startswith('500:') and 'Try again' in refused.done[0]
    assert view_of('library-person-forget-busy').state('loading')
    assert view_of('library-person-forget-failed').state('failed').quiet


@pytest.mark.parametrize('view_id', ['library-hidden', 'library-archived', 'library-smart-album'])
def test_the_many_state_of_a_photo_list_serves_a_capped_total_and_full_does_not(page, view_id):
    data = states.load('library.stub_data')
    query = '?bucket=2024-12&limit=5'
    path = f'{data.LIBRARY_PREFIX}/library/timeline/photos{query}'
    open_served_state(page, view_id, 'many')
    many = json.loads(answer_of(page, path)[1])
    assert many['total_capped'] is True
    page.unroute_all()
    open_served_state(page, view_id, 'full')
    assert json.loads(answer_of(page, path)[1])['total_capped'] is False


# ---- the library stubs answer every address a press can reach (A11)


def post_status(page, path: str) -> int:
    return page.evaluate(
        "async (p) => (await fetch(p, {method: 'POST', headers: {'content-type': "
        "'application/json'}, body: JSON.stringify({selection: null, destination: 'x'})})).status",
        path,
    )


def test_the_library_stubs_serve_what_a_press_on_a_photo_album_person_or_track_opens(page):
    serve_site(page, {'/': '<main>fixture</main>'})
    page.goto(f'{SITE}/')
    stub = states.load('harness.stub').Stub(page)
    states.baseline.serve_library_family(stub)
    data = states.load('library.stub_data')
    base = data.LIBRARY_PREFIX
    photo = data.photo_id('2024-12', 3)
    detail = json.loads(answer_of(page, f'{base}/library/photos/{photo}')[1])
    # The links of a served photo lead to a served album and person.
    faces_photo = detail['albums'][0]['album_id']
    assert answer_of(page, f'{base}/library/albums/{faces_photo}')[0] == 200
    for path in (
        f'{base}/library/photos/along-3',
        f'{base}/library/photos/along-3/neighbours',
        f'{base}/library/photos/by_content/{photo}',
        f'{base}/library/tracks/trk-2',
        f'{base}/library/people/person-000',
    ):
        assert answer_of(page, path)[0] == 200, path
    assert json.loads(answer_of(page, f'{base}/library/tracks/trk-2')[1])['track_id'] == 'trk-2'
    assert post_status(page, f'{base}/library/sidecars/export') == 202
    assert answer_of(page, f'{base}/jobs/job-sidecars')[0] == 200
    assert stub.handler_errors == []
    assert stub.unhandled == []


# ---- what the pictures and checks show (A8, A9, A10, A12)


def png_height(path: Path) -> int:
    import struct

    return struct.unpack('>I', path.read_bytes()[20:24])[0]


def test_a_picture_shows_the_whole_of_a_scroll_container_not_only_the_window(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<div style="height:600px;overflow-y:auto"><div style="height:3000px">tall</div></div>'
    )
    out = tmp_path / 'tall.png'
    collect_controls.capture_whole(page, out)
    assert png_height(out) >= 3000
    assert page.viewport_size == {'width': 800, 'height': 600}


def test_a_page_with_no_scroll_container_is_pictured_at_the_window(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content('<p>short</p>')
    out = tmp_path / 'short.png'
    collect_controls.capture_whole(page, out)
    assert png_height(out) == 600


def test_the_picture_waits_for_slow_images(page):
    held = []
    serve_site(page, {'/': '<img src="/img.svg" width="4" height="4">'})

    def hold(route):
        held.append(route)

    page.route(f'{SITE}/img.svg', hold)  # later routes win
    page.goto(f'{SITE}/', wait_until='commit')
    page.wait_for_function('() => document.images.length === 1')
    assert page.evaluate('() => document.images[0].complete') is False
    held[0].fulfill(
        status=200,
        content_type='image/svg+xml',
        body='<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>',
    )
    collect_controls.settle_images(page)
    assert page.evaluate('() => document.images[0].complete') is True


def test_a_keyboard_focus_picture_names_the_control_that_took_focus(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content('<main><button style="width:80px;height:32px">First</button></main>')
    out = tmp_path / 'focus.png'
    described = collect_controls.capture_focus(page, out)
    assert described is not None and 'First' in described
    assert out.stat().st_size > 0


def test_a_page_with_nothing_to_focus_has_no_focus_picture(page, tmp_path):
    page.set_content('<p>text</p>')
    assert collect_controls.capture_focus(page, tmp_path / 'none.png') is None


def test_a_primary_button_under_44_px_is_reported_at_430_only(page):
    small = '<button class="btn-primary" style="width:90px;height:32px">Save</button>'
    assert any('main act' in f for f in failures_of(page, small, 430))
    assert not any('main act' in f for f in failures_of(page, small, 1440))
    big = '<button class="btn-primary" style="width:90px;height:44px">Save</button>'
    assert not any('main act' in f for f in failures_of(page, big, 430))
    plain = '<button style="width:90px;height:32px">Cancel</button>'
    assert not any('main act' in f for f in failures_of(page, plain, 430))


def test_a_link_that_is_most_of_a_row_is_judged_as_the_row(page):
    row = '<ul><li style="box-sizing:border-box;height:48px;padding:12px"><a href="/x" style="display:inline">Holiday 2019</a></li></ul>'
    page.set_viewport_size({'width': 430, 'height': 800})
    page.set_content(row)
    (link,) = collect_controls.inspect_page(page)['controls']
    assert link['inline_link'] is False
    assert link['height'] == 48
    prose = '<p>A long sentence that mentions <a href="/x">one thing</a> among many other words in it.</p>'
    page.set_content(prose)
    (link,) = collect_controls.inspect_page(page)['controls']
    assert link['inline_link'] is True


def test_a_control_that_shows_only_on_hover_is_reported(page):
    html = '<button style="width:80px;height:32px;opacity:0">Delete</button>'
    assert any('visible only on hover' in f for f in failures_of(page, html))
    assert not any('visible only on hover' in f for f in failures_of(page, CLEAN))


def test_a_control_that_also_shows_on_focus_is_not_hover_only(page):
    # The photo-tile check of a grid shows on hover and on keyboard focus (and always on touch):
    # a keyboard user reaches it, so it is not a hover-only control.
    html = (
        '<style>.chk{opacity:0;transition:opacity 150ms}.chk:hover,.chk:focus-visible,'
        '.tile:focus-within .chk{opacity:1}</style>'
        '<div class="tile"><button class="chk" aria-label="Select" title="Select"'
        ' style="width:44px;height:44px">o</button></div>'
    )
    assert not any('visible only on hover' in f for f in failures_of(page, html))


# ---- UX-T4: what the audit tooling measured wrongly or missed (T1 to T13)


def test_the_phone_width_pass_emulates_touch_and_the_desktop_pass_does_not(page):
    # T3: a control shown only under `@media (hover: none)` is there on a phone.
    assert media_matches(page, 430, '(hover: none)') is True
    assert media_matches(page, 430, '(pointer: coarse)') is True
    assert media_matches(page, 1440, '(hover: hover)') is True
    assert media_matches(page, 1440, '(hover: none)') is False


def test_no_light_scheme_is_offered_until_the_app_has_one(page):
    # T1: the pictures are dark only, so the browser is never asked for a light scheme.
    assert media_matches(page, 1440, '(prefers-color-scheme: dark)') is True
    assert media_matches(page, 430, '(prefers-color-scheme: light)') is False


def test_the_hit_area_of_a_pseudo_element_counts_as_the_targets_size(page):
    # T4: a 16 px chip button whose ::after stretches the hit area to 32 px is a 32 px target.
    html = (
        '<style>.x{position:absolute;left:50px;top:50px;width:16px;height:16px;padding:0;border:0}'
        '.x::after{content:"";position:absolute;inset:-8px}</style>'
        '<div style="padding:30px"><button class="x" aria-label="Remove" title="Remove">'
        f'{ICON}</button></div>'
    )
    found = failures_of(page, html)
    assert not [f for f in found if 'under 24' in f]
    (button,) = collect_controls.inspect_page(page)['controls']
    # Hit testing rounds a pixel at the edge, so the reach is the box widened by 8 px a side, +-1.
    assert 32 <= button['width'] <= 33 and 32 <= button['height'] <= 33


def test_a_small_button_with_no_pseudo_element_is_still_small(page):
    html = '<div style="padding:30px"><button aria-label="Remove" title="Remove" style="width:16px;height:16px">x</button></div>'
    assert any('under 24' in f for f in failures_of(page, html))


REPLACED = """
<main>
  <div id="host"><button id="b">Select all</button> <button id="c">Empty trash</button></div>
  <script>
    document.getElementById('b').onclick = () => {
      document.getElementById('host').innerHTML =
        '<button id="b2">Selected</button> <button id="c2" onclick="this.textContent = 1 + 1">Empty trash</button>';
    };
  </script>
</main>
"""


def test_a_control_the_page_drew_again_is_found_again_and_pressed(page):
    # T5: pressing "Select all" re-draws the toolbar; "Empty trash" is then a new element.
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(REPLACED)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    trash = records['Empty trash']
    assert trash['skipped'] == ''
    assert trash['changed'] is True


def test_a_control_that_is_really_gone_is_skipped_with_that_reason(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(
        '<main><button onclick="document.getElementById(\'gone\').remove()">Remove</button>'
        '<button id="gone">Vanishing</button></main>'
    )
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert 'gone' in records['Vanishing']['skipped']


LATE_IMAGE = (
    '<main><div id="host"></div></main><script>setTimeout(() => {'
    'const i = new Image(); i.src = "/late.svg"; i.width = 4; i.height = 4;'
    'document.getElementById("host").append(i); }, 100);</script>'
)


def test_the_picture_waits_for_an_image_the_page_adds_after_it_looked(page):
    # T6: the count of images was zero when the old wait looked, so it returned at once.
    serve_site(page, {'/': LATE_IMAGE})

    def slow(route):
        page.wait_for_timeout(600)
        route.fulfill(
            status=200,
            content_type='image/svg+xml',
            body='<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>',
        )

    page.route(f'{SITE}/late.svg', slow)
    page.goto(f'{SITE}/')
    collect_controls.settle_images(page)
    assert page.evaluate('() => document.images.length === 1 && document.images[0].complete')


def test_the_picture_loads_images_the_page_would_load_only_when_scrolled_to(page):
    serve_site(
        page,
        {
            '/': '<div style="height:5000px"></div><img loading="lazy" src="/low.svg" width="4" height="4">',
            '/low.svg': '',
        },
    )
    page.route(
        f'{SITE}/low.svg',
        lambda r: r.fulfill(
            status=200,
            content_type='image/svg+xml',
            body='<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>',
        ),
    )
    page.set_viewport_size({'width': 800, 'height': 600})
    page.goto(f'{SITE}/')
    collect_controls.settle_images(page)
    assert page.evaluate('() => document.images[0].complete && document.images[0].naturalWidth')


def test_the_route_option_can_be_given_more_than_once_and_keeps_every_match():
    # T7: one run can shoot `library` and `projects`.
    views = [
        states.View('library-a', '/p/x/library', ()),
        states.View('projects', '/projects', ()),
        states.View('settings', '/settings', ()),
    ]
    args = collect_controls.parse_args('d', ['out', '--route', 'library', '--route', 'projects'])
    assert args.route == ['library', 'projects']
    assert [v.id for v in states.select(views, args.route)] == ['library-a', 'projects']
    assert len(states.select(views, None)) == 3


def test_the_hidden_and_archived_many_states_hold_far_more_photos_than_full(page):
    # T8: with a capped total the list is long, not the 14 or 37 of the full state.
    data = states.load('library.stub_data')
    path = f'{data.LIBRARY_PREFIX}/library/timeline/buckets'
    for view_id, visibility in (('library-hidden', 'hidden'), ('library-archived', 'archived')):
        totals = {}
        for name in ('full', 'many'):
            open_served_state(page, view_id, name)
            body = answer_of(page, f'{path}?visibility={visibility}')[1]
            totals[name] = json.loads(body)['total']
            page.unroute_all()
        assert totals['many'] > 100 * totals['full'] / 14, (view_id, totals)


def test_the_viewer_has_a_state_for_the_open_more_menu_and_the_smart_album_pin_both_ways():
    # T9
    assert view_of('library-photo-more').state('full').reveal is not None
    pin = view_of('library-smart-album-pin')
    assert pin.state('full') is not None and pin.state('on').reveal is not None
    assert view_of('library-photo-live').state('playing').reveal is not None


def test_the_viewer_serves_a_grouped_face_state_and_an_ungrouped_face_state(page):
    # T13
    data = states.load('library.stub_data')
    detail = f'{data.LIBRARY_PREFIX}/library/photos/{data.photo_id("2024-12", 3)}'
    open_served_state(page, 'library-photo-faces', 'full')
    faces = json.loads(answer_of(page, detail)[1])['faces']
    assert len(faces) >= 2 and all(f['person_id'] for f in faces)
    page.unroute_all()
    open_served_state(page, 'library-photo-ungrouped-face', 'full')
    faces = json.loads(answer_of(page, detail)[1])['faces']
    assert [bool(f['person_id']) for f in faces] == [True, False]


DIALOG_PAGE = (
    '<main><div style="height:3000px">long</div></main>'
    '<div role="dialog" style="position:fixed;top:100px;left:100px;width:300px;height:200px;background:#fff">'
    '<button>Close</button></div>'
)


def test_a_state_with_an_open_dialog_is_pictured_at_the_window_not_8000_px(page, tmp_path):
    # T10
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<div style="height:600px;overflow-y:auto"><div style="height:5000px">tall</div></div>'
        '<div role="dialog" style="position:fixed;top:100px;left:100px;width:300px;height:200px">'
        '<button>Close</button></div>'
    )
    out = tmp_path / 'dlg.png'
    crops = collect_controls.capture_whole(page, out)
    assert png_height(out) == 600
    assert crops == []


def test_a_long_scroller_also_gets_its_top_and_its_end_at_full_size(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<div style="height:600px;overflow-y:auto"><div style="height:5000px">'
        '<p>first</p><p style="position:absolute;top:4900px">last</p></div></div>'
    )
    out = tmp_path / 'long.png'
    crops = collect_controls.capture_whole(page, out)
    assert [c.name for c in crops] == ['long-top.png', 'long-end.png']
    assert all(png_height(c) == 600 for c in crops)
    assert page.viewport_size == {'width': 800, 'height': 600}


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


def test_a_main_act_with_no_focus_ring_is_recorded_as_having_none(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<style>button{outline:none}</style><main>'
        '<button class="btn-primary" style="width:90px;height:44px">Save</button></main>'
    )
    (found,) = collect_controls.capture_focus_acts(page, tmp_path, 'full-1440')
    assert found['ring'] is False


def test_the_work_is_split_over_jobs_by_state_count_and_kept_in_order():
    # The whole audit in one run: views go to N workers, results come back in view order.
    views = [
        states.View(
            f'v{i}', '/', tuple(states.State(n, lambda _s: None) for n in 'abc'[: 1 + i % 3])
        )
        for i in range(10)
    ]
    parts = collect_controls.split_work(views, 3)
    assert sorted(i for part in parts for i in part) == list(range(10))
    sizes = [sum(len(views[i].states) for i in part) for part in parts]
    assert max(sizes) - min(sizes) <= 3
    assert collect_controls.split_work(views, 1) == [list(range(10))]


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


# ---- the chapter 2 screens: export, the training set on it, the cluster list's needs-review filter


def test_the_chapter_two_views_are_registered_once_each_with_their_states():
    ids = [v.id for v in states.all_views()]
    assert len(ids) == len(set(ids))
    names = {v: [s.name for s in view_of(v).states] for v in ids if v.startswith('export-')}
    assert {'full', 'held-out', 'empty', 'blocked', 'loading', 'failed'} <= set(
        names['export-page']
    )
    assert {'full', 'detector-off', 'left-out', 'empty', 'no-detector', 'loading', 'failed'} <= set(
        names['export-training-set-states']
    )
    for wanted in ('export-freeze-dialog', 'export-freeze-stale', 'export-run-complete'):
        assert wanted in names
    assert view_of('clusters-needs-review').path.endswith('needs_review=true')


def test_the_training_set_without_a_detector_is_served_as_none_and_the_failure_names_the_read(
    page,
):
    stub = open_served_state(page, 'export-training-set-states', 'no-detector')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/default/training_set')
    assert status == 200
    assert json.loads(body)['detectors'] == []
    page.unroute_all()
    stub = open_served_state(page, 'export-training-set-states', 'failed')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/default/training_set')
    assert status == 500
    assert 'training set could not be read' in json.loads(body)['detail']


class _FakePage:
    def on(self, *_args):
        pass


def test_the_reads_of_a_screen_a_press_opened_are_parked_and_the_views_own_stay_gaps():
    # Fail-closed for the view's own reads: only what arrived after the mark moves out.
    log = collect_controls.PageLog(_FakePage())
    log.stub_gaps.append('GET /curation/own 501')
    mark = len(log.stub_gaps)
    log.stub_gaps += ['GET /curation/memories 501', 'GET /curation/music 501']
    assert log.park_gaps(mark) == ['GET /curation/memories 501', 'GET /curation/music 501']
    assert log.stub_gaps == ['GET /curation/own 501']
    assert log.left_screen_gaps == ['GET /curation/memories 501', 'GET /curation/music 501']
    log.stub_gaps.append('GET /curation/own2 501')
    assert log.park_gaps(len(log.stub_gaps)) == []
    assert log.stub_gaps == ['GET /curation/own 501', 'GET /curation/own2 501']


def test_a_press_that_opens_another_screen_does_not_count_its_unserved_reads_as_the_views(page):
    pages = {
        '/a': """<main><a href="/b" data-testid="go" onclick="event.preventDefault();
          history.pushState({}, '', '/b');
          document.body.innerHTML = '<main><h1>Next</h1></main>';
          fetch('/curation/destination')">Go</a></main>""",
    }
    serve_site(page, pages)
    page.route(f'{SITE}/curation/**', lambda route: route.fulfill(status=501, body='{}'))
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.goto(f'{SITE}/a')
    log = collect_controls.PageLog(page)
    (record,) = press_controls.press_all(page, log)
    assert record['left_screen'] is True
    assert any('/curation/destination' in g for g in log.left_screen_gaps)
    assert not any('/curation/destination' in g for g in log.stub_gaps)
    assert record['left_screen_gaps'] == log.left_screen_gaps
