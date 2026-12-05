"""The administrator's users and audit log, the locked folder and the usage meter, in a real
browser against the stub: what the screens show is what the stub serves, and what they send is what
the wire models take. Every view is taken at 1440 and 430 px for the UX hand-over."""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fixtures.wire import (
    admin_owner,
    admin_user,
    admin_users_page,
    audit_event,
    audit_page,
    elevation,
    library_model,
    session_info,
    usage_view,
    user_self,
)
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled, wait_for_paint
from playwright.sync_api import expect
from test_ingest import _base_ingest_stubs


# The library stubs are imported by plain name, as the tests of that folder do.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'library'))
from stub_data import LIBRARY_URL, photo_id, tile
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = [pytest.param(DESKTOP, id='1440'), pytest.param(NARROW, id='430')]
NO_CONTENT = (204, '', 'text/plain')
LINK = 'https://photos.example.test:5184/setup/abc123'


@pytest.fixture
def shot(page, screenshots_dir):
    """`shot('name')` saves a full-page picture of the current view when `--screenshots-dir` is
    given (the UX hand-over); the file name says the width."""

    def take(name: str) -> None:
        if screenshots_dir is None:
            return
        width = page.viewport_size['width'] if page.viewport_size else 0
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        wait_for_paint(page)
        page.screenshot(path=str(screenshots_dir / f'{name}_{width}.png'), full_page=True)

    return take


def _no_sideways_scroll(page) -> None:
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 1


class Users:
    """A stateful list of the server's people, with the writes recorded."""

    def __init__(self, stub, rows=None) -> None:
        self.rows = rows or [
            admin_owner(),
            admin_user(user_id='u2', display_name='Ben', email='ben@example.test'),
        ]
        self.created = None
        self.patched: list[tuple[str, dict]] = []
        self.deleted: list[str] = []
        self.restored: list[str] = []
        self.links: list[str] = []
        self.sessions_revoked: list[str] = []
        self.roots_put: list[tuple[str, dict]] = []
        stub.on('GET', r'/admin/users(\?|$)', self._list)
        stub.on('POST', r'/admin/users$', self._create)
        stub.on('PATCH', r'/admin/users/([^/]+)$', self._patch)
        stub.on('DELETE', r'/admin/users/([^/]+)$', self._delete)
        stub.on('POST', r'/admin/users/([^/]+)/restore$', self._restore)
        stub.on('POST', r'/admin/users/([^/]+)/setup_link$', self._link)
        stub.on('GET', r'/admin/users/([^/]+)/sessions(\?|$)', self._sessions)
        stub.on('POST', r'/admin/users/([^/]+)/sessions/revoke$', self._revoke)
        stub.on('GET', r'/admin/source_roots$', self._roots)
        stub.on('PUT', r'/admin/users/([^/]+)/source_roots$', self._put_roots)

    def _row(self, user_id):
        return next(r for r in self.rows if r['user_id'] == user_id)

    def _list(self, request, match):
        return admin_users_page(self.rows)

    def _create(self, request, match):
        self.created = json.loads(request.post_data)
        row = admin_user(
            user_id='u3',
            email=self.created['email'],
            display_name=self.created['display_name'],
            state='pending',
            state_label='Waiting to set up',
            quota_bytes=self.created['quota_bytes'],
            used_bytes=0,
            library_count=0,
            photo_count=0,
            source_roots=[],
        )
        self.rows = [*self.rows, row]
        return library_model('AdminUserCreated', user=row, setup_link=LINK)

    def _patch(self, request, match):
        body = json.loads(request.post_data)
        self.patched.append((match.group(1), body))
        row = self._row(match.group(1))
        if 'state' in body:
            row['state'] = body['state']
            row['state_label'] = 'Disabled' if body['state'] == 'disabled' else 'Active'
        return row

    def _delete(self, request, match):
        self.deleted.append(match.group(1))
        row = self._row(match.group(1))
        row.update(state='deleting', state_label='Being deleted', delete_after='2026-12-08')
        return row

    def _restore(self, request, match):
        self.restored.append(match.group(1))
        row = self._row(match.group(1))
        row.update(state='active', state_label='Active', delete_after=None)
        return row

    def _link(self, request, match):
        self.links.append(match.group(1))
        return library_model('SetupLinkAnswer', setup_link=LINK)

    def _sessions(self, request, match):
        return {
            'sessions': [library_model('SessionView', session_id='s1', current=False)],
            'next_cursor': None,
        }

    def _revoke(self, request, match):
        self.sessions_revoked.append(match.group(1))
        return NO_CONTENT

    def _roots(self, request, match):
        return {
            'roots': [
                {'root_name': 'family', 'label': 'family', 'granted_count': 1},
                {'root_name': 'work', 'label': 'work', 'granted_count': 0},
            ]
        }

    def _put_roots(self, request, match):
        self.roots_put.append((match.group(1), json.loads(request.post_data)))
        return NO_CONTENT


def _open_users(stub, page, app_url, viewport):
    page.set_viewport_size(viewport)
    users = Users(stub)
    page.goto(f'{app_url}/admin/users')
    page.get_by_test_id('user-u2').wait_for(timeout=ACTION_TIMEOUT_MS)
    return users


def _row_menu(page, user_id, item):
    page.get_by_test_id(f'user-{user_id}').get_by_test_id('user-more').click()
    page.get_by_test_id(item).click()


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_users_list_shows_the_served_rows_and_the_owner_is_protected(
    stub, page, app_url, viewport, shot
):
    users = _open_users(stub, page, app_url, viewport)
    expect(page.get_by_role('heading', name='Users')).to_be_visible()
    expect(page.get_by_test_id('user-u2')).to_contain_text('ben@example.test')
    expect(page.get_by_test_id('user-u2')).to_contain_text('48.0 GB')
    expect(
        page.get_by_test_id(f'user-{users.rows[0]["user_id"]}').get_by_test_id('user-more')
    ).to_have_count(0)
    _no_sideways_scroll(page)
    shot('users_list')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_add_a_user_and_copy_the_setup_link(stub, page, app_url, viewport, shot):
    users = _open_users(stub, page, app_url, viewport)
    page.context.grant_permissions(['clipboard-read', 'clipboard-write'])
    page.get_by_test_id('user-add').click()
    dialog = page.get_by_role('dialog', name='Add a user')
    dialog.get_by_label('Name').fill('Cleo')
    dialog.get_by_label('Email').fill('cleo@example.test')
    dialog.get_by_label('Space in GB').fill('100')
    shot('users_add_dialog')
    with expect_handled(page, lambda r: r.method == 'POST' and r.url.endswith('/admin/users')):
        dialog.get_by_role('button', name='Add user').click()
    assert users.created == {
        'email': 'cleo@example.test',
        'display_name': 'Cleo',
        'role': 'user',
        'quota_bytes': 100_000_000_000,
        'require_passkey': False,
    }
    shown = page.get_by_role('dialog', name='Setup link for Cleo')
    expect(shown.get_by_test_id('setup-link')).to_have_text(LINK, timeout=ACTION_TIMEOUT_MS)
    expect(shown.get_by_test_id('setup-link-warning')).to_contain_text('shown once')
    shot('users_link_shown')
    shown.get_by_test_id('setup-link-copy').click()
    expect(page.get_by_text('Link copied')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('navigator.clipboard.readText()') == LINK
    shown.get_by_role('button', name='Done').click()
    expect(page.get_by_role('dialog')).to_have_count(0)
    # The link is not on the page any more, and the list that follows never had it.
    assert LINK not in page.content()
    page.get_by_test_id('user-u3').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('user-u3')).to_contain_text('Waiting to set up')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_disable_then_enable_a_user(stub, page, app_url, viewport, shot):
    users = _open_users(stub, page, app_url, viewport)
    _row_menu(page, 'u2', 'user-disable')
    expect(page.get_by_test_id('user-u2')).to_contain_text('Disabled', timeout=ACTION_TIMEOUT_MS)
    assert users.patched == [('u2', {'state': 'disabled'})]
    shot('users_disabled')
    _row_menu(page, 'u2', 'user-enable')
    expect(page.get_by_test_id('user-u2')).to_contain_text('Active', timeout=ACTION_TIMEOUT_MS)
    assert users.patched[-1] == ('u2', {'state': 'active'})


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_delete_a_user_with_the_served_counts_then_cancel_the_deletion(
    stub, page, app_url, viewport, shot
):
    users = _open_users(stub, page, app_url, viewport)
    _row_menu(page, 'u2', 'user-delete')
    counts = page.get_by_test_id('delete-counts')
    expect(counts).to_contain_text('2 libraries')
    expect(counts).to_contain_text('12,400 photos')
    shot('users_delete_ask')
    page.get_by_role('dialog').get_by_role('button', name='Delete user').click()
    date = page.get_by_test_id('delete-date')
    expect(date).to_contain_text('Dec 8, 2026', timeout=ACTION_TIMEOUT_MS)
    assert users.deleted == ['u2']
    shot('users_delete_scheduled')
    page.get_by_test_id('delete-cancel').click()
    expect(page.get_by_role('dialog')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert users.restored == ['u2']
    expect(page.get_by_test_id('user-u2')).to_contain_text('Active')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_edit_a_user_requires_a_passkey_and_sets_source_folders(
    stub, page, app_url, viewport, shot
):
    users = _open_users(stub, page, app_url, viewport)
    page.get_by_test_id('user-u2').get_by_test_id('user-edit').click()
    drawer = page.get_by_test_id('drawer')
    expect(drawer.get_by_test_id('user-root-work')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(drawer.get_by_test_id('user-save')).to_have_attribute('aria-disabled', 'true')
    expect(drawer.get_by_test_id('user-require-passkey')).not_to_be_checked()
    drawer.get_by_test_id('user-require-passkey').check()
    drawer.get_by_test_id('user-root-work').check()
    drawer.get_by_test_id('user-quota').fill('250')
    expect(drawer.get_by_test_id('user-sessions')).to_contain_text('Firefox on Linux')
    shot('users_edit_drawer')
    drawer.get_by_test_id('user-save').click()
    expect(page.get_by_test_id('drawer')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert users.patched == [('u2', {'quota_bytes': 250_000_000_000, 'require_passkey': True})]
    assert users.roots_put == [('u2', {'root_names': ['family', 'work']})]


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_owner_has_no_new_setup_link_role_or_state(stub, page, app_url, viewport, shot):
    users = _open_users(stub, page, app_url, viewport)
    owner_id = users.rows[0]['user_id']
    page.get_by_test_id(f'user-{owner_id}').get_by_test_id('user-edit').click()
    drawer = page.get_by_test_id('drawer')
    expect(drawer.get_by_test_id('user-require-passkey')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(drawer.get_by_test_id('user-role')).to_have_count(0)
    expect(drawer.get_by_test_id('user-state')).to_have_count(0)
    expect(drawer.get_by_test_id('user-edit-link')).to_have_count(0)
    shot('users_edit_owner')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_new_setup_link_for_a_user_is_shown_once(stub, page, app_url, viewport, shot):
    users = _open_users(stub, page, app_url, viewport)
    _row_menu(page, 'u2', 'user-link')
    shown = page.get_by_role('dialog', name='Setup link for Ben')
    expect(shown.get_by_test_id('setup-link')).to_have_text(LINK, timeout=ACTION_TIMEOUT_MS)
    assert users.links == ['u2']
    shown.get_by_role('button', name='Done').click()
    assert LINK not in page.content()


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_end_every_session_of_a_user(stub, page, app_url, viewport, shot):
    users = _open_users(stub, page, app_url, viewport)
    page.get_by_test_id('user-u2').get_by_test_id('user-edit').click()
    page.get_by_test_id('user-sessions-end').click()
    page.get_by_role('dialog', name='Sign Ben out everywhere').get_by_role(
        'button', name='Sign out everywhere'
    ).click()
    expect(page.get_by_text('Ben signed out')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert users.sessions_revoked == ['u2']


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_users_empty_and_failed_states(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    stub.on('GET', r'/admin/users(\?|$)', admin_users_page([]))
    page.goto(f'{app_url}/admin/users')
    page.get_by_test_id('empty-state').wait_for(timeout=ACTION_TIMEOUT_MS)
    shot('users_empty')
    stub.on(
        'GET',
        r'/admin/users(\?|$)',
        (
            403,
            {
                'detail': {
                    'error': 'admin_required',
                    'message': 'Only an administrator can do that.',
                }
            },
        ),
    )
    page.goto(f'{app_url}/admin/users')
    expect(page.get_by_test_id('error-state-message')).to_contain_text(
        'Only an administrator can do that.', timeout=ACTION_TIMEOUT_MS
    )
    shot('users_failed')


# -- the audit log ------------------------------------------------------------------------------


class Audit:
    """The log: pages by cursor and records the filters of every read."""

    KINDS = [
        {'value': 'sign_in', 'label': 'Signed in'},
        {'value': 'sign_in_failed', 'label': 'Sign-in failed'},
    ]

    def __init__(self, stub) -> None:
        self.reads: list[dict[str, list[str]]] = []
        stub.on('GET', r'/admin/audit(\?|$)', self._list)
        stub.on(
            'GET',
            r'/admin/users(\?|$)',
            lambda r, m: admin_users_page([admin_owner(), admin_user(user_id='u2')]),
        )

    def _list(self, request, match):
        query = parse_qs(urlparse(request.url).query)
        self.reads.append(query)
        if query.get('cursor') == ['c2']:
            return audit_page(
                [audit_event('e3', summary='Ben signed out.')], kind_options=self.KINDS
            )
        events = [
            audit_event('e1', summary='Ben signed in with a password.'),
            audit_event(
                'e2',
                kind='sign_in_failed',
                kind_label='Sign-in failed',
                outcome='refused',
                outcome_label='Refused',
                summary='A sign-in as Ben was refused.',
            ),
        ]
        if query.get('kind') == ['sign_in_failed']:
            events = events[1:]
        return audit_page(
            events, kind_options=self.KINDS, next_cursor=None if query.get('kind') else 'c2'
        )


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_audit_log_filters_by_kind_and_person_and_pages(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    audit = Audit(stub)
    page.goto(f'{app_url}/admin/audit')
    page.get_by_test_id('audit-e1').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', name='Audit log')).to_be_visible()
    expect(page.get_by_test_id('audit-e2')).to_contain_text('Refused')
    _no_sideways_scroll(page)
    shot('audit_log')
    page.get_by_role('button', name='Load more').click()
    page.get_by_test_id('audit-e3').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert audit.reads[-1]['cursor'] == ['c2']
    page.get_by_test_id('audit-kind').select_option('sign_in_failed')
    expect(page.get_by_test_id('audit-e1')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert audit.reads[-1]['kind'] == ['sign_in_failed']
    assert 'cursor' not in audit.reads[-1]
    page.get_by_test_id('audit-person').select_option('u2')
    page.get_by_test_id('audit-from').fill('2026-12-01')
    page.get_by_test_id('audit-to').fill('2026-12-02')
    expect(page.get_by_test_id('audit-clear')).to_be_visible()
    shot('audit_filtered')
    last = audit.reads[-1]
    assert last['user_id'] == ['u2']
    assert last['from'] == ['2026-12-01T00:00:00.000Z'] or last['from'][0].startswith('2026-12-01')
    assert last['to'][0].startswith('2026-12-03')
    page.get_by_test_id('audit-clear').click()
    page.get_by_test_id('audit-e1').wait_for(timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_audit_log_empty_and_failed_states(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    stub.on('GET', r'/admin/users(\?|$)', admin_users_page([admin_owner()]))
    stub.on('GET', r'/admin/audit(\?|$)', audit_page([]))
    page.goto(f'{app_url}/admin/audit')
    page.get_by_test_id('empty-state').wait_for(timeout=ACTION_TIMEOUT_MS)
    shot('audit_empty')
    stub.on('GET', r'/admin/audit(\?|$)', (500, {'detail': 'The log could not be read.'}))
    page.goto(f'{app_url}/admin/audit')
    expect(page.get_by_test_id('error-state-message')).to_contain_text(
        'could not be read', timeout=ACTION_TIMEOUT_MS + 15000
    )
    shot('audit_failed')


def _project_page(stub, page, app_url):
    """A project page, where the top bar and its account menu are."""
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', {'total': 0, 'proposals': []})
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})
    page.goto(f'{app_url}/p/default/classes')
    page.get_by_test_id('account-menu').click()


def test_the_account_menu_offers_users_and_the_audit_log_to_an_administrator_only(
    stub, page, app_url
):
    page.set_viewport_size(DESKTOP)
    _project_page(stub, page, app_url)
    expect(page.get_by_test_id('account-menu-users')).to_have_attribute('href', '/admin/users')
    expect(page.get_by_test_id('account-menu-audit')).to_have_attribute('href', '/admin/audit')
    member = session_info(
        user=user_self(role='user', role_label='Member', is_owner=False, display_name='Ben')
    )
    stub.on('GET', r'/auth/session$', member)
    _project_page(stub, page, app_url)
    expect(page.get_by_test_id('account-menu-account')).to_be_visible()
    expect(page.get_by_test_id('account-menu-users')).to_have_count(0)
    expect(page.get_by_test_id('account-menu-audit')).to_have_count(0)


# -- the locked folder --------------------------------------------------------------------------


def _until(seconds: int) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat().replace('+00:00', 'Z')


class Locked:
    """The folder: shut until the right PIN, then open for `seconds`; photos, search, moves."""

    PIN = '123456'

    def __init__(self, stub, n: int = 6, seconds: int = 900, has_pin: bool = True) -> None:
        self.seconds = seconds
        self.photos = [tile('2026-06', i, 'June') for i in range(n)]
        self.pins: list[str] = []
        self.reads: list[dict[str, list[str]]] = []
        self.moved_out: list[dict] = []
        self.moved_in: list[dict] = []
        self.locks = 0
        self.until: str | None = None
        stub.on(
            'GET',
            r'/auth/session$',
            lambda r, m: session_info(user=user_self(has_pin=has_pin), elevated_until=self.until),
        )
        stub.on('POST', r'/account/locked/unlock$', self._unlock)
        stub.on('POST', r'/account/locked/lock$', self._lock)
        stub.on('GET', r'/library/locked/photos(\?|$)', self._photos)
        stub.on('POST', r'/library/locked/move_out$', self._move_out)
        stub.on('POST', r'/library/locked/move_in$', self._move_in)
        stub.on(
            'POST',
            r'/library/operations/([^/]+)/undo$',
            lambda r, m: library_model('MetadataOpResponse'),
        )

    def _unlock(self, request, match):
        pin = json.loads(request.post_data)['pin']
        self.pins.append(pin)
        if pin != self.PIN:
            return (
                403,
                {'detail': {'error': 'pin_wrong', 'message': 'That PIN is not right.'}},
            )
        self.until = _until(self.seconds)
        return elevation(elevated_until=self.until, seconds_left=self.seconds)

    def _lock(self, request, match):
        self.locks += 1
        self.until = None
        return elevation(
            elevated=False,
            elevated_until=None,
            seconds_left=0,
            sentence='The locked folder is shut. Enter your PIN to open it.',
        )

    def _photos(self, request, match):
        if self.until is None:
            return (
                423,
                {
                    'detail': {
                        'error': 'locked_folder_locked',
                        'message': 'The locked folder is shut. Enter your PIN to open it.',
                    }
                },
            )
        query = parse_qs(urlparse(request.url).query)
        self.reads.append(query)
        words = (query.get('q') or [''])[0].lower()
        shown = [p for p in self.photos if words in p['alt'].lower()]
        self.until = _until(self.seconds)
        return library_model(
            'LockedPage', photos=shown, total=len(shown), elevated_until=self.until
        )

    def _move_out(self, request, match):
        body = json.loads(request.post_data)
        self.moved_out.append(body)
        gone = set(body['selection']['image_ids'] or [])
        self.photos = [p for p in self.photos if p['image_id'] not in gone]
        return library_model(
            'LockedMoveAnswer',
            count=len(gone),
            op_id='op-out',
            sentence=f'{len(gone)} photo moved out of the locked folder.',
        )

    def _move_in(self, request, match):
        body = json.loads(request.post_data)
        self.moved_in.append(body)
        n = len(body['selection']['image_ids'] or [])
        return library_model(
            'LockedMoveAnswer',
            count=n,
            op_id='op-in',
            sentence=f'{n} photo moved to the locked folder.',
        )


def _locked_page(stub, page, app_url, viewport, **kw):
    page.set_viewport_size(viewport)
    serve_viewer(stub)
    locked = Locked(stub, **kw)
    page.goto(f'{app_url}{LIBRARY_URL}/locked')
    return locked


def _unlock(page, pin=Locked.PIN):
    page.get_by_test_id('locked-pin').fill(pin)
    page.get_by_test_id('locked-unlock').click()


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_without_a_pin_the_folder_points_to_the_account(stub, page, app_url, viewport, shot):
    stub.on('GET', r'/account$', library_model('AccountView', user=user_self(has_pin=False)))
    _locked_page(stub, page, app_url, viewport, has_pin=False)
    page.get_by_test_id('locked-no-pin').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('locked-pin')).to_have_count(0)
    shot('locked_no_pin')
    page.get_by_test_id('locked-no-pin').get_by_role('link', name='Open account settings').click()
    expect(page).to_have_url(re.compile(r'/account\?tab=locked-folder$'), timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_unlock_search_move_out_and_lock(stub, page, app_url, viewport, shot):
    locked = _locked_page(stub, page, app_url, viewport)
    page.get_by_test_id('locked-shut').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('photo-tile')).to_have_count(0)
    shot('locked_shut')
    _unlock(page, '000000')
    expect(page.get_by_test_id('locked-error')).to_have_text(
        'That PIN is not right.', timeout=ACTION_TIMEOUT_MS
    )
    shot('locked_wrong_pin')
    _unlock(page)
    expect(page.get_by_test_id('photo-tile')).to_have_count(6, timeout=ACTION_TIMEOUT_MS)
    assert locked.pins == ['000000', locked.PIN]
    expect(page.get_by_test_id('locked-time-left')).to_contain_text('Open for 1')
    _no_sideways_scroll(page)
    shot('locked_open')
    # Search looks inside the folder only and the served list answers it.
    page.get_by_test_id('locked-search').fill('28 June')
    page.get_by_test_id('locked-search-go').click()
    expect(page.get_by_test_id('locked-total')).to_be_visible()
    assert locked.reads[-1].get('q') == ['28 June']
    page.get_by_test_id('locked-search').fill('')
    page.get_by_test_id('locked-search-go').click()
    expect(page.get_by_test_id('photo-tile')).to_have_count(6, timeout=ACTION_TIMEOUT_MS)
    # Select two and move them out.
    page.get_by_test_id('photo-check').nth(0).click()
    page.get_by_test_id('photo-check').nth(1).click()
    expect(page.get_by_test_id('locked-count')).to_have_text('2 photos selected')
    shot('locked_selected')
    page.get_by_test_id('locked-move-out').click()
    expect(page.get_by_test_id('photo-tile')).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    assert len(locked.moved_out[0]['selection']['image_ids']) == 2
    expect(page.get_by_text('2 photos moved out of the locked folder')).to_be_visible()
    expect(page.get_by_role('button', name='Undo')).to_be_visible()
    shot('locked_moved_out')
    # Lock: the pictures are gone from the page.
    page.get_by_test_id('locked-lock').click()
    page.get_by_test_id('locked-shut').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert locked.locks == 1
    expect(page.get_by_test_id('locked-said')).to_contain_text('shut')
    expect(page.get_by_test_id('photo-tile')).to_have_count(0)
    assert page.locator('img[src*="thumbnail"]').count() == 0
    shot('locked_locked_again')


def test_the_folder_shuts_itself_when_the_served_time_runs_out(stub, page, app_url):
    locked = _locked_page(stub, page, app_url, DESKTOP, seconds=3)
    page.get_by_test_id('locked-shut').wait_for(timeout=ACTION_TIMEOUT_MS)
    _unlock(page)
    expect(page.get_by_test_id('photo-tile')).to_have_count(6, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('locked-shut')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('photo-tile')).to_have_count(0)
    assert page.locator('img[src*="thumbnail"]').count() == 0
    assert locked.locks == 0


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_empty_folder_says_what_to_do(stub, page, app_url, viewport, shot):
    _locked_page(stub, page, app_url, viewport, n=0)
    page.get_by_test_id('locked-shut').wait_for(timeout=ACTION_TIMEOUT_MS)
    _unlock(page)
    page.get_by_test_id('empty-state').wait_for(timeout=ACTION_TIMEOUT_MS)
    shot('locked_empty')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_move_photos_into_the_folder_from_the_selection_bar_and_the_viewer(
    stub, page, app_url, viewport, shot
):
    page.set_viewport_size(viewport)
    lib = serve_viewer(stub).lib
    locked = Locked(stub)
    first = photo_id(lib.months[0].key, 0)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('photo-check').first.click()
    page.get_by_test_id('bulk-more').click()
    shot('locked_bulk_menu')
    page.get_by_test_id('bulk-lock').click()
    expect(page.get_by_text('1 photo moved to the locked folder')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert locked.moved_in[0]['selection']['image_ids'] == [first]
    expect(page.get_by_role('button', name='Undo')).to_be_visible()
    # The viewer has the same act in its menu.
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{first}')
    page.get_by_test_id('viewer-more').click()
    shot('locked_viewer_menu')
    page.get_by_test_id('viewer-lock').click()
    expect(page.get_by_text('1 photo moved to the locked folder').first).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert locked.moved_in[-1]['selection']['image_ids'] == [first]


# -- the usage meter ----------------------------------------------------------------------------


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_usage_meter_shows_the_served_sentence_on_the_profile_and_the_ingest_page(
    stub, page, app_url, viewport, shot
):
    page.set_viewport_size(viewport)
    usage = usage_view()
    stub.on('GET', r'/account/usage$', usage)
    stub.on('GET', r'/account$', library_model('AccountView', user=user_self()))
    page.goto(f'{app_url}/account')
    meter = page.get_by_test_id('usage-meter')
    expect(meter).to_contain_text(usage['sentence'], timeout=ACTION_TIMEOUT_MS)
    expect(meter.get_by_role('meter')).to_have_attribute('aria-valuenow', '24')
    _no_sideways_scroll(page)
    shot('account_usage')
    _base_ingest_stubs(stub)
    page.goto(f'{app_url}/p/default/ingest')
    expect(page.get_by_test_id('usage-meter')).to_contain_text(
        usage['sentence'], timeout=ACTION_TIMEOUT_MS
    )
    _no_sideways_scroll(page)
    shot('ingest_usage')


def test_a_person_without_a_limit_sees_the_sentence_and_no_bar(stub, page, app_url):
    page.set_viewport_size(DESKTOP)
    stub.on(
        'GET',
        r'/account/usage$',
        usage_view(
            quota_bytes=None, bytes_left=None, fraction=None, sentence='You have used 48 GB.'
        ),
    )
    stub.on('GET', r'/account$', library_model('AccountView', user=user_self()))
    page.goto(f'{app_url}/account')
    expect(page.get_by_test_id('usage-meter')).to_contain_text(
        'You have used 48 GB.', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('meter')).to_have_count(0)
