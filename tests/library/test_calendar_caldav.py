"""The CalDAV client layer: the calendars of a server, the incremental read of one, the address rule on every
request and the password that never leaves the credentials. The ``caldav`` package runs for real against a
recorded server (``_caldav_fakes``); no network is used."""

from __future__ import annotations

import logging

import pytest
import requests
from _caldav_fakes import FAMILY, PASSWORD, SERVER, USER, DavWorld, ics

from src.services.library.calendar import caldav as dav
from src.services.library.calendar.caldav import Credentials, DavError


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> DavWorld:
    made = DavWorld().install(monkeypatch)
    made.family.put('a.ics', ics('uid-a', 'Dinner'))
    made.family.put('b.ics', ics('uid-b', 'Hike', '20260614T090000Z'))
    return made


def _creds(**over: str) -> Credentials:
    return Credentials(**{'server_url': SERVER, 'username': USER, 'password': PASSWORD, **over})


def _refused(call, *args, **kwargs) -> DavError:
    with pytest.raises(DavError) as raised:
        call(*args, **kwargs)
    return raised.value


def _entry_queries(world: DavWorld) -> int:
    return sum(1 for c in world.calls if c.method == 'REPORT' and 'calendar-query' in c.body)


# -- the calendars ------------------------------------------------------------------------------


def test_the_calendars_that_hold_entries_are_listed_and_a_task_list_is_not(world: DavWorld) -> None:
    found = dav.list_calendars(_creds())
    assert [(c.external_id, c.title) for c in found] == [(FAMILY, 'Family')]
    assert {c.time_zone for c in found} == {'UTC'}


def test_every_request_is_sent_as_the_user_with_basic_authentication(world: DavWorld) -> None:
    dav.list_calendars(_creds())
    assert world.calls
    assert {c.authorization.split(' ')[0] for c in world.calls if c.authorization} == {'Basic'}
    assert all(c.authorization for c in world.calls)
    assert all(c.url.startswith('https://dav.example.org/') for c in world.calls)


def test_a_refused_password_is_reported_without_the_password(world: DavWorld) -> None:
    world.password = 'something-else'
    error = _refused(dav.list_calendars, _creds())
    assert error.code == 'caldav_auth_failed'
    assert PASSWORD not in str(error)
    assert USER not in str(error)


def test_a_server_that_does_not_answer_is_unreachable(world: DavWorld) -> None:
    world.unreachable = True
    assert _refused(dav.list_calendars, _creds()).code == 'caldav_unreachable'


def test_an_answer_that_is_not_caldav_is_refused_with_a_word(
    world: DavWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        world, '_propfind', lambda request, path, call: world._answer(request, 200, '<html/>', {})
    )
    assert _refused(dav.list_calendars, _creds()).code == 'caldav_refused'


def test_an_account_with_only_task_lists_is_refused(world: DavWorld) -> None:
    world.calendars.remove(world.family)
    assert _refused(dav.list_calendars, _creds()).code == 'caldav_refused'


# -- the incremental read ----------------------------------------------------------------------


def test_a_first_pass_reads_every_entry_and_keeps_a_sync_token(world: DavWorld) -> None:
    got = dav.pull(_creds(), FAMILY, None, force=False)
    assert not got.unchanged
    assert got.sync_token
    assert got.sync_token.startswith('tok:')
    assert sorted('uid-a' in t or 'uid-b' in t for t in got.texts) == [True, True]
    assert _entry_queries(world) == 1


def test_a_pass_with_nothing_new_asks_no_entry_and_says_unchanged(world: DavWorld) -> None:
    first = dav.pull(_creds(), FAMILY, None, force=False)
    queries = _entry_queries(world)
    again = dav.pull(_creds(), FAMILY, first.sync_token, force=False)
    assert again.unchanged
    assert again.texts == []
    assert again.sync_token == first.sync_token
    assert _entry_queries(world) == queries


def test_a_changed_entry_is_found_by_the_token_and_the_calendar_is_read_again(
    world: DavWorld,
) -> None:
    first = dav.pull(_creds(), FAMILY, None, force=False)
    world.family.put('a.ics', ics('uid-a', 'Dinner at Anna', '20260613T200000Z'))
    got = dav.pull(_creds(), FAMILY, first.sync_token, force=False)
    assert not got.unchanged
    assert got.sync_token != first.sync_token
    assert any('Dinner at Anna' in t for t in got.texts)
    assert len(got.texts) == 2


def test_a_deleted_entry_is_found_by_the_token_and_is_missing_from_the_read(
    world: DavWorld,
) -> None:
    first = dav.pull(_creds(), FAMILY, None, force=False)
    world.family.delete('b.ics')
    got = dav.pull(_creds(), FAMILY, first.sync_token, force=False)
    assert not got.unchanged
    assert len(got.texts) == 1
    assert 'uid-a' in got.texts[0]


def test_force_reads_the_calendar_even_when_the_token_says_nothing_changed(world: DavWorld) -> None:
    first = dav.pull(_creds(), FAMILY, None, force=False)
    got = dav.pull(_creds(), FAMILY, first.sync_token, force=True)
    assert not got.unchanged
    assert len(got.texts) == 2


def test_a_server_without_the_sync_report_is_read_in_full_every_time_and_keeps_no_token(
    world: DavWorld,
) -> None:
    world.sync_collection = False
    first = dav.pull(_creds(), FAMILY, None, force=False)
    again = dav.pull(_creds(), FAMILY, None, force=False)
    assert first.sync_token is None
    assert again.sync_token is None
    assert not first.unchanged
    assert not again.unchanged
    assert len(again.texts) == 2


def test_a_token_the_server_no_longer_knows_starts_the_read_again(world: DavWorld) -> None:
    got = dav.pull(_creds(), FAMILY, 'tok:/elsewhere/:7', force=False)
    assert not got.unchanged
    assert got.sync_token
    assert got.sync_token.startswith(f'tok:{world.family.path}')
    assert len(got.texts) == 2


# -- the address rule --------------------------------------------------------------------------


@pytest.mark.parametrize(
    'url',
    [
        'http://dav.example.org/dav/',
        'https://inside.example.org/dav/',
        'https://meta.example.org/dav/',
        'https://mixed.example.org/dav/',
        'https://localhost/dav/',
        'https://10.0.0.5/dav/',
        'https://user:pw@dav.example.org/dav/',
    ],
)
def test_a_server_address_that_is_not_public_https_is_refused_before_any_request(
    world: DavWorld, url: str
) -> None:
    error = _refused(dav.list_calendars, _creds(server_url=url))
    assert error.code == 'calendar_url_denied'
    assert world.calls == []


@pytest.mark.parametrize(
    ('url', 'code', 'why'),
    [
        ('https://inside.example.org/dav/', 'calendar_url_denied', 'private network'),
        ('https://10.0.0.5/dav/', 'calendar_url_denied', 'private network'),
        ('http://dav.example.org/dav/', 'calendar_url_denied', 'must be an https address'),
        ('https://nas.example.org/dav/', 'caldav_unreachable', 'does not resolve'),
    ],
)
def test_a_refused_server_address_says_why_and_what_is_accepted(
    world: DavWorld, url: str, code: str, why: str
) -> None:
    error = _refused(dav.list_calendars, _creds(server_url=url))
    assert error.code == code
    assert why in str(error)
    assert 'public https address' in str(error)
    assert 'example.org' not in str(error)


def test_a_redirect_to_a_private_address_is_not_followed(world: DavWorld) -> None:
    world.redirect_root = 'https://inside.example.org/dav/'
    error = _refused(dav.list_calendars, _creds())
    assert error.code in ('calendar_url_denied', 'caldav_refused')
    assert not [u for u in world.urls() if 'inside.example.org' in u]


def test_a_redirect_the_client_follows_is_checked_before_the_request_is_made(
    world: DavWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever ``caldav`` decides to follow lands on the adapter, which refuses a private target itself."""
    world.redirect_root = 'https://dav.example.org/dav/other/'
    with dav._connection(_creds()) as (client, guard):
        monkeypatch.setattr(client, '_redirect_target', lambda *_a: 'https://inside.example.org/x')
        with pytest.raises(requests.ConnectionError):
            client.request(SERVER, 'PROPFIND', '')
        assert guard.denied is not None
        assert guard.denied.code == 'calendar_url_denied'
    assert not [u for u in world.urls() if 'inside.example.org' in u]


def test_a_calendar_home_the_server_names_on_a_private_network_is_not_asked(
    world: DavWorld,
) -> None:
    world.home_href = 'https://inside.example.org/dav/calendars/anna/'
    error = _refused(dav.list_calendars, _creds())
    assert error.code == 'calendar_url_denied'
    assert not [u for u in world.urls() if 'inside.example.org' in u]


def test_a_calendar_address_on_the_metadata_service_is_not_asked(world: DavWorld) -> None:
    error = _refused(
        dav.pull, _creds(), 'https://meta.example.org/dav/calendars/anna/family/', None, force=False
    )
    assert error.code == 'calendar_url_denied'
    assert world.calls == []


def test_a_calendar_on_another_public_host_of_the_service_is_read(world: DavWorld) -> None:
    """A service whose accounts live on named hosts (iCloud) lists calendars away from the address typed in."""
    other = FAMILY.replace('dav.example.org', 'other.example.org')
    world.family.put('c.ics', ics('uid-c', 'Picnic'))
    got = dav.pull(_creds(), other, None, force=False)
    assert len(got.texts) == 3
    assert {u.split('/')[2] for u in world.urls()} == {'other.example.org'}


def test_the_adapter_checks_the_next_hop_of_a_redirect_the_session_follows_itself(
    world: DavWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GET redirect is followed by ``requests`` inside ``Session.send``, below the client's own code."""
    guard = dav.GuardedAdapter()
    session = requests.Session()
    session.mount('https://', guard)

    def hop(request: requests.PreparedRequest) -> requests.Response:
        return world._answer(request, 302, '', {'Location': 'https://inside.example.org/x'})

    monkeypatch.setattr(world, 'handle', hop)
    with pytest.raises(requests.ConnectionError):
        session.get('https://dav.example.org/start', timeout=5)
    assert guard.denied is not None
    assert guard.denied.code == 'calendar_url_denied'


def test_the_client_makes_no_request_before_the_adapter_is_mounted(world: DavWorld) -> None:
    with dav._connection(_creds()):
        assert world.calls == []


def test_the_system_proxy_variables_are_ignored_and_redirects_are_capped(world: DavWorld) -> None:
    with dav._connection(_creds()) as (client, _guard):
        assert client.session.trust_env is False
        assert client.session.max_redirects == dav.MAX_REDIRECTS
        assert client.timeout == dav.TIMEOUT_SECONDS


def test_an_answer_that_declares_more_than_the_cap_is_refused(world: DavWorld) -> None:
    world.declared_length = str(dav.MAX_RESPONSE_BYTES + 1)
    assert _refused(dav.list_calendars, _creds()).code == 'caldav_unreachable'


def test_the_client_never_looks_the_server_up_by_dns_records(world: DavWorld) -> None:
    with dav._connection(_creds(server_url='https://dav.example.org/')) as (client, _guard):
        assert str(client.url).startswith('https://dav.example.org')


# -- the password ------------------------------------------------------------------------------


def test_the_credentials_never_print_the_password_and_round_trip_through_the_secret() -> None:
    creds = _creds()
    assert PASSWORD not in repr(creds)
    assert PASSWORD not in str(creds)
    assert Credentials.from_secret(creds.to_secret()) == creds


@pytest.mark.parametrize('text', ['', 'not json', '{}', '{"server_url": "x"}', '[1, 2]'])
def test_a_stored_secret_that_is_not_the_credentials_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match='unreadable'):
        Credentials.from_secret(text)


def test_the_password_is_in_no_log_of_a_listing_or_a_pass(
    world: DavWorld, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    dav.list_calendars(_creds())
    first = dav.pull(_creds(), FAMILY, None, force=False)
    world.password = 'changed'
    with pytest.raises(DavError):
        dav.pull(_creds(), FAMILY, first.sync_token, force=False)
    assert PASSWORD not in caplog.text
    assert PASSWORD not in repr(caplog.records)


# -- merging objects ---------------------------------------------------------------------------

ZONE = (
    'BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//t//EN\r\nBEGIN:VTIMEZONE\r\nTZID:Europe/Lisbon\r\n'
    'BEGIN:STANDARD\r\nDTSTART:19701025T020000\r\nTZOFFSETFROM:+0100\r\nTZOFFSETTO:+0000\r\n'
    'END:STANDARD\r\nEND:VTIMEZONE\r\nBEGIN:VEVENT\r\nUID:{uid}\r\nDTSTAMP:20260601T000000Z\r\n'
    'DTSTART;TZID=Europe/Lisbon:20260613T200000\r\nSUMMARY:{uid}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n'
)


def test_objects_merge_into_one_calendar_with_each_zone_once_and_a_bad_object_counted() -> None:
    merged, unreadable = dav.merge([ZONE.format(uid='one'), ZONE.format(uid='two'), 'garbage'])
    names = [c.name for c in merged.subcomponents]
    assert names.count('VEVENT') == 2
    assert names.count('VTIMEZONE') == 1
    assert unreadable == 1
