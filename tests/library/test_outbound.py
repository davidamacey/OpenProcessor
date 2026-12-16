"""The outbound page: each entry's state follows its setting, and the words are served."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from src.domain.outbound import OUTBOUND
from src.services.library import outbound
from src.services.library.outbound import Facts, Place


LOCAL = Place('vlm', False)
FAR = Place('api.example.org', True)
QUIET = Facts(
    any_vlm_endpoint=True,
    active_vlm=None,
    titles_hosted=False,
    translation_hosted=False,
    calendar_providers=frozenset(),
    tiles=Place('tiles.lan', False),
    bucket=None,
    music=Place('archive.org', True),
    models_offline=True,
)


def states(facts: Facts) -> dict[str, str]:
    return {e.entry_id: e.state for e in outbound.entries_of(facts).entries}


def test_every_registry_entry_is_served_in_order_with_its_words() -> None:
    page = outbound.entries_of(QUIET)
    assert [e.entry_id for e in page.entries] == [s.entry_id for s in OUTBOUND]
    assert {e.state_label for e in page.entries} <= {'On', 'Off', 'Not set up'}
    assert {e.scope_label for e in page.entries} == {'This library', 'The whole server'}


@pytest.mark.parametrize('entry', outbound.entries_of(QUIET).entries, ids=lambda e: e.entry_id)
def test_no_served_sentence_names_a_setting_variable_or_a_url_scheme(entry) -> None:
    said = f'{entry.label} {entry.sends} {entry.where_to_change}'
    for internal in ('OP_', 'HF_', 'file://', 's3://', 'settings file', '.env'):
        assert internal not in said, (entry.entry_id, internal)


def test_a_quiet_server_sends_only_the_starter_music_request() -> None:
    assert [k for k, v in states(QUIET).items() if v == 'on'] == ['starter_music']


def test_hosted_titles_turn_on_with_an_outside_endpoint_and_follow_the_setting() -> None:
    hosted = replace(QUIET, titles_hosted=True, active_vlm=FAR)
    assert states(hosted)['hosted_titles'] == 'on'
    assert states(replace(hosted, titles_hosted=False))['hosted_titles'] == 'off'
    assert states(replace(hosted, active_vlm=LOCAL))['hosted_titles'] == 'off'
    assert states(replace(hosted, active_vlm=None))['hosted_titles'] == 'not_configured'


@pytest.mark.parametrize(
    ('entry', 'flag'),
    [('hosted_search_translation', lambda f, on: replace(f, translation_hosted=on))],
)
def test_hosted_text_entries_turn_on_with_an_outside_endpoint_and_follow_their_setting(
    entry: str, flag: Callable[[Facts, bool], Facts]
) -> None:
    hosted = flag(replace(QUIET, active_vlm=FAR), True)
    assert states(hosted)[entry] == 'on'
    assert states(flag(hosted, False))[entry] == 'off'
    assert states(replace(hosted, active_vlm=LOCAL))[entry] == 'off'
    assert states(replace(hosted, active_vlm=None))[entry] == 'not_configured'
    assert states(replace(QUIET, active_vlm=FAR))[entry] == 'off'
    assert {e for e, v in states(hosted).items() if v == 'on'} == {
        entry,
        'starter_music',
        'vlm_images',
    }


def test_the_hosted_text_entries_say_what_is_and_is_not_sent() -> None:
    page = {e.entry_id: e for e in outbound.entries_of(replace(QUIET, active_vlm=FAR)).entries}
    translation = page['hosted_search_translation']
    assert 'api.example.org' in translation.sends
    assert 'No picture' in translation.sends
    assert translation.setting == 'search_translation'


def test_a_typed_question_goes_nowhere_so_no_entry_names_it() -> None:
    # a question is read by rules on this host (src/services/library/ask.py), whatever `questions` says
    assert all(spec.setting != 'questions' for spec in OUTBOUND)


def test_the_model_endpoint_entry_follows_where_the_active_endpoint_points() -> None:
    assert states(replace(QUIET, any_vlm_endpoint=False))['vlm_images'] == 'not_configured'
    assert states(QUIET)['vlm_images'] == 'off'
    assert states(replace(QUIET, active_vlm=LOCAL))['vlm_images'] == 'off'
    far = outbound.entries_of(replace(QUIET, active_vlm=FAR))
    entry = next(e for e in far.entries if e.entry_id == 'vlm_images')
    assert entry.state == 'on'
    assert 'api.example.org' in entry.sends


def test_a_connected_account_turns_its_calendar_entry_on() -> None:
    got = states(replace(QUIET, calendar_providers=frozenset({'google', 'ics_url'})))
    assert (got['calendar_google'], got['calendar_ics_url'], got['calendar_caldav']) == (
        'on',
        'on',
        'off',
    )


DEPLOYMENT_CASES = [
    ('map_tiles', lambda f: replace(f, tiles=FAR)),
    ('object_store', lambda f: replace(f, bucket=FAR)),
    ('model_downloads', lambda f: replace(f, models_offline=False)),
]


@pytest.mark.parametrize(('entry', 'change'), DEPLOYMENT_CASES)
def test_deployment_entries_follow_their_setting(
    entry: str, change: Callable[[Facts], Facts]
) -> None:
    assert states(QUIET)[entry] == 'off'
    assert states(change(QUIET))[entry] == 'on'


def test_every_registry_entry_has_a_state_rule() -> None:
    assert {s.entry_id for s in OUTBOUND} == set(outbound.RULES)


def test_a_bucket_on_this_network_is_not_outbound() -> None:
    assert states(replace(QUIET, bucket=Place('s3.lan', False)))['object_store'] == 'off'


def test_the_sentence_counts_what_is_on() -> None:
    assert outbound.entries_of(QUIET).sentence == '1 of these send data away from this host now.'


def test_single_sign_on_is_opt_in_and_on_only_for_a_provider_off_this_network() -> None:
    assert states(QUIET)['sso_provider'] == 'not_configured'
    assert states(replace(QUIET, sso=FAR))['sso_provider'] == 'on'
    assert states(replace(QUIET, sso=LOCAL))['sso_provider'] == 'off'


def test_email_notifications_are_on_only_while_a_mail_account_is_set_and_name_its_host() -> None:
    assert states(QUIET)['share_email'] == 'off'
    on = outbound.entries_of(replace(QUIET, mail=Place('mail.example.test', True)))
    entry = next(e for e in on.entries if e.entry_id == 'share_email')
    assert entry.state == 'on'
    assert 'mail.example.test' in entry.sends
    assert 'OP_SMTP_HOST' not in entry.setting + entry.where_to_change
    assert entry.setting == 'Server settings, Email: the mail server'
    assert entry.where_to_change.startswith('Server settings, Email:')
    assert entry.scope == 'deployment'


@pytest.mark.asyncio
async def test_the_models_own_container_is_named_in_words_not_by_its_service_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def locality(_url: str, **_kw: object) -> str:
        return 'loopback'

    monkeypatch.setattr(outbound, 'acompute_locality', locality)
    place = await outbound._place('http://vlm:8000/v1')
    assert place.where == outbound.THIS_SERVER_MODEL
    assert 'vlm' not in place.where.split()
