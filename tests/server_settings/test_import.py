"""The import of moved environment values: a value the field refuses stops everything with the variable named, a
section the app already holds is never overwritten, several names of one section land in one write, and nothing but
names is ever printed. The registry holds no handler yet (the cards that move a setting add theirs), so every test
passes its own."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import server_settings as repo
from src.db.repos.config_base import RevisionConflictError
from src.services.server_settings.model import ServerSettings
from src.services.settings_import import importer
from src.services.settings_import.registry import ServerField, handlers as registered


if TYPE_CHECKING:
    from pathlib import Path

HANDLE = {
    'OP_SMTP_HOST': ServerField('email', 'host'),
    'OP_SMTP_PORT': ServerField('email', 'port'),
    'OP_SMTP_FROM': ServerField('email', 'sender'),
    'OP_PHONE_HINTS': ServerField('phones', 'hints'),
    'OP_OIDC_SCOPES': ServerField('sign_in', 'oidc_scopes', str.split),
    'OP_EXPORT_KEEP_LAST': ServerField('exports', 'keep_last', floor=0),
}
SECRET_HOST = 'smtp.secret-host.example'
SESSION: Any = None
"""The statements are replaced by an in-memory row; none of them reads the session."""


class Row:
    """The row of ``deployment_settings`` in memory, behind the two sync repository functions."""

    def __init__(self, stored: repo.Stored | None = None) -> None:
        self.stored = stored
        self.writes: list[dict[str, Any]] = []
        self.conflicts = 0

    def read_sync(self, _session: Any) -> repo.Stored | None:
        return self.stored

    def write_sync(
        self, _session: Any, value: dict[str, Any], *, expected_revision: int, by: str | None = None
    ) -> int:
        if self.conflicts:
            self.conflicts -= 1
            self.stored = repo.Stored(
                {**(self.stored.value if self.stored else {}), 'phones': {}}, 7
            )
            raise RevisionConflictError(7)
        current = self.stored.revision if self.stored else 0
        if expected_revision != current:
            raise RevisionConflictError(current)
        assert by == 'settings_import'
        self.writes.append(value)
        self.stored = repo.Stored(value, current + 1)
        return current + 1


@pytest.fixture
def row(monkeypatch: pytest.MonkeyPatch) -> Row:
    state = Row()
    monkeypatch.setattr(importer.repo, 'read_sync', state.read_sync)
    monkeypatch.setattr(importer.repo, 'write_sync', state.write_sync)
    return state


def _run(values: dict[str, str]) -> importer.Report:
    return importer.import_values(SESSION, values, handlers=HANDLE)


NINE = {
    'OP_SMTP_HOST': ('email', 'host', 'mail.example.test'),
    'OP_SMTP_PORT': ('email', 'port', 2525),
    'OP_SMTP_SECURITY': ('email', 'security', 'tls'),
    'OP_SMTP_USERNAME': ('email', 'username', 'robot'),
    'OP_SMTP_FROM': ('email', 'sender', 'photos@example.test'),
    'OP_PHONE_HINTS': ('phones', 'hints', False),
    'OP_PHONE_TITLE_DRAFTS': ('phones', 'title_drafts', False),
    'OP_MEDIA_TRANSCODE': ('videos', 'transcode', 'off'),
    'OP_EXPORT_KEEP_LAST': ('exports', 'keep_last', 3),
}
RAW = {
    'OP_SMTP_HOST': 'mail.example.test',
    'OP_SMTP_PORT': '2525',
    'OP_SMTP_SECURITY': 'TLS',
    'OP_SMTP_USERNAME': 'robot',
    'OP_SMTP_FROM': 'photos@example.test',
    'OP_PHONE_HINTS': 'false',
    'OP_PHONE_TITLE_DRAFTS': 'no',
    'OP_MEDIA_TRANSCODE': 'Off',
    'OP_EXPORT_KEEP_LAST': '3',
}


def test_the_email_phone_video_and_export_names_are_registered_with_their_fields() -> None:
    server_fields = {
        n: h
        for n, h in registered().items()
        if isinstance(h, ServerField) and h.section in {'email', 'phones', 'videos', 'exports'}
    }
    assert {n: (h.section, h.field) for n, h in server_fields.items()} == {
        n: (section, field) for n, (section, field, _v) in NINE.items()
    }


def test_the_importer_carries_each_of_the_nine_values_of_the_server_settings(row: Row) -> None:
    report = importer.import_values(SESSION, RAW)
    assert sorted(report.imported) == sorted(NINE)
    assert report.unhandled == []
    (written,) = row.writes
    for section, field, expected in NINE.values():
        assert written[section][field] == expected
    assert ServerSettings.from_document(written).email.port == 2525


def test_a_value_set_in_the_app_is_kept_over_the_one_in_the_old_file(row: Row) -> None:
    row.stored = repo.Stored({'videos': {'transcode': 'nvenc'}}, 3)
    report = importer.import_values(SESSION, {'OP_MEDIA_TRANSCODE': 'off'})
    assert report.kept == ['OP_MEDIA_TRANSCODE']
    assert row.writes == []


@pytest.mark.parametrize(
    ('name', 'raw'),
    [('OP_SMTP_SECURITY', 'ssl'), ('OP_MEDIA_TRANSCODE', 'cpu'), ('OP_SMTP_PORT', '70000')],
)
def test_a_value_the_start_refused_is_refused_by_the_import_naming_the_variable(
    row: Row, name: str, raw: str
) -> None:
    values = {'OP_SMTP_HOST': 'mail.example.test', 'OP_SMTP_FROM': 'a@b.test', name: raw}
    with pytest.raises(importer.ImportRefusedError) as refused:
        importer.import_values(SESSION, values)
    assert refused.value.problems[0][0] == (name,)
    assert raw not in str(refused.value)
    assert row.writes == []


SIGN_IN_NAMES = {
    'OP_PASSWORD_SIGN_IN': 'password_sign_in',
    'OP_PASSWORD_MIN_LENGTH': 'password_min_length',
    'OP_OIDC_ISSUER': 'oidc_issuer',
    'OP_OIDC_CLIENT_ID': 'oidc_client_id',
    'OP_OIDC_SCOPES': 'oidc_scopes',
    'OP_OIDC_ROLE_CLAIM': 'oidc_role_claim',
    'OP_OIDC_QUOTA_CLAIM': 'oidc_quota_claim',
    'OP_OIDC_ADMIN_GROUP': 'oidc_admin_group',
    'OP_OIDC_ALLOW_HTTP': 'oidc_allow_http',
    'OP_OIDC_AUTO_CREATE': 'oidc_auto_create',
    'OP_OIDC_BUTTON_TEXT': 'oidc_button_text',
}


def test_the_registry_holds_the_eleven_sign_in_names_and_each_lands_in_its_field() -> None:
    assert {
        n: h.field
        for n, h in registered().items()
        if isinstance(h, ServerField) and h.section == 'sign_in'
    } == SIGN_IN_NAMES


def test_the_importer_carries_the_eleven_sign_in_values_of_a_0_7_install(row: Row) -> None:
    values = {
        'OP_PASSWORD_SIGN_IN': 'false',
        'OP_PASSWORD_MIN_LENGTH': '15',
        'OP_OIDC_ISSUER': 'https://idp.example.test',
        'OP_OIDC_CLIENT_ID': 'op-client',
        'OP_OIDC_SCOPES': 'openid  email groups',
        'OP_OIDC_ROLE_CLAIM': 'groups',
        'OP_OIDC_QUOTA_CLAIM': 'quota_gib',
        'OP_OIDC_ADMIN_GROUP': 'photo-admins',
        'OP_OIDC_ALLOW_HTTP': 'true',
        'OP_OIDC_AUTO_CREATE': 'no',
        'OP_OIDC_BUTTON_TEXT': 'Sign in with the house',
    }
    report = importer.import_values(SESSION, values)
    assert sorted(report.imported) == sorted(SIGN_IN_NAMES)
    assert row.writes[0]['sign_in'] == {
        'password_sign_in': False,
        'password_min_length': 15,
        'oidc_issuer': 'https://idp.example.test',
        'oidc_client_id': 'op-client',
        'oidc_scopes': ['openid', 'email', 'groups'],
        'oidc_role_claim': 'groups',
        'oidc_quota_claim': 'quota_gib',
        'oidc_admin_group': 'photo-admins',
        'oidc_allow_http': True,
        'oidc_auto_create': False,
        'oidc_button_text': 'Sign in with the house',
    }


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('OP_PASSWORD_SIGN_IN', 'maybe'),
        ('OP_PASSWORD_MIN_LENGTH', '7'),
        ('OP_PASSWORD_MIN_LENGTH', 'long'),
        ('OP_OIDC_SCOPES', 'email profile'),
        ('OP_OIDC_ALLOW_HTTP', 'sometimes'),
    ],
)
def test_a_sign_in_value_the_0_7_start_refused_stops_the_import_naming_the_variable_only(
    row: Row, name: str, value: str
) -> None:
    with pytest.raises(importer.ImportRefusedError) as caught:
        importer.import_values(SESSION, {name: value})
    assert [names for names, _why in caught.value.problems] == [(name,)]
    assert value not in str(caught.value)
    assert row.writes == []


def test_the_import_never_asks_the_provider_a_question(row: Row) -> None:
    """The upgrade writes what the install ran with; the provider may be down during an upgrade."""
    importer.import_values(SESSION, {'OP_OIDC_ISSUER': 'https://idp.example.test'})
    assert row.writes[0]['sign_in']['oidc_issuer'] == 'https://idp.example.test'


def test_names_of_one_section_land_in_one_write_checked_by_the_field_models(row: Row) -> None:
    report = _run(
        {
            'OP_SMTP_HOST': SECRET_HOST,
            'OP_SMTP_PORT': '2525',
            'OP_SMTP_FROM': 'a@b.test',
            'OTHER': '1',
        }
    )
    assert report.imported == ['OP_SMTP_FROM', 'OP_SMTP_HOST', 'OP_SMTP_PORT']
    assert report.unhandled == ['OTHER']
    assert len(row.writes) == 1
    assert row.writes[0]['email']['port'] == 2525
    assert row.writes[0]['email']['security'] == 'starttls'
    assert 'phones' not in row.writes[0], 'a section the file does not reach stays unsaved'


def test_a_value_the_field_refuses_stops_the_import_naming_the_variable(row: Row) -> None:
    with pytest.raises(importer.ImportRefusedError) as refused:
        _run({'OP_SMTP_HOST': SECRET_HOST, 'OP_SMTP_PORT': 'abc', 'OP_SMTP_FROM': 'a@b.test'})
    assert refused.value.problems[0][0] == ('OP_SMTP_PORT',)
    assert 'abc' not in str(refused.value)
    assert SECRET_HOST not in str(refused.value)
    assert row.writes == []


@pytest.mark.parametrize('raw', ['t', 'y', 'Y', 'enabled', '2', '1.0', 'maybe'])
def test_a_boolean_is_read_as_the_start_read_it(row: Row, raw: str) -> None:
    with pytest.raises(importer.ImportRefusedError) as refused:
        _run({'OP_PHONE_HINTS': raw})
    assert refused.value.problems[0][0] == ('OP_PHONE_HINTS',)
    assert row.writes == []


@pytest.mark.parametrize(
    ('raw', 'expected'), [('yes', True), (' ON ', True), ('0', False), ('No', False)]
)
def test_the_words_the_start_took_for_a_boolean_are_taken(
    row: Row, raw: str, expected: bool
) -> None:
    _run({'OP_PHONE_HINTS': raw})
    assert row.writes[0]['phones']['hints'] is expected


@pytest.mark.parametrize('raw', ['5.0', '1e3', '0x19', '25 000'])
def test_an_integer_is_read_as_the_start_read_it(row: Row, raw: str) -> None:
    with pytest.raises(importer.ImportRefusedError) as refused:
        _run({'OP_SMTP_HOST': 'mail.test', 'OP_SMTP_FROM': 'a@b.test', 'OP_SMTP_PORT': raw})
    assert refused.value.problems[0][0] == ('OP_SMTP_PORT',)
    assert row.writes == []


def test_a_number_the_start_took_is_taken_with_its_spaces_stripped(row: Row) -> None:
    _run({'OP_SMTP_HOST': 'mail.test', 'OP_SMTP_FROM': 'a@b.test', 'OP_SMTP_PORT': ' 2525 '})
    assert row.writes[0]['email']['port'] == 2525


@pytest.mark.parametrize(('raw', 'kept'), [('-3', 0), ('0', 0), ('7', 7)])
def test_a_keep_count_of_zero_or_less_keeps_every_export_as_it_did(
    row: Row, raw: str, kept: int
) -> None:
    _run({'OP_EXPORT_KEEP_LAST': raw})
    assert row.writes[0]['exports'] == {'keep_last': kept}


def test_a_refusal_never_carries_a_value_not_even_a_host_or_a_parser_message(row: Row) -> None:
    public = '93.184.216.34'

    def broken(raw: str) -> list[str]:
        raise ValueError(f'cannot read {raw}')

    handlers = {
        **HANDLE,
        'OP_SMTP_SECURITY': ServerField('email', 'security'),
        'OP_OIDC_SCOPES': ServerField('sign_in', 'oidc_scopes', broken),
    }
    for values, secret in (
        ({'OP_SMTP_HOST': public, 'OP_SMTP_FROM': 'a@b.test', 'OP_SMTP_SECURITY': 'none'}, public),
        ({'OP_OIDC_SCOPES': 'scope-value-x'}, 'scope-value-x'),
        (
            {'OP_SMTP_HOST': 'mail.test', 'OP_SMTP_FROM': 'a@b.test', 'OP_SMTP_SECURITY': 'ssl-x'},
            'ssl-x',
        ),
    ):
        with pytest.raises(importer.ImportRefusedError) as refused:
            importer.import_values(SESSION, values, handlers=handlers)
        assert refused.value.problems
        assert secret not in str(refused.value.problems)
        assert secret not in str(refused.value)
    assert row.writes == []


def test_a_refusal_in_one_section_writes_nothing_of_another(row: Row) -> None:
    with pytest.raises(importer.ImportRefusedError):
        _run({'OP_PHONE_HINTS': 'off', 'OP_SMTP_PORT': '0'})
    assert row.writes == []


def test_a_half_set_mail_account_is_refused_as_the_start_check_refused_it(row: Row) -> None:
    with pytest.raises(importer.ImportRefusedError) as refused:
        _run({'OP_SMTP_PORT': '25'})
    assert refused.value.problems
    assert row.writes == []


@pytest.mark.parametrize(
    ('values', 'named'),
    [
        ({'OP_SMTP_HOST': SECRET_HOST}, ('OP_SMTP_HOST', 'OP_SMTP_FROM')),
        ({'OP_SMTP_FROM': 'a@b.test'}, ('OP_SMTP_FROM', 'OP_SMTP_HOST')),
    ],
)
def test_a_half_set_mail_account_names_the_variable_to_add(
    row: Row, values: dict[str, str], named: tuple[str, ...]
) -> None:
    """RR12: a host alone was refused as "OP_SMTP_HOST: ... sender: must be set", which sent the person to the one
    line that was right; the refusal names the missing variable too."""
    with pytest.raises(importer.ImportRefusedError) as refused:
        _run(values)
    ((names, _why),) = refused.value.problems
    assert names == named
    assert SECRET_HOST not in str(refused.value)
    assert row.writes == []


def test_a_section_the_app_already_holds_is_never_overwritten(row: Row) -> None:
    row.stored = repo.Stored({'email': {'host': 'ui.example', 'sender': 'x@y.test'}}, 3)
    report = _run(
        {'OP_SMTP_HOST': SECRET_HOST, 'OP_SMTP_FROM': 'a@b.test', 'OP_PHONE_HINTS': 'off'}
    )
    assert report.kept == ['OP_SMTP_FROM', 'OP_SMTP_HOST']
    assert report.imported == ['OP_PHONE_HINTS']
    assert row.writes[0]['email'] == {'host': 'ui.example', 'sender': 'x@y.test'}
    assert row.writes[0]['phones']['hints'] is False


def test_running_it_twice_changes_nothing_the_second_time(row: Row) -> None:
    values = {'OP_PHONE_HINTS': 'off'}
    assert _run(values).imported == ['OP_PHONE_HINTS']
    again = _run(values)
    assert (again.imported, again.kept) == ([], ['OP_PHONE_HINTS'])
    assert len(row.writes) == 1


def test_a_blank_value_is_an_unset_one_and_a_list_is_parsed_by_its_handler(row: Row) -> None:
    report = _run({'OP_SMTP_HOST': '  ', 'OP_OIDC_SCOPES': 'openid email'})
    assert report.imported == ['OP_OIDC_SCOPES']
    assert row.writes[0]['sign_in']['oidc_scopes'] == ['openid', 'email']
    assert 'email' not in row.writes[0]


def test_a_write_that_meets_another_writer_reads_again_and_keeps_the_other_sections(
    row: Row,
) -> None:
    row.conflicts = 1
    report = _run({'OP_PHONE_HINTS': 'off'})
    assert report.kept == ['OP_PHONE_HINTS'], 'the other writer saved the section first'


def test_a_write_that_keeps_meeting_other_writers_gives_up(
    row: Row, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always(*_a: Any, **_k: Any) -> int:
        raise RevisionConflictError(2)

    monkeypatch.setattr(importer.repo, 'write_sync', always)
    with pytest.raises(importer.ImportRefusedError, match='kept changing'):
        _run({'OP_PHONE_HINTS': 'off'})


def test_the_command_prints_names_only_and_exits_2_on_a_refusal(
    row: Row, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from contextlib import contextmanager

    from src.services.settings_import import __main__ as command

    @contextmanager
    def tx(session: Any, _reason: str) -> Any:
        yield session

    class _Session:
        def __enter__(self) -> _Session:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def rollback(self) -> None:
            return None

    monkeypatch.setattr(command, 'Session', lambda _engine: _Session())
    monkeypatch.setattr(command, 'get_sync_engine', lambda: None)
    monkeypatch.setattr(command, 'sync_deployment_tx', tx)
    monkeypatch.setattr(
        command,
        'import_values',
        lambda s, v, strict=False: importer.import_values(s, v, handlers=HANDLE, strict=strict),
    )
    good = tmp_path / 'good.env'
    good.write_text(
        f'OP_SMTP_HOST="{SECRET_HOST}"\nOP_SMTP_FROM=a@b.test\n# OP_PHONE_HINTS=off\nOTHER=1\n'
    )
    assert command.run(good, strict=False) == 0
    out = capsys.readouterr().out
    assert 'imported: OP_SMTP_FROM, OP_SMTP_HOST' in out
    assert 'OTHER' in out
    assert SECRET_HOST not in out
    assert 'a@b.test' not in out
    assert command.run(good, strict=True) == 2
    assert 'no handler' in capsys.readouterr().err
    bad = tmp_path / 'bad.env'
    bad.write_text('OP_SMTP_PORT=abc\nOP_SMTP_HOST=x\nOP_SMTP_FROM=a@b.test\n')
    assert command.run(bad, strict=False) == 2
    err = capsys.readouterr().err
    assert 'OP_SMTP_PORT' in err
    assert 'abc' not in err


def test_a_supplied_plate_detector_on_an_upgrade_turns_no_model_off(row: Row) -> None:
    report = importer.import_values(
        SESSION, {'OP_UPGRADE_PLATE_DETECTOR_SUPPLIED': '1'}, strict=True
    )

    assert report.imported == ['OP_UPGRADE_PLATE_DETECTOR_SUPPLIED']
    (written,) = row.writes
    assert ServerSettings.from_document(written).models.turned_off == ()
    # without it the app serves the default of a fresh install: the plate models off
    assert ServerSettings().models.turned_off != ()


def test_the_models_already_switched_in_the_app_are_kept(row: Row) -> None:
    row.stored = repo.Stored({'models': {'turned_off': ['plate_detector']}}, 3)

    report = importer.import_values(
        SESSION, {'OP_UPGRADE_PLATE_DETECTOR_SUPPLIED': '1'}, strict=True
    )

    assert report.kept == ['OP_UPGRADE_PLATE_DETECTOR_SUPPLIED']
    assert row.writes == []
