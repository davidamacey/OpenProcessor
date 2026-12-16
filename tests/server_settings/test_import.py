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
    server_fields = {n: h for n, h in registered().items() if isinstance(h, ServerField)}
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
        command, 'import_values', lambda s, v: importer.import_values(s, v, handlers=HANDLE)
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
