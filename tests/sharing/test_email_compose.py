"""The message of each kind and the sender (chapter 15 L-EM): words, counts and a link; both unsubscribe headers;
one line in every header; a fake ``smtplib.SMTP`` stands in for the server, so nothing is sent."""

from __future__ import annotations

import logging
import smtplib
from typing import TYPE_CHECKING, Any, Literal

import pytest

from src.config.smtp import SmtpSettings
from src.domain.share_words import NOTIFICATION_WORDS
from src.services.sharing.email import send
from src.services.sharing.email.compose import ComposeError, Mail, build_message


if TYPE_CHECKING:
    from email.message import EmailMessage


PUBLIC = 'https://photos.example.test'
UNSUB = f'{PUBLIC}/curation/notifications/unsubscribe/tok'
UNSUB_PAGE = f'{PUBLIC}/unsubscribe/tok'
FILE_NAME = 'IMG_4471.jpg'
PLACE = 'Lisbon'
PERSON = 'Ana Pereira'
COMMENT = 'what a lovely beach day'


def _mail(kind: str, **more: Any) -> Mail:
    base: dict[str, Any] = {
        'kind': kind,
        'to_address': 'sam@example.test',
        'to_name': 'Sam',
        'link': f'{PUBLIC}/shared/albums/0190aaaa-0000-7000-8000-000000000001',
        'sharer': 'Robin',
        'album': 'Summer 2026',
        'count': 3,
        'unsubscribe_url': UNSUB,
        'unsubscribe_page_url': UNSUB_PAGE,
    }
    return Mail(**{**base, **more})


KINDS = [w.kind for w in NOTIFICATION_WORDS]


def _text(message: EmailMessage) -> str:
    body = message.get_body(('plain',))
    assert body is not None
    return str(body.get_content())


@pytest.mark.parametrize('kind', KINDS)
def test_every_kind_has_both_unsubscribe_headers_and_one_https_address(kind: str) -> None:
    message = build_message(_mail(kind), sender='photos@example.test')
    assert message['List-Unsubscribe'] == f'<{UNSUB}>'
    assert message['List-Unsubscribe-Post'] == 'List-Unsubscribe=One-Click'
    assert message['Message-ID'].endswith('@example.test>')
    assert message['Date']
    assert UNSUB_PAGE in _text(message)


@pytest.mark.parametrize('kind', KINDS)
def test_no_file_name_place_person_name_or_comment_text_is_in_any_kind(kind: str) -> None:
    message = build_message(_mail(kind), sender='photos@example.test')
    everything = message.as_string() + _text(message)
    for secret in (FILE_NAME, PLACE, PERSON, COMMENT):
        assert secret not in everything
    assert (
        'Robin' in everything or kind == 'photos_added'
    )  # the sharer's display name, the one name allowed
    assert message.get_body(('html',)) is not None
    assert not [p for p in message.walk() if p.get_content_maintype() == 'image']


def test_a_digest_says_the_count_and_the_album() -> None:
    message = build_message(_mail('photos_added', count=20), sender='photos@example.test')
    assert message['Subject'] == '20 new in Summer 2026'
    assert '20 photos were added' in _text(message)


def test_a_comment_email_names_the_commenter_and_the_album_only() -> None:
    message = build_message(_mail('comment_added'), sender='photos@example.test')
    assert message['Subject'] == 'Robin commented on Summer 2026'


def test_a_title_with_line_breaks_makes_a_one_line_header() -> None:
    message = build_message(
        _mail('album_shared', album='Summer\r\nBcc: spy@example.test', sharer='Rob\nin'),
        sender='photos@example.test',
    )
    assert '\n' not in message['Subject'].replace('\r\n ', '')
    assert message['Bcc'] is None
    assert message['Subject'] == 'Rob in shared the album Summer Bcc: spy@example.test with you'


def test_the_link_is_the_account_page_of_the_share_never_a_link_key() -> None:
    message = build_message(_mail('album_shared'), sender='photos@example.test')
    assert f'{PUBLIC}/shared/albums/' in _text(message)
    assert '#' not in _text(message)


def test_a_setup_link_has_no_unsubscribe_header() -> None:
    message = build_message(
        Mail(
            kind='account_link',
            to_address='sam@example.test',
            to_name='Sam',
            link=f'{PUBLIC}/setup/abc',
        ),
        sender='photos@example.test',
    )
    assert message['List-Unsubscribe'] is None
    assert f'{PUBLIC}/setup/abc' in _text(message)


def test_an_unsubscribe_address_that_is_not_https_is_refused() -> None:
    with pytest.raises(ComposeError):
        build_message(
            _mail('album_shared', unsubscribe_page_url='http://photos.example.test/u/x'),
            sender='photos@example.test',
        )


def test_a_recipient_address_with_a_line_break_is_refused() -> None:
    with pytest.raises(ComposeError):
        build_message(
            _mail('album_shared', to_address='a@example.test\r\nBcc: b@example.test'),
            sender='photos@example.test',
        )


# --- the sender, with a fake smtplib.SMTP -------------------------------------------------------------------


class FakeSmtp:
    def __init__(self, fail: Exception | None = None) -> None:
        self.sent: list[EmailMessage] = []
        self.calls: list[str] = []
        self.fail = fail

    def send_message(self, message: EmailMessage) -> dict[str, Any]:
        self.calls.append('send_message')
        if self.fail is not None:
            raise self.fail
        self.sent.append(message)
        return {}

    def quit(self) -> None:
        self.calls.append('quit')

    def close(self) -> None:
        self.calls.append('close')


def _settings(
    security: Literal['starttls', 'tls', 'none'] = 'starttls', host: str = 'mail.example.test'
) -> SmtpSettings:
    return SmtpSettings(
        host=host,
        port=587,
        security=security,
        username=None,
        sender='photos@example.test',
    )


def test_the_mailer_opens_one_connection_for_many_messages_and_quits() -> None:
    fake, opened = FakeSmtp(), []

    def connector(settings: SmtpSettings) -> Any:
        opened.append(settings)
        return fake

    message = build_message(_mail('album_shared'), sender='photos@example.test')
    with send.Mailer(_settings(), connector=connector) as mailer:
        mailer.send(message)
        mailer.send(message)
    assert len(opened) == 1
    assert len(fake.sent) == 2
    assert fake.calls[-1] == 'quit'


@pytest.mark.parametrize(
    ('error', 'code'),
    [
        (smtplib.SMTPRecipientsRefused({'a@example.test': (550, b'no')}), 'smtp_recipient'),
        (smtplib.SMTPResponseException(451, 'try later'), 'smtp_refused'),
        (smtplib.SMTPServerDisconnected('gone'), 'smtp_unreachable'),
        (TimeoutError('slow'), 'smtp_unreachable'),
    ],
)
def test_a_failed_send_keeps_a_code_and_no_text_and_drops_the_connection(
    error: Exception, code: str
) -> None:
    fake = FakeSmtp(fail=error)
    message = build_message(_mail('album_shared'), sender='photos@example.test')
    mailer = send.Mailer(_settings(), connector=lambda _s: fake)
    with pytest.raises(send.SendError) as caught:
        mailer.send(message)
    assert caught.value.code == code
    assert 'try later' not in str(caught.value)
    assert fake.calls[-1] == 'close' or code == 'smtp_recipient'


@pytest.mark.parametrize(
    ('error', 'permanent'),
    [
        (smtplib.SMTPResponseException(451, 'try later'), False),
        (smtplib.SMTPResponseException(421, 'closing'), False),
        (smtplib.SMTPSenderRefused(451, b'busy', 'a@example.test'), False),
        (smtplib.SMTPSenderRefused(550, b'no', 'a@example.test'), True),
        (smtplib.SMTPDataError(554, 'spam'), True),
        (smtplib.SMTPRecipientsRefused({'a@example.test': (451, b'greylisted')}), False),
        (smtplib.SMTPRecipientsRefused({'a@example.test': (550, b'no such user')}), True),
        (
            smtplib.SMTPRecipientsRefused(
                {'a@example.test': (550, b'no'), 'b@example.test': (451, b'later')}
            ),
            False,
        ),
        (smtplib.SMTPAuthenticationError(535, b'bad password'), False),
        (smtplib.SMTPServerDisconnected('gone'), False),
        (TimeoutError('slow'), False),
    ],
)
def test_only_a_5xx_answer_is_permanent_and_a_4xx_is_retried(
    error: Exception, permanent: bool
) -> None:
    """RFC 5321 section 4.2.1: 4yz is transient (the sender tries again), 5yz is permanent (it does not). A bad
    password is the owner's to fix, so the mail waits."""
    mailer = send.Mailer(_settings(), connector=lambda _s: FakeSmtp(fail=error))
    message = build_message(_mail('album_shared'), sender='photos@example.test')
    with pytest.raises(send.SendError) as caught:
        mailer.send(message)
    assert caught.value.permanent is permanent


@pytest.mark.asyncio
async def test_none_security_to_a_public_host_is_refused_and_to_a_private_one_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def locality(url: str) -> str:
        return 'external' if 'public' in url else 'private'

    monkeypatch.setattr(send, 'acompute_locality', locality)
    with pytest.raises(send.SendError) as caught:
        await send.require_private_host(_settings('none', 'public.example.test'))
    assert caught.value.code == 'smtp_not_private'
    await send.require_private_host(_settings('none', 'mail.lan'))
    await send.require_private_host(
        _settings('starttls', 'public.example.test')
    )  # encrypted: any host


def test_the_real_connect_uses_starttls_with_a_default_context_and_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[Any] = []

    class Spy(FakeSmtp):
        def __init__(self, host: str, port: int, timeout: float) -> None:
            super().__init__()
            events.append(('SMTP', host, port, timeout))

        def starttls(self, context: Any) -> None:
            events.append(('starttls', type(context).__name__))

    monkeypatch.setattr(send.smtplib, 'SMTP', Spy)
    send.connect(_settings())
    assert events == [('SMTP', 'mail.example.test', 587, 20), ('starttls', 'SSLContext')]


def test_the_real_connect_uses_tls_from_the_first_byte(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[Any] = []

    class SpyTls(FakeSmtp):
        def __init__(self, host: str, port: int, timeout: float, context: Any) -> None:
            super().__init__()
            events.append(('SMTP_SSL', host, port, timeout, type(context).__name__))

    monkeypatch.setattr(send.smtplib, 'SMTP_SSL', SpyTls)
    send.connect(_settings('tls'))
    assert events == [('SMTP_SSL', 'mail.example.test', 587, 20, 'SSLContext')]


def test_a_password_never_reaches_a_log_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    secret = tmp_path / 'password'
    secret.write_text('hunter2-very-secret', encoding='utf-8')
    settings = SmtpSettings(
        host='mail.example.test',
        port=587,
        security='starttls',
        username='robin',
        sender='photos@example.test',
        password_file=secret,
    )

    class Login(FakeSmtp):
        def __init__(self, *_a: Any, **_k: Any) -> None:
            super().__init__()

        def starttls(self, context: Any) -> None:
            return None

        def login(self, user: str, password: str) -> None:
            raise smtplib.SMTPAuthenticationError(535, b'bad credentials for hunter2-very-secret')

    monkeypatch.setattr(send.smtplib, 'SMTP', Login)
    with caplog.at_level(logging.DEBUG):
        mailer = send.Mailer(settings)
        with pytest.raises(send.SendError) as caught:
            mailer.send(build_message(_mail('album_shared'), sender='photos@example.test'))
    assert caught.value.code == 'smtp_refused'
    assert 'hunter2' not in caplog.text
    assert 'hunter2' not in repr(caught.value)


def test_a_long_unsubscribe_address_is_written_literally_on_the_wire() -> None:
    """RFC 2369 (List-Unsubscribe) and RFC 8058 want the literal ``<https://...>``. Python's default policy
    folds a header token longer than 78 characters into RFC 2047 encoded words, which no mail client of
    the one-click kind finds the address in (gate op-gate34, finding P2)."""
    long_url = f'{PUBLIC}/curation/notifications/unsubscribe/' + 'a' * 43
    message = build_message(
        _mail('album_shared', unsubscribe_url=long_url), sender='p@example.test'
    )
    wire = message.as_bytes()
    assert f'List-Unsubscribe: <{long_url}>\n'.encode() in wire
    assert b'=?utf-8?' not in wire
