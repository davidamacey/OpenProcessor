"""The message of one email (chapter 15 INTERFACE section 11; RFC 8058, RFC 2369).

Words, counts and a link only: no picture, no photo file name, no place, no person's name but the sender's display
name, no comment text. The subject and the names are single lines (an ``EmailMessage`` refuses a line break in a
header, and every value is collapsed to one line before it gets there). A kind a person can switch off carries
``List-Unsubscribe`` with one ``https`` address and ``List-Unsubscribe-Post: List-Unsubscribe=One-Click``; the
signature that must cover both headers (RFC 8058 section 4) is the sending provider's.

Python's ``email.message.EmailMessage``: https://docs.python.org/3/library/email.message.html. The message
carries ``email.policy.default`` with ``max_line_length`` raised to the 998 characters RFC 5322 section 2.1.1
allows: at the default 78 the policy folds a header token it cannot break (a long URI has no space) into RFC 2047
encoded words, and RFC 2369 and RFC 8058 want the literal ``<https://...>``
(https://docs.python.org/3/library/email.policy.html, ``max_line_length``). ``smtplib.SMTP.send_message``
serializes with the message's own policy.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from email.message import EmailMessage
from email.policy import default as default_policy
from email.utils import formataddr, formatdate, make_msgid

from src.domain.share_words import (
    ACCOUNT_LINK_RESET,
    ACCOUNT_LINK_SETUP,
    ALBUM_FALLBACK,
    NOTIFICATION_WORDS,
    SENDER_FALLBACK,
    UNSUBSCRIBE_LINE,
    NotificationWords,
)


MAX_NAME = 80
_WORDS = {w.kind: w for w in NOTIFICATION_WORDS}
ONE_CLICK = 'List-Unsubscribe=One-Click'
MAX_LINE_LENGTH = 998
WIRE_POLICY = default_policy.clone(max_line_length=MAX_LINE_LENGTH)


class ComposeError(ValueError):
    """A mail that must not be sent: an address that is not one, or an unsubscribe address that is not https."""


@dataclass(frozen=True)
class Mail:
    """Everything one email says. ``unsubscribe_url`` (the API address a mail client POSTs to, RFC 8058) and
    ``unsubscribe_page_url`` (the confirmation page the body links) are ``None`` for a setup or reset link."""

    kind: str
    to_address: str
    to_name: str
    link: str
    sharer: str | None = None
    album: str | None = None
    count: int | None = None
    reset: bool = False
    unsubscribe_url: str | None = None
    unsubscribe_page_url: str | None = None


def one_line(value: str | None, fallback: str) -> str:
    """A name or title as one line: whitespace (a line break among it) collapses, and it is cut at a length a
    subject holds."""
    cleaned = ' '.join((value or '').split())[:MAX_NAME]
    return cleaned or fallback


def words_of(mail: Mail) -> NotificationWords:
    if mail.kind == 'account_link':
        return ACCOUNT_LINK_RESET if mail.reset else ACCOUNT_LINK_SETUP
    return _WORDS[mail.kind]


def _address(value: str) -> str:
    if any(c in value for c in '\r\n<>,;') or '@' not in value:
        msg = 'not a mail address'
        raise ComposeError(msg)
    return value


def build_message(mail: Mail, *, sender: str) -> EmailMessage:
    """The message: a plain-text part and a simple HTML part, ``Message-ID``, ``Date`` and, for a kind a
    person can turn off, both unsubscribe headers."""
    words = words_of(mail)
    values = {
        'sharer': one_line(mail.sharer, SENDER_FALLBACK),
        'album': one_line(mail.album, ALBUM_FALLBACK),
        'count': mail.count if mail.count is not None else 0,
        'link': mail.link,
    }
    text = words.body.format(**values)
    if mail.unsubscribe_url is not None:
        page = mail.unsubscribe_page_url
        if page is None or not (
            mail.unsubscribe_url.startswith('https://') and page.startswith('https://')
        ):
            msg = 'the unsubscribe address and its page must both be set and https'
            raise ComposeError(msg)
        text += '\n\n' + UNSUBSCRIBE_LINE.format(link=page)
    message = EmailMessage(policy=WIRE_POLICY)
    message['Subject'] = words.subject.format(**values)
    message['From'] = sender
    message['To'] = formataddr((one_line(mail.to_name, ''), _address(mail.to_address)))
    message['Message-ID'] = make_msgid(domain=sender.rpartition('@')[2].rstrip('>') or None)
    message['Date'] = formatdate(localtime=False)
    if mail.unsubscribe_url is not None:
        message['List-Unsubscribe'] = f'<{mail.unsubscribe_url}>'
        message['List-Unsubscribe-Post'] = ONE_CLICK
    message.set_content(text)
    message.add_alternative(_html(text, mail), subtype='html')
    return message


def _html(text: str, mail: Mail) -> str:
    """The text with each address made a link; everything else escaped."""
    escaped = html.escape(text)
    for url in (mail.link, mail.unsubscribe_page_url):
        if url:
            safe = html.escape(url)
            escaped = escaped.replace(safe, f'<a href="{safe}">{safe}</a>')
    return (
        '<html><body><p>'
        + escaped.replace('\n\n', '</p><p>').replace('\n', '<br>')
        + '</p></body></html>'
    )
