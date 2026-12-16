"""The "stop these emails" line of a notification email opens Cropwright's confirmation page, not the API's
JSON; the one-click header (RFC 8058) keeps the API address, the only one a mail client can POST to."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.services.periodic import share_notify
from src.services.sharing.email.compose import Mail, build_message


if TYPE_CHECKING:
    from email.message import EmailMessage

PUBLIC = 'https://photos.example.test'
API = f'{PUBLIC}/curation/notifications/unsubscribe/tok'
PAGE = f'{PUBLIC}/unsubscribe/tok'


def _text(message: EmailMessage) -> str:
    body = message.get_body(('plain',))
    assert body is not None
    return str(body.get_content())


def test_the_links_of_a_token_are_the_api_post_address_and_the_cropwright_page() -> None:
    assert share_notify.unsubscribe_links(PUBLIC, 'tok') == (API, PAGE)


def test_the_body_links_the_page_and_the_header_keeps_the_api_address() -> None:
    message = build_message(
        Mail(
            kind='album_shared',
            to_address='sam@example.test',
            to_name='Sam',
            link=f'{PUBLIC}/shared/albums/0190aaaa-0000-7000-8000-000000000001',
            unsubscribe_url=API,
            unsubscribe_page_url=PAGE,
        ),
        sender='photos@example.test',
    )
    assert message['List-Unsubscribe'] == f'<{API}>'
    assert PAGE in _text(message)
    assert API not in _text(message)
    html = message.get_body(('html',))
    assert html is not None
    assert f'href="{PAGE}"' in str(html.get_content())
