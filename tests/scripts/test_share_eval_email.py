"""The email row of the sharing evaluation kit (lane EK15): what its digest and retry checks count, on a fake
mailbox. No stack, no network."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from scripts.bench import _share_wire as w


if TYPE_CHECKING:
    import pytest


class _Mailbox:
    """What Mailpit holds: ``chaos`` is on while the sender fails, and a message to the editor about a title is
    delivered only after it is off (the outbox's retry)."""

    def __init__(self) -> None:
        self.chaos = False
        self.title = ''
        self.mails: list[dict[str, Any]] = [
            {'subject': 'Ek shared the album ek15 matrix with you', 'to': ['editor@example.test']}
        ]

    def request(self, method: str, path: str, body: Any = None) -> Any:
        if method == 'PUT' and path.endswith('/chaos'):
            self.chaos = bool(body)
            if not self.chaos and self.title:
                self.mails.append(
                    {
                        'subject': f'Ek shared the album {self.title} with you',
                        'to': ['editor@example.test'],
                    }
                )
        return {}


def test_the_retry_row_counts_only_the_mail_of_its_own_new_album(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.bench import _share_rows_roles as roles

    box = _Mailbox()

    def album(_run: Any, title: str, _photos: int) -> dict[str, str]:
        box.title = title
        return {'album_id': 'a1', 'share_id': 's1'}

    owner = SimpleNamespace(send=lambda *a, **k: SimpleNamespace())
    run = SimpleNamespace(
        person=lambda _n: owner,
        world=SimpleNamespace(
            lib=lambda: '/lib',
            accounts={'editor': {'email': 'editor@example.test', 'user_id': 'u'}},
        ),
    )
    monkeypatch.setattr(roles, 'album_with_title', album)
    monkeypatch.setattr(roles, 'mail', lambda _run: box.request)
    monkeypatch.setattr(roles, 'messages', lambda _run: box.mails)
    monkeypatch.setattr(roles.time, 'sleep', lambda _s: None)
    ticks = iter(range(10_000))
    monkeypatch.setattr(roles.time, 'monotonic', lambda: next(ticks) * 10.0)
    checks = {c.name: c for c in roles.chaos_checks(run)}  # type: ignore[arg-type]
    assert checks['retry_with_backoff'].ok
    assert checks['retry_with_backoff'].measured == (0, 1)


def test_the_digest_row_uploads_as_a_guest_and_reads_the_owners_one_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.bench import _share_rows_roles as roles

    sent: list[str] = []
    title_of: dict[str, str] = {}
    guest = SimpleNamespace(send=lambda *a, **k: SimpleNamespace(json=dict))
    owner = SimpleNamespace(send=lambda *a, **k: SimpleNamespace())

    def album(_run: Any, title: str, _photos: int) -> dict[str, str]:
        title_of['t'] = title
        return {'album_id': 'a1', 'share_id': 's1'}

    def mails(_run: Any) -> list[dict[str, Any]]:
        if not sent:
            return []
        return [
            {
                'subject': f'3 new in {title_of["t"]}',
                'to': ['owner@example.test'],
                'text': '',
                'html': '',
                'headers': {},
                'bcc': [],
            },
            {'subject': '5 new in another album', 'to': ['owner@example.test']},
        ]

    run = SimpleNamespace(
        person=lambda _n: owner,
        open_link=lambda _l: guest,
        world=SimpleNamespace(
            lib=lambda: '/lib', accounts={'owner': {'email': 'owner@example.test'}}, public_url=None
        ),
        front=SimpleNamespace(base_url='https://op.example'),
        manifest=SimpleNamespace(of_kind=lambda _k: []),
    )
    monkeypatch.setattr(roles, 'album_with_title', album)
    monkeypatch.setattr(roles.prep, 'make_link', lambda *a, **k: {'link_id': 'l1'})
    monkeypatch.setattr(roles, 'link_image_ids', lambda *_a: set())
    monkeypatch.setattr(roles, 'new_jpeg', lambda _r, n: (f'{n}.jpg', b'x'))

    def upload(*_a: Any) -> Any:
        sent.append('up')
        return SimpleNamespace(json=lambda: {'results': [{'status': 'success'}] * 3})

    monkeypatch.setattr(roles, 'share_upload', upload)
    monkeypatch.setattr(roles, 'wait_added', lambda *_a: set())
    monkeypatch.setattr(roles, 'link_reader', lambda *_a: None)
    monkeypatch.setattr(roles, 'messages', mails)
    monkeypatch.setattr(roles.judge, 'email_problems', lambda *_a: [])
    monkeypatch.setattr(roles, 'forbidden_words', lambda _r: [])
    monkeypatch.setattr(roles.time, 'sleep', lambda _s: None)
    ticks = iter(range(10_000))
    monkeypatch.setattr(roles.time, 'monotonic', lambda: next(ticks) * 10.0)
    (check,) = roles.digest_check(run)  # type: ignore[arg-type]
    assert check.name == 'one_digest'
    assert check.ok
    assert check.measured[:3] == (3, 1, 1)


def test_the_digest_window_of_the_kit_is_the_products() -> None:
    from scripts.bench import _share_rows_roles as roles
    from src.domain.share_words import DIGEST_WINDOW

    assert DIGEST_WINDOW.total_seconds() == w.DIGEST_WINDOW_MINUTES * 60
    assert DIGEST_WINDOW.total_seconds() + 60 < roles.DIGEST_WAIT_S
