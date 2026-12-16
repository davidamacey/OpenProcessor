"""The email row of the sharing kit sets the stack's mail server through the admin settings route, never the environment."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from scripts.bench import _share_rows_roles as roles
from scripts.bench._share_run import Run
from tests._fake_args import fake_as


def test_the_email_row_sets_the_mail_server_through_the_settings_route_not_the_environment() -> (
    None
):
    sent: list[tuple[str, str, Any]] = []

    def send(method: str, path: str, *, json: Any = None) -> Any:
        sent.append((method, path, json))
        return SimpleNamespace(status=200, code=None, json=lambda: {'revision': 4})

    admin = SimpleNamespace(send=send)
    run = fake_as(
        Run,
        SimpleNamespace(
            person=lambda name: admin, world=SimpleNamespace(accounts={'owner': {'password': 'pw'}})
        ),
    )
    roles.set_mail_server(run, on=True)
    roles.set_mail_server(run, on=False)

    patches = [body for method, path, body in sent if method == 'PATCH']
    assert [p['expected_revision'] for p in patches] == [4, 4]
    assert patches[0]['email'] == {
        'host': 'mailpit',
        'port': 1025,
        'security': 'none',
        'sender': 'share-eval@example.test',
    }
    assert patches[1]['email'] == {'host': None, 'port': None, 'username': None, 'sender': None}
    assert {path for method, path, _ in sent if method == 'PATCH'} == {'/curation/admin/settings'}
    assert any(path.endswith('/reauth') for _, path, _ in sent), (
        'the write asks for a step-up first'
    )
