"""The ``oidc_claims`` row: what the real provider (Dex) cannot carry or sign (lane EK13).

Dex puts no quota claim in a token and no honest provider signs a token for another issuer or audience, so this
row runs against the test provider of ``docker/test/fake_oidc.py`` (overlay ``compose.oidc-claims.yml``), which
signs whatever claims the authorization request names with the key it publishes. Each case is one sign-in
through the app's real start and callback routes; the app's own checks (``oidc_provider.check_claims``) are what
refuse a forged token, and the database says whether an account was made or a quota changed.
"""

from __future__ import annotations

import json
import secrets
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from scripts.bench import _accounts_dex as dex
from scripts.bench._accounts_judge_creds import judge_oidc_claims
from scripts.bench._accounts_provider import CLIENT_ID, set_provider
from scripts.bench._accounts_rows_sso import _callback, _refused, _start


if TYPE_CHECKING:
    from scripts.bench._accounts_ctx import Ctx
    from scripts.bench._accounts_http import Client, Reply

FAKE_BASE = 'http://fake-oidc:5556'
FAKE_ISSUER = f'{FAKE_BASE}/idp'
GIB = 1024**3


def authorization_url(start: str, email: str, sub: str, **fake: str) -> str:
    """The app's authorization address with the person and the claims the test provider should sign."""
    named = {'fake_email': email, 'fake_sub': sub, **fake}
    return f'{start}{"&" if "?" in start else "?"}{urlencode(named)}'


def _login(ctx: Ctx, email: str, sub: str, **fake: str) -> tuple[Client, Reply]:
    client = ctx.new_client()
    start = _start(client)
    if not start.startswith(FAKE_BASE):
        raise RuntimeError(
            f'the app starts sign-in at {start.split("?")[0]}, not at the test provider {FAKE_BASE}: '
            'bring the stack up with docker/test/compose.oidc-claims.yml'
        )
    url = authorization_url(start, email, sub, **fake)
    back = dex.authorize(ctx.stack, ctx.options.py_service, url, '', '', provider_base=FAKE_BASE)
    return client, _callback(client, back)


def _quota(ctx: Ctx, email: str) -> int | None:
    rows = ctx.stack.query('select quota_bytes from users where email = {e}', e=email)
    return int(rows[0][0]) if rows and rows[0][0] else None


def _accounts(ctx: Ctx, email: str) -> int:
    return int(ctx.stack.query('select count(*) from users where email = {e}', e=email)[0][0])


def _applied(ctx: Ctx, email: str) -> int:
    rows = ctx.stack.query(
        "select count(*) from audit_events where kind = 'oidc_claims_applied' and subject_user_key = "
        '(select user_key from users where email = {e})',
        e=email,
    )
    return int(rows[0][0])


def _quota_walk(ctx: Ctx) -> dict[str, Any]:
    run = secrets.token_hex(4)
    email, sub = f'claims-{run}@example.test', f'claims-{run}'
    out: dict[str, Any] = {}
    _, first = _login(ctx, email, sub, fake_claims=json.dumps({'quota_gib': 3}))
    out['quota_on_auto_create'] = first.status == 303 and _quota(ctx, email) == 3 * GIB
    _login(ctx, email, sub, fake_claims=json.dumps({'quota_gib': 5}))
    out['quota_changes_with_the_claim'] = _quota(ctx, email) == 5 * GIB
    for name, claim in (
        ('absent', {}),
        ('negative', {'quota_gib': -1}),
        ('boolean', {'quota_gib': True}),
        ('text', {'quota_gib': '9'}),
    ):
        _login(ctx, email, sub, fake_claims=json.dumps(claim))
        out[f'quota_kept_when_{name}'] = _quota(ctx, email) == 5 * GIB
    out['quota_audited_once_per_change'] = _applied(ctx, email) == 2
    return out


FORGERIES = (
    ('foreign_issuer', {'fake_iss': 'https://elsewhere.example/idp'}),
    ('foreign_audience', {'fake_aud': json.dumps('another-client')}),
    ('several_audiences_without_azp', {'fake_aud': json.dumps([CLIENT_ID, 'another-client'])}),
    ('another_azp', {'fake_azp': 'another-client'}),
    ('expired_token', {'fake_exp': '-600'}),
)


def _forgery_walk(ctx: Ctx) -> dict[str, Any]:
    """Each forged token is refused with no cookie and no account made for the person it names."""
    out: dict[str, Any] = {}
    for name, fake in FORGERIES:
        email = f'forged-{secrets.token_hex(4)}@example.test'
        _, reply = _login(ctx, email, f'forged-{name}', **fake)
        out[f'{name}_refused'] = _refused(reply) and _accounts(ctx, email) == 0
    return out


def row_oidc_claims(ctx: Ctx) -> dict[str, Any]:
    set_provider(ctx, FAKE_ISSUER, quota_claim='quota_gib')
    return judge_oidc_claims({**_quota_walk(ctx), **_forgery_walk(ctx)})
