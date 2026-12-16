"""Set the single sign-on provider of the gate stack through the admin settings route (plan 25 card E7).

The overlays ``compose.oidc.yml`` and ``compose.oidc-claims.yml`` no longer pass the provider as environment: the
sign-in section of the server settings holds it, so the rows of the accounts kit write it as the owner, the way an
administrator does on the screen (step-up, then the revision of the read, then the change).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _accounts_wire as wire
from scripts.bench._accounts_rows_access import reauth


if TYPE_CHECKING:
    from scripts.bench._accounts_ctx import Ctx

CLIENT_ID: Final = 'op-gate'
SCOPES: Final = ('openid', 'email', 'profile', 'groups')
COUNTER_WINDOW_S: Final = 1.5
"""A change reaches another worker process within about a second (the settings counter is read once a second)."""


def set_provider(ctx: Ctx, issuer: str, *, quota_claim: str | None = None) -> None:
    """Point the app at ``issuer`` (http allowed: the gate's providers are on the compose network) with the role
    claim ``groups`` and account creation on, then wait out the counter window."""
    owner = ctx.session('a')
    reauth(owner, ctx.people['a'])
    current = owner.send('GET', wire.ADMIN_SETTINGS)
    if current.status != 200:
        raise RuntimeError(f'the server settings answered {current.status} {current.error}')
    sign_in: dict[str, Any] = {
        'oidc_issuer': issuer,
        'oidc_client_id': CLIENT_ID,
        'oidc_scopes': list(SCOPES),
        'oidc_role_claim': 'groups',
        'oidc_quota_claim': quota_claim,
        'oidc_allow_http': True,
        'oidc_auto_create': True,
    }
    saved = owner.send(
        'PATCH',
        wire.ADMIN_SETTINGS,
        json={'expected_revision': current.json()['revision'], 'sign_in': sign_in},
    )
    if saved.status != 200:
        raise RuntimeError(f'setting the provider answered {saved.status} {saved.error}')
    time.sleep(COUNTER_WINDOW_S)
