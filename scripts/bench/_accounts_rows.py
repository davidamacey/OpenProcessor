"""The row table: each row of the gate and the function that runs it (lane EK13)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scripts.bench import (
    _accounts_rows_access as access,
    _accounts_rows_creds as creds,
    _accounts_rows_data as data,
    _accounts_rows_sso as sso,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from scripts.bench._accounts_ctx import Ctx

ROW_FUNCS: dict[str, Callable[[Ctx], dict[str, Any]]] = {
    'bootstrap': access.row_bootstrap,
    'anonymous': access.row_anonymous,
    'isolation': access.row_isolation,
    'csrf': access.row_csrf,
    'sessions': creds.row_sessions,
    'passwords': creds.row_passwords,
    'timing': creds.row_timing,
    'keys': creds.row_keys,
    'limits': creds.row_limits,
    'jobs': data.row_jobs,
    'quota': data.row_quota,
    'locked': data.row_locked,
    'oidc': sso.row_oidc,
    'passkeys': sso.row_passkeys,
}
