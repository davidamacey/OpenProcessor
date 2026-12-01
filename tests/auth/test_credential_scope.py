"""The credential module may open a deployment transaction and bind the system; no other accounts module may."""

from __future__ import annotations

from typing import Any

import pytest

from src.db.scope_allowlist import DEPLOYMENT_TX_MODULES, SYSTEM_ACTOR_MODULES
from src.db.session import ScopeNotAllowedError, deployment_tx, system_actor


def _call_from(module: str, expression: str) -> Any:
    code = compile(f'result = {expression}', f'/srv/{module.replace(".", "/")}.py', 'exec')
    namespace: dict[str, Any] = {
        '__name__': module,
        'deployment_tx': deployment_tx,
        'system_actor': system_actor,
        'session': object(),
    }
    exec(code, namespace)  # a caller frame with a chosen module name
    return namespace['result']


@pytest.mark.parametrize(
    'module', ['src.services.accounts.credentials', 'src.services.accounts.deletion']
)
def test_the_credential_modules_may_open_a_deployment_transaction_and_bind_the_system(
    module: str,
) -> None:
    assert module in DEPLOYMENT_TX_MODULES
    assert module in SYSTEM_ACTOR_MODULES
    assert _call_from(module, "deployment_tx(session, 'a credential lookup')") is not None
    with _call_from(module, "system_actor('a credential lookup')") as actor:
        assert actor.kind == 'system'


@pytest.mark.parametrize(
    'module',
    [
        'src.services.accounts.passwords',
        'src.services.accounts.sessions',
        'src.services.accounts.setup_links',
        'src.routers.curation.auth',
    ],
)
def test_the_other_accounts_modules_may_not(module: str) -> None:
    with pytest.raises(ScopeNotAllowedError):
        _call_from(module, "deployment_tx(session, 'x')")
    with pytest.raises(ScopeNotAllowedError):
        _call_from(module, "system_actor('x')")
