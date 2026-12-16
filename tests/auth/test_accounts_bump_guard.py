"""Every repository function that changes what a cached key lookup or cached library settings hold bumps its counter.

The API caches a key's lookup under the ``accounts`` revision and the library settings of a project under its
``project_settings:<id>`` revision (``src/db/repos/deployment_counters.py``). A write that skips the bump leaves a
revoked key or an old setting served until the entry ages out. This test reads every function of
``src/db/repos`` and fails for one that writes ``api_keys``, ``users`` or ``project_settings`` and neither bumps
nor appears in an exemption below with the reason the write changes nothing a cache holds. A new write path
is therefore a decision, not an accident.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


REPOS = Path(__file__).resolve().parents[2] / 'src' / 'db' / 'repos'
WRITERS = {'update', 'delete', 'insert', 'pg_insert'}
ACCOUNT_TABLES = {'ApiKey', 'User', '_KEYS', '_USERS'}
SETTINGS_TABLES = {'ProjectSettings'}
BUMPS = {
    'accounts': {'bump_accounts_revision', 'bump_accounts_revision_sync'},
    'settings': {'bump_settings_revision', 'bump_settings_revision_sync'},
}

EXEMPT = {
    # a person's credentials and profile: nothing a key lookup holds (kind, scopes, revocation, expiry, state, role)
    ('accounts.py', 'mark_signed_in'): 'last sign-in time',
    ('accounts.py', 'set_password'): 'password hash',
    ('accounts.py', 'store_rehash'): 'password hash',
    ('accounts.py', 'set_profile'): 'name and email',
    ('accounts.py', 'set_quota'): 'storage quota',
    ('accounts.py', 'set_display_name'): 'name',
    ('accounts.py', 'set_require_passkey'): 'sign-in policy, not a key property',
    (
        'accounts.py',
        'touch_key',
    ): 'last_used_at only (the cache entry is refreshed by credentials.touch_key)',
    ('accounts.py', 'insert_user'): 'a new person holds no key yet',
    ('account_pin.py', 'set_pin_hash'): 'PIN hash',
    ('ui_preferences.py', 'write'): 'display preferences',
    # a new key: a lookup that found nothing is never cached
    ('api_keys.py', 'insert_key'): 'a new key; negative lookups are not cached',
    ('api_keys.py', 'insert_job_key'): 'a new key; negative lookups are not cached',
    (
        'api_keys.py',
        'delete_dead_job_keys',
    ): 'deletes keys that expired long ago; expiry is checked per request',
    # the restore writes a copy of the database that is not served until the swap, then bumps (revoke_job_keys)
    ('backup_accounts.py', 'update_people'): 'the restored copy, before the swap',
    ('backup_accounts.py', 'insert_people'): 'the restored copy, before the swap',
    ('backup_accounts.py', 'set_created_by'): 'the restored copy, before the swap',
    ('backup_accounts.py', 'disable_people'): 'the restored copy, before the swap',
    ('backup_accounts.py', 'insert_keys'): 'the restored copy, before the swap',
    ('backup_accounts.py', 'revoke_keys'): 'the restored copy, before the swap',
    ('backup_accounts.py', 'revoke_services_not_in'): 'the restored copy, before the swap',
}


def _functions(path: Path) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]


def _calls(node: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _writes(function: ast.AST, tables: set[str]) -> bool:
    for call in _calls(function):
        if _name(call) in WRITERS and any(
            isinstance(arg, ast.Name) and arg.id in tables for arg in call.args
        ):
            return True
    return False


def _bumps(function: ast.AST, names: set[str]) -> bool:
    return any(_name(call) in names for call in _calls(function))


def _offenders() -> list[tuple[str, str, str]]:
    found = []
    for path in sorted(REPOS.glob('*.py')):
        for function in _functions(path):
            for kind, tables in (('accounts', ACCOUNT_TABLES), ('settings', SETTINGS_TABLES)):
                if (
                    _writes(function, tables)
                    and not _bumps(function, BUMPS[kind])
                    and (path.name, function.name) not in EXEMPT
                ):
                    found.append((path.name, function.name, kind))
    return found


def test_every_write_that_a_cache_holds_bumps_its_counter() -> None:
    assert _offenders() == []


def test_the_guard_sees_a_write_that_skips_the_bump(tmp_path: Path) -> None:
    source = (
        'async def revoke(session):\n'
        '    await session.execute(update(ApiKey).values(revoked_at=1))\n'
        'async def revoke_and_bump(session):\n'
        '    await session.execute(update(ApiKey).values(revoked_at=1))\n'
        '    await bump_accounts_revision(session)\n'
    )
    tree = ast.parse(source)
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)]
    bad = [
        f.name for f in functions if _writes(f, ACCOUNT_TABLES) and not _bumps(f, BUMPS['accounts'])
    ]
    assert bad == ['revoke']


@pytest.mark.parametrize(('file', 'function'), sorted(EXEMPT))
def test_every_exemption_names_a_function_that_exists(file: str, function: str) -> None:
    assert any(f.name == function for f in _functions(REPOS / file)), (file, function)
