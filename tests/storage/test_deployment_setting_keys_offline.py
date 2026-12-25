"""Every key code writes into ``deployment_settings`` is on the closed list of ``ck_deployment_settings_key``.

Revision 0060 grew the list for ``model_residency`` and the OpenTranscribe link kept its row
(``opentranscribe_link``) off it, so the first sweep of a live install was refused by the database (a
``CheckViolation`` traceback every sweep, five times in one acceptance run). The writers are found in the source,
not listed by hand: a ``put_deployment_setting(key=...)`` call is resolved to its constant, and a file that writes
the table with its own SQL must be named below with the constant that holds its key, so a new writer fails here
until its key is on the list.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from typing import Any

from _scan import parsed, sources, spelling, text as source_text

from src.db.models.projects import DEPLOYMENT_SETTING_KEYS


SRC = Path(__file__).resolve().parents[2] / 'src'
RAW_WRITE = re.compile(r'(INSERT\s+INTO|UPDATE)\s+deployment_settings\b', re.I)
RAW_WRITERS = {
    'src/db/repos/class_rename_repair.py': ('src.db.repos.class_rename_repair', 'KEY'),
    'src/db/repos/gpu_arbiter.py': ('src.domain.gpu_arbiter_state', 'KEY'),
    'src/db/repos/model_residency.py': ('src.db.repos.model_residency', 'KEY'),
    'src/db/repos/server_settings.py': ('src.db.repos.server_settings', 'KEY'),
}
"""The files that write the table in SQL of their own, and where each keeps its key."""


def _module_name(path: Path) -> str:
    return '.'.join(path.relative_to(SRC.parent).with_suffix('').parts)


def _called_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else None


def _keys_of_put_calls() -> dict[str, str]:
    """``{source location: key}`` of every ``put_deployment_setting(key=...)`` call under ``src``."""
    found: dict[str, str] = {}
    for path in spelling('put_deployment_setting', SRC):  # a call spells the function it calls
        tree = parsed(path)
        module: Any = None
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            if _called_name(call) != 'put_deployment_setting':
                continue
            (arg,) = [k.value for k in call.keywords if k.arg == 'key']
            where = f'{path.relative_to(SRC.parent)}:{call.lineno}'
            if isinstance(arg, ast.Constant):
                found[where] = str(arg.value)
            else:
                assert isinstance(arg, ast.Name), (
                    f'{where}: the key must be a constant or a named constant'
                )
                module = module or importlib.import_module(_module_name(path))
                found[where] = getattr(module, arg.id)
    return found


def test_the_scan_finds_the_writers_it_is_meant_to_see() -> None:
    keys = set(_keys_of_put_calls().values())
    assert {'local_vlm_desired', 'active_serving_profile', 'opentranscribe_link'} <= keys


def test_every_key_put_through_the_repository_is_on_the_closed_list() -> None:
    unlisted = {
        where: key
        for where, key in _keys_of_put_calls().items()
        if key not in DEPLOYMENT_SETTING_KEYS
    }
    assert not unlisted, (
        f'{unlisted} would be refused by ck_deployment_settings_key: add the key to '
        'DEPLOYMENT_SETTING_KEYS and widen the check in a new revision'
    )


def test_the_files_that_write_the_table_in_sql_are_the_ones_named_and_their_keys_are_listed() -> (
    None
):
    writers = {
        str(path.relative_to(SRC.parent))
        for path in sources(SRC)
        if 'migrations' not in path.parts and RAW_WRITE.search(source_text(path))
    }
    assert writers == set(RAW_WRITERS), (
        'a file writes deployment_settings in SQL: name its key here'
    )
    for module, name in RAW_WRITERS.values():
        assert getattr(importlib.import_module(module), name) in DEPLOYMENT_SETTING_KEYS
