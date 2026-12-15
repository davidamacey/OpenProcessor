"""The outbound registry against the source tree: no client that reaches off the host is built in a module
the registry does not name (``ast``, https://docs.python.org/3/library/ast.html; names are resolved through the
module's own imports, so a local variable called ``requests`` is not the library)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _scan import parsed, spelling

from src.domain.outbound import CLIENT_CALLS, INTERNAL, OUTBOUND, named_modules


SRC = Path(__file__).resolve().parents[2] / 'src'


def _qualified(node: ast.expr, alias: dict[str, str]) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in alias:
        return None
    return '.'.join([alias[node.id], *reversed(parts)])


def client_modules(root: Path) -> dict[str, set[str]]:
    """``{dotted module: the client calls it makes}`` for every module under ``root`` (a ``src`` tree)."""
    found: dict[str, set[str]] = {}
    # a call is qualified through the module's own imports, which spell the library: parse only those files
    for path in sorted(
        {p for r in {c.split('.')[0] for c in CLIENT_CALLS} for p in spelling(r, root)}
    ):
        tree = parsed(path)
        alias: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    alias[a.asname or a.name.split('.')[0]] = (
                        a.name if a.asname else a.name.split('.')[0]
                    )
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for a in node.names:
                    alias[a.asname or a.name] = f'{node.module}.{a.name}'
        calls = {
            q
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (q := _qualified(node.func, alias)) is not None
            and q in CLIENT_CALLS
        }
        if calls:
            relative = path.relative_to(root.parent).with_suffix('')
            found['.'.join(relative.parts)] = calls
    return found


def test_a_new_module_that_calls_a_public_host_fails_until_it_is_listed(tmp_path: Path) -> None:
    tree = tmp_path / 'src'
    tree.mkdir()
    (tree / 'sneaky.py').write_text(
        'import httpx\n\ndef go():\n    return httpx.get("https://example.org")\n'
    )
    (tree / 'fine.py').write_text(
        'import httpx\n\nERR = httpx.HTTPError\nrequests = []\nrequests.append(1)\n'
    )
    found = client_modules(tree)
    assert found == {'src.sneaky': {'httpx.get'}}
    assert set(found) - named_modules() == {'src.sneaky'}


def test_every_client_in_the_tree_is_named_by_the_registry() -> None:
    unlisted = set(client_modules(SRC)) - named_modules()
    assert not unlisted, (
        f'add these to src/domain/outbound.py (OUTBOUND, or INTERNAL with a reason): {sorted(unlisted)}'
    )


def test_every_listed_module_still_builds_a_client() -> None:
    stale = named_modules() - set(client_modules(SRC))
    assert not stale, f'listed but no longer building a client: {sorted(stale)}'


def test_a_module_is_listed_once_and_every_entry_is_complete() -> None:
    modules = [m for s in OUTBOUND for m in s.modules] + [c.module for c in INTERNAL]
    assert len(modules) == len(set(modules))
    assert len({s.entry_id for s in OUTBOUND}) == len(OUTBOUND)
    for spec in OUTBOUND:
        assert all([spec.label, spec.sends, spec.setting, spec.where_to_change])
    assert all(c.reason for c in INTERNAL)


def test_the_map_tile_url_is_classified_as_configuration() -> None:
    assert any(s.entry_id == 'map_tiles' and s.setting == 'OP_MAP_TILE_URL' for s in OUTBOUND)


@pytest.mark.parametrize('call', sorted(CLIENT_CALLS))
def test_client_calls_are_dotted_library_names(call: str) -> None:
    assert '.' in call
