"""An id is parsed and rendered in ``src/domain/wire_ids.py`` only.

``uuid.UUID(raw)`` accepts braces, ``urn:uuid:``, upper case and the hyphen-free form, so one route
could see one id spelled four ways and callers then compared strings. The strict parsers
(``parse_dashed``, ``parse_wire``) take the one form each id travels in. This guard fails on a
``try`` whose ``except`` catches ``ValueError`` around a ``uuid.UUID(<expression>)`` call, and on the
``.hex`` attribute of anything but a fresh ``uuid4()`` (a render of an id goes through ``to_wire``).
The baseline is zero.
"""

from __future__ import annotations

import ast
from pathlib import Path

from _scan import parsed, sources, text


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
OWNER = SRC / 'domain' / 'wire_ids.py'
CATCHES = {'ValueError', 'TypeError'}


def _is_uuid_call(node: ast.Call) -> bool:
    if len(node.args) + len(node.keywords) != 1:
        return False
    func = node.func
    named = (
        func.attr == 'UUID' and isinstance(func.value, ast.Name) and func.value.id == 'uuid'
        if isinstance(func, ast.Attribute)
        else isinstance(func, ast.Name) and func.id == 'UUID'
    )
    return named and not (node.args and isinstance(node.args[0], ast.Constant))


def _catches_value_error(handler: ast.ExceptHandler) -> bool:
    kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(k, ast.Name) and k.id in CATCHES for k in kinds)


def _offences(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(_catches_value_error(h) for h in node.handlers):
            found += [
                (c.lineno, 'uuid.UUID(...) under except ValueError: use parse_dashed or parse_wire')
                for stmt in node.body
                for c in ast.walk(stmt)
                if isinstance(c, ast.Call) and _is_uuid_call(c)
            ]
        if isinstance(node, ast.Attribute) and node.attr == 'hex' and id(node) not in called:
            fresh = isinstance(node.value, ast.Call) and ast.unparse(node.value.func).endswith(
                'uuid4'
            )
            if not fresh:
                found.append((node.lineno, '.hex of an id: use to_wire'))
    return found


def test_no_module_parses_or_renders_an_id_by_hand() -> None:
    bad = [
        f'{path.relative_to(ROOT)}:{line}: {why}'
        for path in sources(SRC)
        if path != OWNER and any(name in text(path) for name in ('UUID(', '.hex'))
        for line, why in _offences(parsed(path))
    ]
    assert not bad, '\n'.join(bad)


def test_the_guard_sees_the_patterns_it_exists_for() -> None:
    sample = ast.parse(
        'import uuid\n'
        'def f(raw, v):\n'
        '    try:\n'
        '        return uuid.UUID(raw)\n'
        '    except ValueError:\n'
        '        return None\n'
        'g = v.hex\n'
        'h = uuid.uuid4().hex\n'
        'k = digest.hex()\n'
    )
    assert [line for line, _ in _offences(sample)] == [4, 7]
