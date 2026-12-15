"""Every pytest-xdist worker must collect the same test ids, or the whole run aborts ("Different tests
were collected between gw0 and gw1"; pytest-xdist "Known limitations": the order and ids of a
parametrized test must be the same on every worker). A value that reads a clock or a random source
at collection differs between workers, so such a ``parametrize`` names its ids as literal strings, or
reads the clock inside the test instead. A ``uuid.UUID`` object is named by its position (pytest names
only strings, numbers, booleans, enums, patterns, classes and functions by value), so a bare
``uuid4()`` is stable; its text (``str(...)``, ``.hex``, an f-string) is not."""

from __future__ import annotations

import ast
from pathlib import Path

from _scan import spelling, text


_TESTS = Path(__file__).resolve().parent
_CLOCK_OR_RANDOM = frozenset(
    {
        ('time', 'time'),
        ('time', 'time_ns'),
        ('time', 'monotonic'),
        ('time', 'perf_counter'),
        ('datetime', 'now'),
        ('datetime', 'utcnow'),
        ('datetime', 'today'),
        ('date', 'today'),
        ('os', 'urandom'),
    }
)
_UUIDS = frozenset({('uuid', 'uuid1'), ('uuid', 'uuid4')})
_RANDOM_MODULES = frozenset({'random', 'secrets'})


def _owner(node: ast.expr) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ''


def _as_text(node: ast.expr, parents: dict[ast.AST, ast.AST]) -> bool:
    parent = parents.get(node)
    return (
        isinstance(parent, ast.FormattedValue)
        or (isinstance(parent, ast.Attribute) and parent.attr in {'hex', 'urn', 'int'})
        or (isinstance(parent, ast.Call) and _owner(parent.func) in {'str', 'repr'})
    )


def _reads_clock_or_random(values: ast.expr) -> bool:
    parents = {child: node for node in ast.walk(values) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(values):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            key = (_owner(node.func.value), node.func.attr)
            if key in _CLOCK_OR_RANDOM or key[0] in _RANDOM_MODULES:
                return True
            if key in _UUIDS and _as_text(node, parents):
                return True
    return False


def _literal_ids(call: ast.Call) -> bool:
    ids = next((k.value for k in call.keywords if k.arg == 'ids'), None)
    return isinstance(ids, (ast.List, ast.Tuple)) and all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in ids.elts
    )


def _unstable_parametrizes(source: str) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'parametrize'
        ):
            continue
        values = node.args[1] if len(node.args) > 1 else None
        values = values or next((k.value for k in node.keywords if k.arg == 'argvalues'), None)
        if values is not None and _reads_clock_or_random(values) and not _literal_ids(node):
            lines.append(node.lineno)
    return lines


def test_no_parametrize_takes_its_ids_from_a_clock_or_a_random_source() -> None:
    found = [
        f'{path.relative_to(_TESTS.parent)}:{line}'
        for path in spelling('parametrize', _TESTS)
        for line in _unstable_parametrizes(text(path))
    ]
    assert found == []


def test_the_check_sees_a_clock_value_and_accepts_literal_ids() -> None:
    clock = "@pytest.mark.parametrize('t', [int(time.time()) - 3600, None])\ndef test_a(t): ...\n"
    named = (
        "@pytest.mark.parametrize('t', [dt.datetime.now(), None], ids=['now', 'none'])\n"
        'def test_a(t): ...\n'
    )
    derived = (
        "@pytest.mark.parametrize('k', [{'exp': time.time()}], ids=lambda c: str(c))\n"
        'def test_a(k): ...\n'
    )
    uuid_text = "@pytest.mark.parametrize('k', [str(uuid.uuid4())])\ndef test_a(k): ...\n"
    uuid_object = "@pytest.mark.parametrize('k', [uuid.uuid4()])\ndef test_a(k): ...\n"
    assert _unstable_parametrizes(clock) == [1]
    assert _unstable_parametrizes(named) == []
    assert _unstable_parametrizes(derived) == [1]
    assert _unstable_parametrizes(uuid_text) == [1]
    assert _unstable_parametrizes(uuid_object) == []
