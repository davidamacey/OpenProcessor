"""Every seed recipe of the db tier follows the rules that make a cached seed safe to reuse (plan 5.3).

A module that declares ``PG_SEED`` or ``PG_MODULE_OWN_SEED`` hands its seed to the cache as a function. The
cache builds it once and later runs copy the result, so the recipe must give the same database whenever it
runs, and the tests must read nothing the first run alone knew:

* the recipe takes one parameter, the connection;
* no module-level name built from ``secrets``, ``random``, ``uuid4`` or the environment is used inside the
  recipe (such a value, made at import, would differ between the run that built the seed and a later one:
  it moves into the recipe and comes back through the handle), and the recipe reads no environment itself;
* the module does not import ``_pg_client_tools`` or ``subprocess``: the PostgreSQL client tools run in
  the test server's container, which a seed server does not have.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


TESTS = Path(__file__).resolve().parents[1]
DECLARATIONS = ('PG_SEED', 'PG_MODULE_OWN_SEED')
RANDOM_NAMES = frozenset({'secrets', 'random', 'uuid4', 'uuid1', 'environ', 'getenv'})
FORBIDDEN_IMPORTS = frozenset({'_pg_client_tools', 'subprocess'})
ENVIRONMENT = frozenset({'environ', 'getenv'})


def _function_defs(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def _is_random(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id in RANDOM_NAMES) or (
        isinstance(node, ast.Attribute) and node.attr in RANDOM_NAMES
    )


def _random_module_names(tree: ast.Module) -> set[str]:
    """Module-level names assigned from something random, from the clock-free environment or a UUID."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if any(_is_random(inner) for inner in ast.walk(value)):
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    return names


def _recipe_closure(
    recipe: ast.FunctionDef | ast.AsyncFunctionDef,
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> list[ast.AST]:
    """The recipe and the module-level functions it reaches by name, the nodes of all their bodies."""
    seen: dict[str, ast.AST] = {recipe.name: recipe}
    queue: list[ast.AST] = [recipe]
    while queue:
        current = queue.pop()
        for node in ast.walk(current):
            if isinstance(node, ast.Name) and node.id in functions and node.id not in seen:
                seen[node.id] = functions[node.id]
                queue.append(functions[node.id])
    return list(seen.values())


def _imported_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or '').split('.')[0])
            names.update(alias.name for alias in node.names)
    return names


def _declared(tree: ast.Module) -> list[tuple[str, ast.expr | None, int]]:
    """``(declaration name, the recipe argument of Seed(...), line)`` for each seed declaration."""
    found: list[tuple[str, ast.expr | None, int]] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not (isinstance(target, ast.Name) and target.id in DECLARATIONS):
                continue
            value = node.value
            is_seed = (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == 'Seed'
            )
            recipe = None
            if is_seed and isinstance(value, ast.Call):
                recipe = value.args[0] if value.args else None
                for keyword in value.keywords:
                    if keyword.arg == 'recipe':
                        recipe = keyword.value
            found.append((target.id, recipe if is_seed else None, node.lineno))
    return found


def violations(source: str) -> list[str]:
    """What is wrong with the seed declarations of one module's source; empty when it declares none."""
    tree = ast.parse(source)
    declared = _declared(tree)
    if not declared:
        return []
    problems: list[str] = []
    forbidden = FORBIDDEN_IMPORTS & _imported_names(tree)
    problems += [f'imports {name}, which a seed server cannot serve' for name in sorted(forbidden)]
    functions = _function_defs(tree)
    random_names = _random_module_names(tree)
    for declaration, recipe_arg, line in declared:
        where = f'{declaration} (line {line})'
        if not isinstance(recipe_arg, ast.Name) or recipe_arg.id not in functions:
            problems.append(f'{where}: Seed(...) must name a module-level function as its recipe')
            continue
        recipe = functions[recipe_arg.id]
        args = recipe.args
        if len(args.posonlyargs) + len(args.args) != 1 or args.vararg or args.kwonlyargs:
            problems.append(
                f'{where}: the recipe {recipe.name} takes exactly one parameter, the connection'
            )
        closure = _recipe_closure(recipe, functions)
        used = {
            node.id
            for part in closure
            for node in ast.walk(part)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        problems += [
            f'{where}: the recipe uses {name}, a module-level value made from secrets, random, '
            'uuid4 or the environment; make it inside the recipe and return it in the handle'
            for name in sorted(used & random_names)
        ]
        reads_environment = any(
            (isinstance(node, ast.Attribute) and node.attr in ENVIRONMENT)
            or (isinstance(node, ast.Name) and node.id in ENVIRONMENT)
            for part in closure
            for node in ast.walk(part)
        )
        if reads_environment:
            problems.append(f'{where}: the recipe reads the environment')
    return problems


GOOD = """
import uuid
from fixtures.seed_cache import Seed

def _seed(conn):
    project = uuid.uuid4()
    conn.execute("SELECT 1")
    return {"project": str(project)}

PG_SEED = Seed(_seed, defer_foreign_keys=("items",))
"""


def test_a_module_that_follows_the_rules_has_no_violation() -> None:
    assert violations(GOOD) == []


def test_a_module_that_declares_no_seed_is_not_looked_at() -> None:
    assert violations('import subprocess\nX = 1\n') == []


def test_a_recipe_with_the_wrong_number_of_parameters_is_refused() -> None:
    source = GOOD.replace('def _seed(conn):', 'def _seed(conn, extra):')
    assert any('exactly one parameter' in v for v in violations(source))
    source = GOOD.replace('def _seed(conn):', 'def _seed():')
    assert any('exactly one parameter' in v for v in violations(source))


USES_A_MODULE_VALUE = """
from os import getenv
import os, random, secrets, uuid
KEY_BASE = {expression}

def _seed(conn):
    conn.execute("SELECT 1", (KEY_BASE,))
    return {{"k": 1}}

PG_SEED = Seed(_seed)
"""


@pytest.mark.parametrize(
    'expression',
    [
        'secrets.randbelow(10)',
        'uuid.uuid4()',
        'random.random()',
        'os.environ.get("X")',
        'getenv("X")',
    ],
)
def test_a_module_level_random_value_used_in_the_recipe_is_refused(expression: str) -> None:
    problems = violations(USES_A_MODULE_VALUE.format(expression=expression))
    assert any('KEY_BASE' in p and 'module-level value' in p for p in problems), problems


def test_a_module_level_random_value_the_recipe_does_not_use_is_allowed() -> None:
    source = 'import uuid\nPARTITION = uuid.uuid4()\n' + GOOD
    assert violations(source) == []


def test_a_random_value_reached_through_a_helper_of_the_module_is_refused() -> None:
    source = (
        'import secrets\nBASE = secrets.randbelow(5)\n'
        'def _rows(conn):\n    conn.execute("x", (BASE,))\n'
        'def _seed(conn):\n    _rows(conn)\n    return {"a": 1}\n'
        'PG_SEED = Seed(_seed)\n'
    )
    assert any('BASE' in p for p in violations(source))


def test_randomness_made_inside_the_recipe_is_allowed_and_an_environment_read_is_not() -> None:
    inside = 'import secrets\ndef _seed(conn):\n    return {"k": secrets.randbelow(5)}\nPG_SEED = Seed(_seed)\n'
    assert violations(inside) == []
    reading = (
        'import os\ndef _seed(conn):\n    return {"k": os.environ["X"]}\nPG_SEED = Seed(_seed)\n'
    )
    assert any('reads the environment' in p for p in violations(reading))


@pytest.mark.parametrize(
    'line', ['import subprocess', 'from _pg_client_tools import dump', 'import _pg_client_tools']
)
def test_a_module_that_needs_the_servers_container_tools_is_refused(line: str) -> None:
    assert any('seed server cannot serve' in p for p in violations(f'{line}\n{GOOD}'))


def test_a_declaration_that_is_not_a_seed_of_a_module_function_is_refused() -> None:
    assert violations('PG_SEED = {"x": 1}\n')
    assert violations('PG_SEED = Seed(lambda conn: {"a": 1})\n')


def test_every_seed_declaration_in_the_tests_follows_the_rules() -> None:
    problems: list[str] = []
    declaring: list[str] = []
    for path in sorted(TESTS.rglob('*.py')):
        text = path.read_text(encoding='utf-8')
        if not any(name in text for name in DECLARATIONS) or path == Path(__file__).resolve():
            continue
        found = violations(text)
        if _declared(ast.parse(text)):
            declaring.append(path.name)
        problems += [f'{path.relative_to(TESTS)}: {v}' for v in found]
    assert not problems, '\n'.join(problems)
    assert {'test_score_pages.py', 'test_review_queue.py', 'test_understand_plans.py'} <= set(
        declaring
    )
