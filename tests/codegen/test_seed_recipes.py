"""Every seed recipe of the db tier follows the rules that make a cached seed safe to reuse (plan 5.3).

A module that declares ``PG_SEED`` or ``PG_MODULE_OWN_SEED`` hands its seed to the cache as a function. The
cache builds it once and later runs copy the result, so the recipe must give the same database whenever it
runs, and the tests must read nothing the first run alone knew:

* the recipe takes one parameter, the connection (a layered recipe, ``Seed(recipe, on=parent)``, takes two: the
  connection and the handle of its parent, and the parent seed is checked too);
* no module-level name built from ``secrets``, ``random``, ``uuid4`` or the environment is used inside the
  recipe (such a value, made at import, would differ between the run that built the seed and a later one:
  it moves into the recipe and comes back through the handle), and the recipe reads no environment itself;
* the module does not import ``_pg_client_tools`` or ``subprocess``: the PostgreSQL client tools run in
  the test server's container, which a seed server does not have.

A module may take its seed from a shared helper: ``PG_SEED = LIBRARY_SEED`` or ``PG_SEED = module.PG_SEED``
(the cache reads the same ``Seed`` object), or ``Seed(recipe)`` with a recipe imported from one. The rules
are then checked on the helper module that defines the recipe, in the same way as for a local one. A name
that no module of the shared helper folders defines is refused.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

import pytest


TESTS = Path(__file__).resolve().parents[1]
DECLARATIONS = ('PG_SEED', 'PG_MODULE_OWN_SEED')
RANDOM_NAMES = frozenset({'secrets', 'random', 'uuid4', 'uuid1', 'environ', 'getenv'})
FORBIDDEN_IMPORTS = frozenset({'_pg_client_tools', 'subprocess'})
ENVIRONMENT = frozenset({'environ', 'getenv'})
HELPER_FOLDERS = (TESTS, TESTS / 'db', TESTS / 'library', TESTS / 'storage')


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


def _assigned(tree: ast.Module, names: tuple[str, ...]) -> list[tuple[str, ast.expr, int]]:
    """``(name, value, line)`` of each module-level assignment to one of ``names``."""
    return [
        (target.id, node.value, node.lineno)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in names
    ]


def _declared(tree: ast.Module) -> list[tuple[str, ast.expr, int]]:
    """``(declaration name, its value, line)`` for each seed declaration."""
    return _assigned(tree, DECLARATIONS)


def _is_seed_call(value: ast.expr) -> bool:
    return (
        isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == 'Seed'
    )


def _parent_argument(call: ast.Call) -> ast.expr | None:
    """The ``on=`` of a layered ``Seed(...)``, or ``None`` for a seed built from the migrated base."""
    return next((k.value for k in call.keywords if k.arg == 'on'), None)


def _recipe_argument(call: ast.Call) -> ast.expr | None:
    recipe = call.args[0] if call.args else None
    for keyword in call.keywords:
        if keyword.arg == 'recipe':
            recipe = keyword.value
    return recipe


def _imported_from(tree: ast.Module, name: str) -> tuple[str, str] | None:
    """``(module, name there)`` when ``name`` comes from ``from module import ...`` or ``import module``."""
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    return node.module, alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    return alias.name, ''
    return None


def _helper_source(module: str) -> str | None:
    for folder in HELPER_FOLDERS:
        candidate = folder / f'{module}.py'
        if candidate.is_file():
            return candidate.read_text(encoding='utf-8')
    return None


def _check_recipe(
    tree: ast.Module, recipe_arg: ast.expr | None, where: str, *, layered: bool = False
) -> list[str]:
    """The rules for one recipe, read in the module ``tree`` that defines it."""
    functions = _function_defs(tree)
    if not isinstance(recipe_arg, ast.Name) or recipe_arg.id not in functions:
        return [f'{where}: Seed(...) must name a module-level function as its recipe']
    problems: list[str] = []
    recipe = functions[recipe_arg.id]
    args = recipe.args
    wanted = (
        'two parameters, the connection and the parent handle'
        if layered
        else 'one parameter, the connection'
    )
    if (
        len(args.posonlyargs) + len(args.args) != (2 if layered else 1)
        or args.vararg
        or args.kwonlyargs
    ):
        problems.append(f'{where}: the recipe {recipe.name} takes exactly {wanted}')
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
        for name in sorted(used & _random_module_names(tree))
    ]
    reads_environment = any(
        (
            isinstance(node, ast.Attribute)
            and node.attr in ENVIRONMENT
            and isinstance(node.value, ast.Name)
            and node.value.id == 'os'
        )
        or (isinstance(node, ast.Name) and node.id in ENVIRONMENT)
        for part in closure
        for node in ast.walk(part)
    )
    if reads_environment:
        problems.append(f'{where}: the recipe reads the environment')
    return problems


def _forbidden_imports(tree: ast.Module) -> list[str]:
    return [
        f'imports {name}, which a seed server cannot serve'
        for name in sorted(FORBIDDEN_IMPORTS & _imported_names(tree))
    ]


HelperSource = Callable[[str], str | None]
MAX_HOPS = 5  # a three-layer seed that a test module passes on takes five


def _helper(
    tree: ast.Module, name: str, where: str, helper_source: HelperSource
) -> tuple[str, str, ast.Module, list[str]] | str:
    """``(module, name there, its tree, its forbidden imports)`` for an imported name, else the problem."""
    origin = _imported_from(tree, name)
    text = helper_source(origin[0]) if origin else None
    if origin is None or text is None:
        return f'{where}: {name} is not defined in a module of the shared helper folders'
    helper_tree = ast.parse(text)
    return origin[0], origin[1], helper_tree, _forbidden_imports(helper_tree)


def _check_value(
    tree: ast.Module, value: ast.expr, where: str, helper_source: HelperSource, hops: int = 0
) -> list[str]:
    """The rules for what a declaration is set to: a ``Seed(...)`` of a recipe defined here or in a shared
    helper, or a name (``LIBRARY_SEED``, ``module.PG_SEED``) of a seed a shared helper module declares. The
    rules are read in the module that defines the recipe, wherever the declaration points."""
    if hops > MAX_HOPS:
        return [f'{where}: the seed is passed on through too many modules']
    if _is_seed_call(value):
        assert isinstance(value, ast.Call)
        parent = _parent_argument(value)
        layered = parent is not None
        recipe_arg = _recipe_argument(value)
        if isinstance(recipe_arg, ast.Name) and recipe_arg.id not in _function_defs(tree):
            found = _helper(tree, recipe_arg.id, where, helper_source)
            if isinstance(found, str):
                return [found]
            module, there, helper_tree, forbidden = found
            via = f'{where} via {module}.{there}'
            problems = [f'{via}: {p}' for p in forbidden] + _check_recipe(
                helper_tree, ast.Name(id=there), via, layered=layered
            )
        else:
            problems = _check_recipe(tree, recipe_arg, where, layered=layered)
        if parent is not None:
            problems += _check_value(tree, parent, f'{where} on', helper_source, hops + 1)
        return problems
    if isinstance(value, ast.Name) and (local := _assigned(tree, (value.id,))):
        return _check_value(tree, local[0][1], where, helper_source, hops + 1)
    if isinstance(value, ast.Name):
        name, holder = value.id, value.id
    elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
        name, holder = value.attr, value.value.id
    else:
        return [f'{where}: Seed(...) must name a module-level function as its recipe']
    found = _helper(tree, holder, where, helper_source)
    if isinstance(found, str):
        return [found]
    module, there, helper_tree, forbidden = found
    wanted = name if isinstance(value, ast.Attribute) else there
    defined = _assigned(helper_tree, (wanted,))
    via = f'{where} via {module}.{wanted}'
    if not defined:
        return [f'{via}: {module} does not declare {wanted}']
    return [f'{via}: {p}' for p in forbidden] + _check_value(
        helper_tree, defined[0][1], via, helper_source, hops + 1
    )


def violations(source: str, helper_source: HelperSource = _helper_source) -> list[str]:
    """What is wrong with the seed declarations of one module's source; empty when it declares none.

    ``helper_source`` gives the source of a helper module by name (``None`` when it has none)."""
    tree = ast.parse(source)
    declared = _declared(tree)
    if not declared:
        return []
    problems = _forbidden_imports(tree)
    for declaration, value, line in declared:
        problems += _check_value(tree, value, f'{declaration} (line {line})', helper_source)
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


LAYERED = """
from _shared import WORLD
import uuid

def _extras(conn, handle):
    conn.execute("SELECT 1", (str(uuid.uuid4()),))
    return {**handle, "extra": 1}

PG_SEED = Seed(_extras, defer_foreign_keys=("items",), on=WORLD)
"""
WORLD_HELPER = 'def seed_world(conn):\n    return {"k": 1}\nWORLD = Seed(seed_world)\n'


def test_a_layered_recipe_takes_the_connection_and_the_handle_of_its_parent() -> None:
    assert violations(LAYERED, {'_shared': WORLD_HELPER}.get) == []


def test_a_layered_recipe_without_the_parents_handle_is_refused() -> None:
    source = LAYERED.replace('def _extras(conn, handle):', 'def _extras(conn):')
    problems = violations(source, {'_shared': WORLD_HELPER}.get)
    assert any('exactly two parameters' in p for p in problems), problems


def test_the_parent_of_a_layered_seed_is_checked_where_it_is_defined() -> None:
    helper = 'import os\ndef seed_world(conn):\n    return {"k": os.getenv("X")}\nWORLD = Seed(seed_world)\n'
    problems = violations(LAYERED, {'_shared': helper}.get)
    assert any('reads the environment' in p and 'on' in p for p in problems), problems


def test_the_parent_of_a_layered_seed_may_be_declared_in_the_same_module() -> None:
    source = (
        'def _world(conn):\n    return {"k": 1}\nWORLD = Seed(_world)\n'
        'def _extras(conn, handle):\n    return handle\n'
        'PG_SEED = Seed(_extras, on=WORLD)\n'
    )
    assert violations(source) == []
    broken = source.replace('def _world(conn)', 'def _world(conn, n)')
    assert any('exactly one parameter' in p for p in violations(broken))


def test_a_three_layer_seed_passed_on_by_a_test_module_is_followed_to_its_root() -> None:
    helpers = {
        '_root': 'def seed_root(conn):\n    return {"k": 1}\nROOT = Seed(seed_root)\n',
        '_query': (
            'from _root import ROOT\ndef seed_query(conn, handle):\n    return handle\n'
            'QUERY = Seed(seed_query, on=ROOT)\n'
        ),
        '_plans': (
            'import _query\ndef seed_plans(conn, handle):\n    return handle\n'
            'PG_SEED = Seed(seed_plans, on=_query.QUERY)\n'
        ),
    }
    assert violations('import _plans\nPG_SEED = _plans.PG_SEED\n', helpers.get) == []


def test_seeds_that_pass_each_other_on_without_end_are_refused() -> None:
    helpers = {'_a': 'import _b\nSEED = _b.SEED\n', '_b': 'import _a\nSEED = _a.SEED\n'}
    problems = violations('import _a\nPG_SEED = _a.SEED\n', helpers.get)
    assert any('too many modules' in p for p in problems), problems


def test_a_layered_seed_whose_parent_no_helper_defines_is_refused() -> None:
    assert violations(LAYERED, _NO_HELPERS.get)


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


def test_a_method_named_environ_on_another_object_is_not_an_environment_read() -> None:
    """``pg.environ()`` gives the settings of a database (the recipe sets them for the code it calls); only
    ``os.environ`` and ``os.getenv`` read the process environment."""
    setting = (
        'def _seed(conn):\n    for k, v in conn.environ().items():\n        print(k, v)\n'
        '    return {"k": 1}\nPG_SEED = Seed(_seed)\n'
    )
    assert violations(setting) == []


@pytest.mark.parametrize(
    'line', ['import subprocess', 'from _pg_client_tools import dump', 'import _pg_client_tools']
)
def test_a_module_that_needs_the_servers_container_tools_is_refused(line: str) -> None:
    assert any('seed server cannot serve' in p for p in violations(f'{line}\n{GOOD}'))


def test_a_declaration_that_is_not_a_seed_of_a_module_function_is_refused() -> None:
    assert violations('PG_SEED = {"x": 1}\n')
    assert violations('PG_SEED = Seed(lambda conn: {"a": 1})\n')


_NO_HELPERS: dict[str, str] = {}
ALIAS = 'from _shared import WORLD\nPG_SEED = WORLD\n'
MODULE_ALIAS = 'import _shared as shared\nPG_SEED = shared.WORLD\n'
IMPORTED_RECIPE = 'from _shared import seed_world\nPG_SEED = Seed(seed_world)\n'
SHARED_OK = 'def seed_world(conn):\n    return {"k": 1}\nWORLD = Seed(seed_world)\n'
SHARED_ENV_VALUE = (
    'import os\nKEY = os.environ.get("X")\ndef seed_world(conn):\n    return {"k": KEY}\n'
    'WORLD = Seed(seed_world)\n'
)
SHARED_ENV_READ = (
    'import os\ndef seed_world(conn):\n    return {"k": os.getenv("X")}\nWORLD = Seed(seed_world)\n'
)
SHARED_SUBPROCESS = 'import subprocess\n' + SHARED_OK
SHARED_TWO_PARAMS = 'def seed_world(conn, n):\n    return {"k": 1}\nWORLD = Seed(seed_world)\n'
SHARED_PASSED_ON = 'from _other import WORLD\nWORLD2 = WORLD\n'
OTHER_RANDOM = (
    'import random\nBASE = random.random()\ndef seed_world(conn):\n    return {"k": BASE}\n'
    'WORLD = Seed(seed_world)\n'
)


@pytest.mark.parametrize('source', [ALIAS, MODULE_ALIAS, IMPORTED_RECIPE])
def test_a_seed_or_recipe_from_a_compliant_shared_helper_is_allowed(source: str) -> None:
    assert violations(source, {'_shared': SHARED_OK}.get) == []


@pytest.mark.parametrize('source', [ALIAS, MODULE_ALIAS, IMPORTED_RECIPE])
@pytest.mark.parametrize(
    ('helper', 'message'),
    [
        (SHARED_ENV_VALUE, 'KEY'),
        (SHARED_ENV_READ, 'reads the environment'),
        (SHARED_SUBPROCESS, 'seed server cannot serve'),
        (SHARED_TWO_PARAMS, 'exactly one parameter'),
    ],
)
def test_a_shared_helper_whose_recipe_breaks_a_rule_is_refused_wherever_it_is_used(
    source: str, helper: str, message: str
) -> None:
    problems = violations(source, {'_shared': helper}.get)
    assert any(message in p and '_shared' in p for p in problems), problems


def test_a_seed_passed_on_through_helpers_is_checked_where_the_recipe_is_defined() -> None:
    helpers = {'_shared': SHARED_PASSED_ON, '_other': OTHER_RANDOM}
    source = 'from _shared import WORLD2\nPG_SEED = WORLD2\n'
    assert any('BASE' in p for p in violations(source, helpers.get))
    helpers['_other'] = SHARED_OK
    assert violations(source, helpers.get) == []


def test_a_name_that_no_helper_defines_as_a_seed_is_refused() -> None:
    assert violations(ALIAS, _NO_HELPERS.get)
    assert violations(ALIAS, {'_shared': 'WORLD = 1\n'}.get)
    assert violations(ALIAS, {'_shared': 'X = 1\n'}.get)
    assert violations(MODULE_ALIAS, {'_shared': 'X = 1\n'}.get)
    assert violations(IMPORTED_RECIPE, {'_shared': 'X = 1\n'}.get)
    assert violations('PG_SEED = WORLD\n', _NO_HELPERS.get)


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
