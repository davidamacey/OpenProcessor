"""check_plan_coverage.py: every SQL site of src/db is named by a test under tests/db."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_plan_coverage as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo

REPO = 'from sqlalchemy import text\n\n\ndef page(s):\n    return text("SELECT 1 FROM t")\n'


def run(repo: ScratchRepo, baseline: Path, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), '--baseline', str(baseline), *extra])


def test_a_site_no_test_names_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    scratch_repo.write('tests/db/test_other.py', 'def test_x() -> None:\n    pass\n')
    assert run(scratch_repo, baseline_file('')) == 1


@pytest.mark.parametrize(
    'test_source',
    [
        'from src.db.repos.items import page\n\n\ndef test_x() -> None:\n    page(None)\n',
        'from src.db.repos import items\n\n\ndef test_x() -> None:\n    items.page(None)\n',
        'import src.db.repos.items as it\n\n\ndef test_x() -> None:\n    it.page(None)\n',
    ],
)
def test_a_named_site_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], test_source: str
) -> None:
    scratch_repo.write('src/db/repos/__init__.py', '')
    scratch_repo.write('src/db/repos/items.py', REPO)
    scratch_repo.write('tests/db/test_items.py', test_source)
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_site_reached_through_a_re_export_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    scratch_repo.write('src/db/repos/__init__.py', 'from .items import page\n')
    scratch_repo.write(
        'tests/db/test_items.py',
        'from src.db.repos import page\n\n\ndef test_x() -> None:\n    page(None)\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_private_and_sql_free_names_are_not_sites(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/db/repos/items.py',
        'from sqlalchemy import text\n\n_Q = text("SELECT 1")\n\n\ndef helper(x):\n    return x + 1\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_baselined_site_passes_and_a_second_one_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    baseline = baseline_file('src/db/repos/items.py\t1\tno plan test yet\n')
    assert run(scratch_repo, baseline) == 0
    scratch_repo.write('src/db/repos/items.py', REPO + '\n\nQ = "SELECT 2"\n')
    assert run(scratch_repo, baseline) == 1


def test_an_unreadable_baseline_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    with pytest.raises(ValueError, match='expected'):
        run(scratch_repo, baseline_file('src/db/repos/items.py\tmany\n'))


UTILITY_SITES = [
    'from sqlalchemy import text\n\n\ndef a(c, n):\n    c.execute(text(f"ALTER DATABASE {n} WITH ALLOW_CONNECTIONS true"))\n',
    'from sqlalchemy import text\n\nT = text("TRUNCATE events")\n',
    'from sqlalchemy import text\n\nT = text("ALTER TABLE claims DISABLE TRIGGER claims_append_only")\n',
    (
        'from psycopg import sql\n\n\ndef g(c, d):\n'
        '    c.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(d))\n'
        '    c.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}{}").format(d, d, sql.SQL(" WITH GRANT OPTION")))\n'
    ),
    'from psycopg import sql\n\n\ndef c(n):\n    return sql.SQL("CREATE DATABASE {} WITH OWNER {} TEMPLATE template0").format(n, n)\n',
    'Q = "DROP DATABASE IF EXISTS x WITH (FORCE)"\n',
]


@pytest.mark.parametrize('source', UTILITY_SITES)
def test_a_utility_statement_has_no_plan_so_its_site_needs_no_test(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], source: str
) -> None:
    scratch_repo.write('src/db/repos/anything.py', source)
    assert run(scratch_repo, baseline_file('')) == 0


PLANNABLE_SITES = [
    'from sqlalchemy import text\n\nQ = text("CREATE TABLE t AS SELECT 1")\n',
    'from sqlalchemy import text\n\n\ndef f(c):\n    c.execute(text("GRANT SELECT ON t TO r"))\n    c.execute(text("SELECT 1"))\n',
    'from sqlalchemy import text\n\nQ = text("WITH x AS (SELECT 1) SELECT * FROM x")\n',
    'from sqlalchemy import select, text\n\n\ndef f(c, t):\n    c.execute(text("TRUNCATE t"))\n    c.execute(select(t))\n',
]


@pytest.mark.parametrize('source', PLANNABLE_SITES)
def test_a_site_that_holds_a_plannable_statement_still_needs_a_test(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], source: str
) -> None:
    scratch_repo.write('src/db/repos/anything.py', source)
    assert run(scratch_repo, baseline_file('')) == 1


def test_the_exemption_is_by_statement_kind_not_by_file(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/backup_runs.py', REPO)
    assert run(scratch_repo, baseline_file('')) == 1


LOCAL_EXPLAIN = 'def _explain(conn, sql):\n    return conn.execute("EXPLAIN " + sql).fetchall()\n'


@pytest.mark.parametrize(
    'source',
    [
        LOCAL_EXPLAIN,
        'def plan(c, q):\n    return c.execute(f"EXPLAIN (ANALYZE) {q}")\n',
        'from _app_plan import app_explain\n\n\ndef plan(c, q):\n    return app_explain(c, "EXPLAIN " + q)\n',
    ],
)
def test_a_db_module_with_its_own_explain_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], source: str
) -> None:
    scratch_repo.write('tests/db/test_planted.py', source)
    assert run(scratch_repo, baseline_file('')) == 1


@pytest.mark.parametrize('name', ['tests/db/test_planted.py', 'tests/db/_planted_plan.py'])
@pytest.mark.parametrize(
    'imp', ['from _site_plan import plan_of', 'import _site_plan', 'from db import _site_plan']
)
def test_a_module_that_imports_the_plan_helper_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], name: str, imp: str
) -> None:
    scratch_repo.write(name, f'{imp}\n\n{LOCAL_EXPLAIN}')
    assert run(scratch_repo, baseline_file('')) == 0


def test_the_helper_and_its_role_runner_are_exempt(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('tests/db/_site_plan.py', LOCAL_EXPLAIN)
    scratch_repo.write('tests/db/_app_plan.py', LOCAL_EXPLAIN)
    assert run(scratch_repo, baseline_file('')) == 0


def test_the_word_in_a_docstring_or_a_comment_is_not_an_explain(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'tests/db/test_planted.py',
        '"""Each case is EXPLAINed (EXPLAIN as the app)."""\n\n# EXPLAIN here\n\n\ndef test_x() -> None:\n    pass\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


SITE_IMPORT = 'from _site_plan import {names}\n\n\n'
WRAPPERS = [
    SITE_IMPORT.format(names='plan_of')
    + 'def _plan(conn, statement):\n    return plan_of(conn, statement)\n',
    SITE_IMPORT.format(names='explain')
    + 'def _explained(conn, sql, params, project):\n    return explain(conn, sql, params, project=project)\n',
    SITE_IMPORT.format(names='explain as _explain')
    + 'def _plan(conn, sql):\n    return _explain(conn, sql, {})\n',
    'import _site_plan\n\n\ndef _plan(conn, sql):\n    return _site_plan.plan_of(conn, sql)\n',
    'from db import _site_plan\n\n\ndef _plan(conn, sql):\n    return _site_plan.plan_tree(conn, sql)\n',
    SITE_IMPORT.format(names='plan_trees')
    + 'async def _plan(conn, sql):\n    return plan_trees(conn, sql)[0]\n',
    SITE_IMPORT.format(names='run')
    + 'def _plans(conn, project, read):\n    return run(conn, project, read)[1]\n',
    SITE_IMPORT.format(names='run_pg') + 'def _read(pg, read):\n    return run_pg(pg, read)\n',
    SITE_IMPORT.format(names='plan_of')
    + 'def _plan(conn, sql, project):\n    found = plan_of(conn, sql, project=project)\n    return found\n',
]


@pytest.mark.parametrize('source', WRAPPERS)
def test_a_local_wrapper_of_a_plan_helper_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], source: str
) -> None:
    scratch_repo.write('tests/db/test_planted.py', source)
    assert run(scratch_repo, baseline_file('')) == 1


@pytest.mark.parametrize(
    'source',
    [
        'from _app_plan import app_explain\n\n\ndef test_x(conn):\n    app_explain(conn, "EXPLAIN SELECT 1")\n',
        'import _app_plan\n\n\ndef test_x(conn):\n    _app_plan.app_explain(conn, "EXPLAIN SELECT 1")\n',
        'from _app_plan import app_plan_with_bodies\n\n\ndef test_x(conn):\n    app_plan_with_bodies(conn, "SELECT 1", {}, project=None)\n',
        'from _app_plan import app_explain as ae\n\n\ndef test_x(conn):\n    ae(conn, "EXPLAIN SELECT 1")\n',
    ],
)
def test_a_direct_call_of_the_role_runner_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], source: str
) -> None:
    scratch_repo.write('tests/db/test_planted.py', source)
    assert run(scratch_repo, baseline_file('')) == 1


ALLOWED = [
    # a test, a fixture and a statement builder call the helper or build for it
    SITE_IMPORT.format(names='plan_of')
    + 'def test_x(conn):\n    assert plan_of(conn, "SELECT 1")\n',
    SITE_IMPORT.format(names='plan_of')
    + 'import pytest\n\n\n@pytest.fixture\ndef planned(conn):\n    return plan_of(conn, "SELECT 1")\n',
    SITE_IMPORT.format(names='plan_of')
    + 'def _checked(conn, sql):\n    plan = plan_of(conn, sql)\n    assert "Seq Scan" not in plan\n    return plan\n',
    SITE_IMPORT.format(names='plan_of')
    + 'def _checks(conn, sql):\n    assert "x" in plan_of(conn, sql)\n',
    SITE_IMPORT.format(names='plan_of')
    + 'def _world(conn):\n    return {"plan": plan_of(conn, "SELECT 1")}\n',
    'def _statement(project):\n    return "SELECT 1", {"p": project}\n',
    'def plan_of(conn, sql):\n    return sql\n\n\ndef _plan(conn, sql):\n    return plan_of(conn, sql)\n',
    'from other import explain\n\n\ndef _plan(conn, sql):\n    return explain(conn, sql)\n',
]


@pytest.mark.parametrize('source', ALLOWED)
def test_a_test_a_fixture_a_builder_and_a_name_of_another_module_are_not_wrappers(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], source: str
) -> None:
    scratch_repo.write('tests/db/test_planted.py', source)
    assert run(scratch_repo, baseline_file('')) == 0


def test_the_helper_modules_may_wrap_and_call_the_role_runner(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    source = 'from _app_plan import app_explain\n\n\ndef plan_of(conn, sql):\n    return app_explain(conn, sql)\n'
    scratch_repo.write('tests/db/_site_plan.py', source)
    scratch_repo.write('tests/db/_app_plan.py', source)
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_baselined_wrapper_passes_and_a_second_one_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    one = (
        SITE_IMPORT.format(names='plan_of')
        + 'def _plan(conn, sql):\n    return plan_of(conn, sql)\n'
    )
    scratch_repo.write('tests/db/test_planted.py', one)
    baseline = baseline_file(
        'tests/db/test_planted.py\t1\ta wrapper kept until its call sites move\n'
    )
    assert run(scratch_repo, baseline) == 0
    scratch_repo.write(
        'tests/db/test_planted.py',
        one + '\n\ndef _again(conn, sql):\n    return plan_of(conn, sql)\n',
    )
    assert run(scratch_repo, baseline) == 1
