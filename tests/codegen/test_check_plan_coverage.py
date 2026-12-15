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
