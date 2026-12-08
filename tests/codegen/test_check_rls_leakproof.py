"""check_rls_leakproof.py: no SQL qual under src/db that row-level security keeps from an index."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_rls_leakproof as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


def run(repo: ScratchRepo, baseline: Path, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), '--baseline', str(baseline), *extra])


def module(sql: str) -> str:
    return f'from sqlalchemy import text\n\nQ = text({sql!r})\n'


@pytest.mark.parametrize(
    'sql',
    [
        # a row comparison keyset
        'SELECT 1 FROM t WHERE (a, b) > (:a, :b)',
        'SELECT 1 FROM t WHERE x AND (t.created_at, t.id) < (CAST(:at AS timestamptz), :id)',
        'SELECT 1 FROM t WHERE (a,b,c) >= (:a,:b,:c)',
        # interval arithmetic over a column or an alias
        'SELECT 1 FROM t WHERE o.taken_local BETWEEN c.taken_local - make_interval(secs => :w) AND :hi',
        "SELECT 1 FROM t WHERE s.taken_local < b.bucket + interval '1 month'",
        'SELECT 1 FROM t WHERE seen_at > updated_at + make_interval(days => 1)',
        "SELECT 1 FROM t WHERE s.at < date_trunc('day', s.at) + interval '1 day'",
    ],
)
def test_a_planted_shape_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], sql: str
) -> None:
    scratch_repo.write('src/db/repos/a.py', module(sql))
    assert run(scratch_repo, baseline_file('')) == 1


def test_sqlalchemy_tuple_comparison_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/db/repos/a.py',
        'from sqlalchemy import tuple_\n\n'
        'def f(stmt, T, after):\n    return stmt.where(tuple_(T.a, T.b) < tuple_(*after))\n',
    )
    assert run(scratch_repo, baseline_file('')) == 1


def test_a_built_row_comparison_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/db/queries/a.py',
        'def compare(exprs, marks, op):\n    return f\'({", ".join(exprs)}) {op} ({", ".join(marks)})\'\n',
    )
    assert run(scratch_repo, baseline_file('')) == 1


@pytest.mark.parametrize(
    'sql',
    [
        # no column inside the arithmetic: a constant of the statement, not a qual over a row
        'SELECT 1 FROM t WHERE seen_at > now() - make_interval(secs => :w)',
        "SELECT 1 FROM t WHERE finished_at > now() - interval '24 hours'",
        "SELECT 1 FROM t WHERE s.at < CAST(:end AS timestamp) + interval '1 day'",
        "SELECT 1 FROM t WHERE s.at < date_trunc('day', now()) - interval '7 days'",
        # the bounds are computed beside the row and compared as plain columns
        'WITH c AS MATERIALIZED (SELECT 1) SELECT 1 FROM t JOIN c ON t.at BETWEEN c.lo AND c.hi',
        # a keyset in its leakproof range form
        'SELECT 1 FROM t WHERE a >= :a AND (a > :a OR b > :b)',
        # a tuple in a list, a function call, an IN list
        'SELECT 1 FROM t WHERE (a, b) IN ((1, 2), (3, 4))',
        'SELECT 1 FROM t WHERE x = coalesce(a, b) AND y > (SELECT 1)',
    ],
)
def test_safe_shapes_pass(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], sql: str
) -> None:
    scratch_repo.write('src/db/repos/a.py', module(sql))
    assert run(scratch_repo, baseline_file('')) == 0


@pytest.mark.parametrize(
    ('path', 'source'),
    [
        ('src/db/repos/a.py', '"""Pages by (a, b) > (:a, :b) and `t - interval \'1 day\'`."""\n'),
        ('src/db/migrations/versions/a.py', module('SELECT 1 WHERE (a, b) > (:a, :b)')),
        ('src/db/models/a.py', module('SELECT 1 WHERE (a, b) > (:a, :b)')),
        ('src/services/a.py', module('SELECT 1 WHERE (a, b) > (:a, :b)')),
        ('tests/a.py', module('SELECT 1 WHERE (a, b) > (:a, :b)')),
    ],
)
def test_docstrings_migrations_models_and_other_trees_are_out_of_scope(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], path: str, source: str
) -> None:
    scratch_repo.write(path, source)
    assert run(scratch_repo, baseline_file('')) == 0


def test_an_allowlisted_use_with_its_reason_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/a.py', module('SELECT 1 WHERE (a, b) > (:a, :b)'))
    baseline = baseline_file(
        'src/db/repos/a.py (row comparison)\t1\tbigint and timestamptz columns\n'
    )
    assert run(scratch_repo, baseline) == 0


def test_an_allowlisted_file_that_gains_a_second_use_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/db/repos/a.py',
        module('SELECT 1 WHERE (a, b) > (:a, :b)')
        + module('SELECT 1 WHERE (c, d) < (:c, :d)').split('\n\n', 1)[1].replace('Q =', 'R ='),
    )
    baseline = baseline_file(
        'src/db/repos/a.py (row comparison)\t1\tbigint and timestamptz columns\n'
    )
    assert run(scratch_repo, baseline) == 1


def test_a_stale_entry_fails_until_tightened(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/a.py', 'X = 1\n')
    baseline = baseline_file('src/db/repos/a.py (row comparison)\t1\tbigint columns\n')
    assert run(scratch_repo, baseline) == 1
    assert run(scratch_repo, baseline, '--tighten') == 0
    assert baseline.read_text() == ''


def test_a_baseline_line_without_a_reason_is_rejected(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/a.py', module('SELECT 1 WHERE (a, b) > (:a, :b)'))
    with pytest.raises(ValueError, match='reason'):
        run(scratch_repo, baseline_file('src/db/repos/a.py (row comparison)\t1\t\n'))


def test_the_real_tree_passes_with_the_committed_baseline() -> None:
    assert guard.main([]) == 0
