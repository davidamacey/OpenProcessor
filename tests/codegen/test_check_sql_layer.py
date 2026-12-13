"""check_sql_layer.py: SQL, statement execution and connections live in src/db (plan 18 section 3.3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_sql_layer as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


def run(repo: ScratchRepo, baseline: Path, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), '--baseline', str(baseline), *extra])


@pytest.mark.parametrize(
    ('path', 'source'),
    [
        (
            'src/services/a.py',
            'from sqlalchemy import text\n\ndef f(s):\n    return text("SELECT 1")\n',
        ),
        (
            'src/services/a.py',
            'import sqlalchemy as sa\n\ndef f(s):\n    return sa.text("SELECT 1")\n',
        ),
        ('src/services/a.py', 'def f(conn):\n    conn.exec_driver_sql("SELECT 1")\n'),
        (
            'src/services/a.py',
            'from sqlalchemy.orm import Session\n\ndef f(s: Session, stmt):\n    return s.execute(stmt)\n',
        ),
        (
            'src/routers/a.py',
            (
                'from sqlalchemy.ext.asyncio import AsyncSession\n\n'
                'async def f(s: AsyncSession, stmt):\n    return await s.scalars(stmt)\n'
            ),
        ),
        (
            'scripts/curation/a.py',
            'from sqlalchemy import select\n\ndef f(T):\n    return select(T)\n',
        ),
        (
            'src/services/a.py',
            'from sqlalchemy.dialects.postgresql import insert\n\ndef f(T):\n    return insert(T)\n',
        ),
        (
            'src/services/a.py',
            'from sqlalchemy import func\n\ndef f():\n    return func.count()\n',
        ),
        ('src/services/a.py', 'import psycopg\n\ndef f():\n    return psycopg.connect("x")\n'),
        (
            'src/services/a.py',
            'from sqlalchemy import create_engine\n\ndef f():\n    return create_engine("x")\n',
        ),
        (
            'src/db/repos/a.py',
            'import psycopg\n\nasync def f():\n    return await psycopg.AsyncConnection.connect("x")\n',
        ),
        ('src/services/a.py', 'Q = "SELECT 1 FROM t LIMIT 10 OFFSET :off"\n'),
        ('src/db/repos/a.py', 'Q = f"SELECT 1 FROM t LIMIT 5 OFFSET {n}"\n'),
        ('src/db/repos/a.py', 'def f(stmt, n):\n    return stmt.offset(n)\n'),
    ],
)
def test_a_planted_violation_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], path: str, source: str
) -> None:
    scratch_repo.write(path, source)
    assert run(scratch_repo, baseline_file('')) == 1


@pytest.mark.parametrize(
    ('path', 'source'),
    [
        # ImageDraw.text is not sqlalchemy.text
        (
            'src/services/library/overlays.py',
            'from PIL import ImageDraw\n\ndef f(img):\n    ImageDraw.Draw(img).text((0, 0), "x")\n',
        ),
        ('src/services/a.py', 'def f(draw):\n    draw.text((0, 0), "x")\n'),
        # a service handing its session to a repository is legal
        (
            'src/services/a.py',
            (
                'from sqlalchemy.orm import Session\nfrom src.db.repos import items\n\n'
                'def f(s: Session):\n    return s.execute(items.stmt())\n'
            ),
        ),
        # a function named execute of another project module is not a session's execute
        (
            'src/services/a.py',
            (
                'from src.db.repos import items\nfrom src.services import job_common\n\n'
                'async def f(ctx):\n    return await job_common.execute(ctx, mode="x")\n'
            ),
        ),
        # httpx-style stream on a module that never touches the database
        (
            'src/clients/a.py',
            'def f(client):\n    with client.stream("GET", "u") as r:\n        return r\n',
        ),
        # the planner fence and prose
        ('src/db/repos/a.py', 'Q = "SELECT * FROM (SELECT 1 OFFSET 0) s"\n'),
        ('src/db/repos/a.py', 'def f(stmt):\n    return stmt.offset(0)\n'),
        (
            'src/db/repos/a.py',
            'from sqlalchemy import literal_column\n\ndef f(stmt):\n    return stmt.offset(literal_column("0"))\n',
        ),
        ('src/services/a.py', 'MSG = "offset must be set"\n'),
        ('src/db/repos/a.py', '"""Pages with OFFSET :x are refused."""\n'),
        # the database layer itself and tests, tooling, vendored files
        (
            'src/db/repos/a.py',
            'from sqlalchemy import select, text\n\ndef f(s, T):\n    s.execute(text("SELECT 1"))\n    return select(T)\n',
        ),
        ('src/db/engine.py', 'import psycopg\n\ndef f():\n    return psycopg.connect("x")\n'),
        ('tests/a.py', 'from sqlalchemy import text\n\nQ = text("SELECT 1")\n'),
        ('scripts/bench/a.py', 'import psycopg\n\nC = psycopg.connect("x")\n'),
        ('src/static/a.py', 'from sqlalchemy import text\n\nQ = text("SELECT 1")\n'),
    ],
)
def test_a_legal_shape_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], path: str, source: str
) -> None:
    scratch_repo.write(path, source)
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_baselined_site_with_its_reason_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/schema_upgrade.py', 'import psycopg\n\nC = psycopg.connect("x")\n')
    baseline = baseline_file('src/db/schema_upgrade.py (connection)\t1\trole bootstrap\n')
    assert run(scratch_repo, baseline) == 0


def test_a_baselined_file_that_gains_a_site_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/services/a.py',
        'from sqlalchemy import text\n\nA = text("SELECT 1")\nB = text("SELECT 2")\n',
    )
    baseline = baseline_file('src/services/a.py (text)\t1\tmoves in SQC2\n')
    assert run(scratch_repo, baseline) == 1


def test_a_stale_baseline_line_fails_and_tighten_drops_it(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/services/a.py', 'X = 1\n')
    baseline = baseline_file('src/services/a.py (text)\t1\tmoves in SQC2\n')
    assert run(scratch_repo, baseline) == 1
    assert run(scratch_repo, baseline, '--tighten') == 0
    assert baseline.read_text() == ''


def test_an_unreadable_baseline_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/services/a.py', 'X = 1\n')
    with pytest.raises(ValueError, match='expected'):
        run(scratch_repo, baseline_file('src/services/a.py (text)\t1\n'))


def test_an_unparsable_file_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/services/a.py', 'def (:\n')
    assert run(scratch_repo, baseline_file('')) == 1


def test_tooling_is_reported_not_counted(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    scratch_repo.write('scripts/bench/a.py', 'import psycopg\n\nC = psycopg.connect("x")\n')
    assert guard.main(['--root', str(scratch_repo.root), '--tooling']) == 0
    assert 'tooling connection: 1' in capsys.readouterr().out
