"""Every operation of every contract file has cases, and a read-only run leaves out the post-only families.

Neither needs a stack; the runs against two stacks are ``test_stacks.py`` (marker ``differential``).
"""

from __future__ import annotations

import io
import math
import os
import subprocess
import sys
from functools import cache
from itertools import groupby
from typing import TYPE_CHECKING, Any

import pytest

from . import families as fam, runner
from .test_stacks import NOTHING_IN_SCOPE, NOTHING_IN_SCOPE_EXIT, families_in_scope, run_cli


if TYPE_CHECKING:
    from .families import Family, Operation

# One generated case per operation and mode is enough to prove the operation has cases; the dry run of the
# whole contract at the runner's default of eight took 467 CPU seconds in one test (it ran past the 400 s
# limit under load), so the operations are cut into chunks that run on different workers.
MAX_EXAMPLES = 1
CHUNK = 25
CHUNKS = math.ceil(len(fam.load_operations()) / CHUNK)


@cache
def _planned() -> list[tuple[Family, tuple[Operation, Any]]]:
    """Every operation in scope with its Schemathesis operation, in the runner's order."""
    plan = runner.plan(runner.Settings(max_examples=MAX_EXAMPLES, dry_run=True), runner.Paths())
    return [(family, pair) for family, pairs in plan for pair in pairs]


def test_the_chunks_cover_every_operation() -> None:
    assert math.ceil(len(_planned()) / CHUNK) == CHUNKS


@pytest.mark.parametrize('chunk', range(CHUNKS), ids=lambda n: f'chunk-{n:02d}')
def test_every_operation_has_cases(chunk: int) -> None:
    settings = runner.Settings(max_examples=MAX_EXAMPLES, dry_run=True)
    window = _planned()[chunk * CHUNK : (chunk + 1) * CHUNK]
    assert window, 'the chunk is past the last operation'
    ctx = runner.Context(
        settings, runner.Paths(), None, None, {}, io.StringIO(), runner.Summary(settings)
    )
    for _name, rows in groupby(window, key=lambda row: row[0].name):
        grouped = list(rows)
        runner.run_family(ctx, grouped[0][0], [pair for _family, pair in grouped])
    assert ctx.summary.total('operations') == len(window)
    assert not ctx.summary.zero_case_operations, ctx.summary.zero_case_operations
    assert not ctx.summary.generation_errors, ctx.summary.generation_errors


def test_a_read_only_run_leaves_out_the_family_that_only_has_posts() -> None:
    assert 'core_inference' in families_in_scope(None)
    assert 'core_inference' in families_in_scope('post')
    read_only = families_in_scope('get,head,options')
    assert 'core_inference' not in read_only
    assert 'core_health' in read_only


def _stack_run_ids(methods: str | None) -> list[str]:
    """The ids `pytest --collect-only` lists for the stack run, with `OP_DIFF_METHODS` set to `methods` or unset."""
    env = {k: v for k, v in os.environ.items() if k != 'OP_DIFF_METHODS'}
    if methods:
        env['OP_DIFF_METHODS'] = methods
    # the command line of scripts/dev/gate_collect_ids.sh
    collect = ['--collect-only', '-q', '-p', 'no:cacheprovider', '-o', 'addopts=']
    select = ['tests/differential/test_stacks.py', '-m', 'differential']
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', *collect, *select],
        cwd=fam.REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(line for line in done.stdout.splitlines() if '::' in line)


def test_the_stack_run_has_the_same_ids_whatever_methods_it_sends() -> None:
    """The round lists the ids of a tier without the tier's environment and the verdict compares that list with the
    ids that ran: a family that is in the list only when `OP_DIFF_METHODS` is unset is a test that "never ran"."""
    every = _stack_run_ids(None)
    assert len(every) == len(fam.load_families())
    assert _stack_run_ids('GET') == every


def test_the_runner_refuses_a_family_with_no_operation_of_the_methods_before_it_sends() -> None:
    """What the stack run expects of such a family; the address answers nothing, so a request would be an error."""
    (post_only,) = set(families_in_scope(None)) - set(families_in_scope('GET'))
    nowhere = 'http://127.0.0.1:9'
    done = run_cli(
        '--reference', nowhere, '--candidate', nowhere, '--families', post_only, '--methods', 'GET'
    )
    assert done.returncode == NOTHING_IN_SCOPE_EXIT, done.stdout + done.stderr
    assert NOTHING_IN_SCOPE in done.stderr
