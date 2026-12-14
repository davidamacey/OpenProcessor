"""Every operation of every contract file has cases, and a read-only run leaves out the post-only families.

Neither needs a stack; the runs against two stacks are ``test_stacks.py`` (marker ``differential``).
"""

from __future__ import annotations

import io
import math
from functools import cache
from itertools import groupby
from typing import TYPE_CHECKING, Any

import pytest

from . import families as fam, runner
from .test_stacks import families_in_scope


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
