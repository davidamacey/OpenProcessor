"""The stack passes' counts are in the near-duplicate job's result (plan 17 section 7: "the miss is counted in the
job's result"), not only in a log line.

Offline: the two passes are stubbed; ``after_image_run`` returns what they did and ``jobs._ranked`` hands it to the
handler, which puts it in the result the job stores.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.edited_copies import EditedCopyCutMissingError
from src.services.library import edited_copies, raw_pairs, stack_chain, stack_pass
from src.services.near_duplicates import jobs
from tests._fake_args import fake_arg


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def edited(*_a: Any) -> stack_pass.Outcome:
        return stack_pass.Outcome(stacks=2, joined=1, edits=3)

    async def raw(*_a: Any) -> raw_pairs.Result:
        return raw_pairs.Result(
            stack_pass.Outcome(stacks=1, joined=0, edits=1), ambiguous=4, unscored=5
        )

    async def ranked(*_a: Any) -> None:
        return None

    monkeypatch.setattr(edited_copies, 'stack_edited_copies', edited)
    monkeypatch.setattr(raw_pairs, 'stack_raw_pairs', raw)
    monkeypatch.setattr(jobs, 'rank_stacks', ranked)


@pytest.mark.asyncio
async def test_the_chain_returns_what_both_passes_did(bound_library: Any, passes: None) -> None:
    done = await stack_chain.after_image_run(fake_arg(SimpleNamespace()), uuid.uuid4(), None)
    assert done is not None
    assert done.result() == {
        'edited_copies': {'stacks': 2, 'joined': 1, 'edits': 3},
        'raw_pairs': {'stacks': 1, 'joined': 0, 'edits': 1, 'ambiguous': 4, 'unscored': 5},
    }


@pytest.mark.asyncio
async def test_a_refused_pass_says_so_in_the_result(
    bound_library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_a: Any) -> stack_pass.Outcome:
        raise EditedCopyCutMissingError('no cut')

    monkeypatch.setattr(edited_copies, 'stack_edited_copies', refuse)
    done = await stack_chain.after_image_run(fake_arg(SimpleNamespace()), uuid.uuid4(), None)
    assert done is not None
    assert done.result() == {'refused': 'no cut'}


@pytest.mark.asyncio
async def test_a_workspace_has_no_stack_passes(bound_workspace: Any, passes: None) -> None:
    assert (
        await stack_chain.after_image_run(fake_arg(SimpleNamespace()), uuid.uuid4(), None) is None
    )


@pytest.mark.asyncio
async def test_the_job_result_carries_the_counts_of_an_image_run(
    bound_library: Any, passes: None
) -> None:
    env: Any = SimpleNamespace(
        plan=SimpleNamespace(level='image'), scope=None, project_id=uuid.uuid4()
    )
    assert await jobs._ranked(env, uuid.uuid4()) == {
        'stack_passes': {
            'edited_copies': {'stacks': 2, 'joined': 1, 'edits': 3},
            'raw_pairs': {'stacks': 1, 'joined': 0, 'edits': 1, 'ambiguous': 4, 'unscored': 5},
        }
    }


@pytest.mark.asyncio
async def test_an_item_level_run_adds_nothing(bound_library: Any, passes: None) -> None:
    env: Any = SimpleNamespace(
        plan=SimpleNamespace(level='item'), scope=None, project_id=uuid.uuid4()
    )
    assert await jobs._ranked(env, uuid.uuid4()) == {}
