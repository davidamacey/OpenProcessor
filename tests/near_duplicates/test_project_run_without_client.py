"""A project-level full build needs no search client and no index: it reads vectors by key and
writes groups through the repository (lane S5, step 2). No database: the repository is a fake."""

from __future__ import annotations

import dataclasses
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src.db.repos import duplicate_verdicts, near_dup as repo
from src.services.near_duplicates import build, runs
from src.services.near_duplicates.plan import LevelPlan
from src.services.near_duplicates.profiles import ActiveProfile
from src.services.near_duplicates.runs import Env
from src.services.near_duplicates.vectors import MemberDoc
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

DIM = 8
PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000c5')
RUN = uuid.UUID('00000000-0000-0000-0000-0000000000d5')


def _unit(direction: int, wobble: float = 0.0) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    vector[direction] = 1.0
    vector[(direction + 1) % DIM] = wobble
    return vector / np.linalg.norm(vector)


FRAMES = {
    1: _unit(0),
    2: _unit(0, 0.01),
    3: _unit(3),
    4: _unit(3, 0.01),
    5: _unit(6),  # alone
}


class FakeRecord:
    """What the build writes: the groups of the run, and the calls that finished it."""

    def __init__(self) -> None:
        self.edges: list[tuple[int, int, float]] = []
        self.groups: dict[str, list[repo.GroupToWrite]] = {}
        self.stack_marks: list[tuple[uuid.UUID, uuid.UUID, Any]] = []
        self.flipped: dict[str, int] | None = None
        self.started: dict[str, Any] = {}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def clear_edges(*_a: Any) -> int:
            return 0

        async def replace_edges(
            _s: Any, _p: Any, _l: Any, _sp: Any, _claimed: Any, edges: Sequence[Any]
        ) -> None:
            self.edges = list(edges)

        async def load_edges(*_a: Any, **_kw: Any) -> list[Any]:
            return self.edges

        async def none(*_a: Any, **_kw: Any) -> None:
            return None

        async def nothing_stored(*_a: Any, **_kw: Any) -> list[Any]:
            return []

        async def new_ids(_s: Any, count: int) -> list[uuid.UUID]:
            return [uuid.uuid4() for _ in range(count)]

        async def discard_building(*_a: Any) -> int:
            return 0

        async def start_run(_s: Any, **kw: Any) -> uuid.UUID:
            self.started = kw
            return RUN

        async def write_groups(_s: Any, _run: Any, purpose: str, groups: Sequence[Any]) -> None:
            self.groups[purpose] = list(groups)

        async def get_run(*_a: Any) -> Any:
            return SimpleRun()

        async def flip_current(_s: Any, _run: Any, counters: dict[str, int]) -> None:
            self.flipped = dict(counters)

        async def prune_runs(*_a: Any) -> int:
            return 0

        async def live_pairs(*_a: Any) -> dict[Any, str]:
            return {}

        async def all_frames(_env: Env) -> dict[int, MemberDoc]:
            return {k: MemberDoc(k, v) for k, v in FRAMES.items()}

        async def publish(*_a: Any, **_kw: Any) -> None:
            return None

        for fake in (
            clear_edges, replace_edges, load_edges, new_ids, discard_building, start_run,
            write_groups, get_run, flip_current, prune_runs,
        ):  # fmt: skip
            monkeypatch.setattr(repo, fake.__name__, fake)
        monkeypatch.setattr(repo, 'current_run', none)
        monkeypatch.setattr(repo, 'load_groups', nothing_stored)
        monkeypatch.setattr(duplicate_verdicts, 'live_pairs', live_pairs)
        monkeypatch.setattr(build, 'all_frames', all_frames)
        monkeypatch.setattr(runs, 'apublish', publish)

        async def stack_marks(project: uuid.UUID, run: uuid.UUID, previous: Any) -> None:
            self.stack_marks.append((project, run, previous))

        monkeypatch.setattr(runs, 'start_stack_marks', stack_marks)


@dataclasses.dataclass
class SimpleRun:
    id: uuid.UUID = RUN


@asynccontextmanager
async def _scope() -> AsyncIterator[Any]:
    yield object()  # every repository call is a fake: the session is never used


def _env() -> Env:
    plan = LevelPlan(
        level='image',
        space_key='frame',
        vector_table='vec_frame',
        dim=DIM,
        dedup_cosine=0.98,
        leak_cosine=0.98,
        k=8,
        max_group_size=100,
        same_detector_class=False,
    )
    profile = fake_as(ActiveProfile, SimpleNamespace(config_id=uuid.uuid4(), revision=1))
    return Env(
        scope=_scope,
        project_id=PROJECT,
        profile=profile,
        plan=plan,
        job_id=None,
    )


def test_the_run_frame_of_a_project_level_has_no_client_and_no_index() -> None:
    fields = {f.name for f in dataclasses.fields(Env)}
    assert 'client' not in fields
    assert {f.name for f in dataclasses.fields(LevelPlan)} & {'index', 'client'} == set()


@pytest.mark.asyncio
async def test_a_project_run_with_a_fake_session_and_no_client_runs_to_its_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = FakeRecord()
    record.install(monkeypatch)

    summary = await build.full_build(_env())

    assert summary is not None
    assert summary.run_id == RUN
    assert (summary.members_scored, summary.dedup_groups, summary.leak_groups) == (5, 2, 2)
    assert summary.grouped_members == 4
    assert {frozenset(g.members) for g in record.groups['dedup']} == {
        frozenset({1, 2}),
        frozenset({3, 4}),
    }
    assert record.started['project_id'] == PROJECT
    assert record.started['level'] == 'image'
    assert record.flipped is not None
    assert record.flipped['dedup_groups'] == 2
    assert record.stack_marks == [(PROJECT, RUN, None)]
