"""Why a suggested memory kept the picks of older rules after a build, and the rule that ends it.

The shape is a real failing event memory's, taken from its counts only (no photo, title or place): one day,
22 picks, 18 pairs of picks within 10 s, four bursts split by gaps of 980 s, 12.5 s and 208 s. The current
choice (:func:`~src.services.library.memories.curate.curate` then
:func:`~src.domain.memory_selection.select`) can never return such picks: the burst rule keeps no two within
``burst_seconds``. So the memory was not rebuilt at all: its subject is no candidate of the rules in force (the
day is no standout event any more), and the build only retired memories it rebuilt. The clean-up's age rule
kept it with its old picks for ``lifecycle.stale_days``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from src.db.repos import library_memory_writes as writes
from src.domain import memory_catalogue as catalogue
from src.domain.memory_selection import Shot, select
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories import builder
from src.services.library.memories.candidates import Candidate
from src.services.library.memories.curate import curate
from tests._fake_args import fake_producer


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID(int=7)
NOW = dt.datetime(2026, 12, 5, 3, 0, tzinfo=dt.UTC)
DAY = (dt.date(2026, 5, 11), dt.date(2026, 5, 11))
GAPS_S = (
    4.1, 1.6, 2.1, 1.8, 979.6, 5.1, 2.3, 12.5, 1.3, 2.7, 2.5,
    1.5, 3.8, 207.6, 5.1, 6.5, 4.9, 7.9, 1.7, 6.7, 0.8,
)  # fmt: skip
"""The seconds between the 22 picks of the failing memory, in time order."""
BURST_S = 10.0


def _shots() -> list[Shot]:
    start = dt.datetime(2026, 5, 11, 16, 12, 58, tzinfo=dt.UTC)
    times = [start]
    for gap in GAPS_S:
        times.append(times[-1] + dt.timedelta(seconds=gap))
    eye = np.eye(len(times), dtype=np.float32)
    return [
        Shot(100 + i, t, quality=0.5 + 0.01 * (i % 7), vector=eye[i], faces=((0.3, 0.3, 0.6, 0.6),))
        for i, t in enumerate(times)
    ]


def _pairs_within(times: list[dt.datetime], seconds: float) -> int:
    ordered = sorted(times)
    return sum(1 for a, b in pairwise(ordered) if (b - a).total_seconds() <= seconds)


def test_the_fixture_has_the_failing_memorys_shape() -> None:
    shots = _shots()
    assert len(shots) == 22
    assert _pairs_within([s.taken for s in shots], BURST_S) == 18


def test_the_current_choice_never_returns_those_picks() -> None:
    """Every frame is distinct (orthogonal vectors), so only the clock thins: the moments hold no two shots
    within ``burst_seconds`` and a choice from them holds none either. Picks with 18 such pairs are not the
    current rules' choice."""
    profile = MemoriesProfileBody()
    assert profile.selection.burst_seconds == BURST_S
    cut = curate(_shots(), 1, profile, frame_space='pe_core_l14_336_v1')
    assert _pairs_within([s.taken for s in cut.moments], BURST_S) == 0
    assert len(cut.moments) < 22
    chosen = select(
        cut.moments,
        total=cut.total,
        diversity=profile.selection.diversity,
        max_chapters=profile.selection.max_chapters,
    )
    assert _pairs_within([p.shot.taken for p in chosen.picks], BURST_S) == 0


def test_a_routine_day_of_that_shape_is_no_memory() -> None:
    """An ordinary day at home with nothing but its photos needs ``minimums.day_moments`` moments: the four
    bursts are far fewer, so the current rules make no memory of it."""
    cut = curate(_shots(), 1, MemoriesProfileBody(), routine=True, frame_space='pe_core_l14_336_v1')
    assert cut.dull


def _stored(key: int, subject: str, version: str, state: str = 'suggested') -> writes.StoredMemory:
    return writes.StoredMemory(key, 'event', subject, *DAY, state, None, generator_version=version)


def _build(monkeypatch: pytest.MonkeyPatch, t: SimpleNamespace, outcomes: dict[str, str]) -> Any:
    async def fake_targets(*_a: Any, **_k: Any) -> Any:
        return t

    async def write(_p: Any, _t: Any, c: Candidate, *_a: Any, **_k: Any) -> str:
        return outcomes[c.subject]

    monkeypatch.setattr(builder, '_targets', fake_targets)
    monkeypatch.setattr(builder, '_write_one', write)
    return asyncio.run(
        builder.build_kind(
            PROJECT, 'event', fake_producer(), loaded=None, now=NOW, cancelled=lambda: False
        )
    )


def test_a_memory_of_older_rules_that_no_candidate_makes_is_retired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failing memory: suggested, made under older rules, and its subject is no candidate tonight. It is
    never rebuilt, so the build retires it (the clean-up deletes it unless a person touched it). One made under
    the current rules, a saved one and a dismissed one are left alone, and a twin the reconcile retired keeps
    its own reason."""
    old, current = 'memories/4', builder.GENERATOR_VERSION
    made = Candidate('event', 'event:1', *DAY, 30)
    t = SimpleNamespace(
        todo=[made],
        stored={
            'event:1': _stored(10, 'event:1', old),
            'event:2': _stored(11, 'event:2', old),
            'event:3': _stored(12, 'event:3', current),
            'event:4': _stored(13, 'event:4', old, 'saved'),
            'event:5': _stored(14, 'event:5', old, 'dismissed'),
            'event:6': _stored(15, 'event:6', old),
        },
        counting=[],
        n_candidates=1,
        subjects=frozenset({'event:1'}),
        superseded=frozenset({15}),
    )
    result = _build(monkeypatch, t, {'event:1': builder.WRITTEN})
    assert dict(result.retired) == {
        11: catalogue.NOT_MADE_ANY_MORE,
        15: catalogue.DUPLICATE,
    }
    assert result.rebuilt == 1


def test_a_cancelled_build_retires_no_absent_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """A build stopped before every candidate was seen does not know tonight's subjects: nothing absent is
    retired (the job cleans nothing either)."""
    made = Candidate('event', 'event:1', *DAY, 30)
    t = SimpleNamespace(
        todo=[made],
        stored={'event:2': _stored(11, 'event:2', 'memories/4')},
        counting=[],
        n_candidates=1,
        subjects=frozenset({'event:1'}),
        superseded=frozenset(),
    )

    async def fake_targets(*_a: Any, **_k: Any) -> Any:
        return t

    monkeypatch.setattr(builder, '_targets', fake_targets)
    result = asyncio.run(
        builder.build_kind(
            PROJECT, 'event', fake_producer(), loaded=None, now=NOW, cancelled=lambda: True
        )
    )
    assert result.finished is False
    assert dict(result.retired) == {}
