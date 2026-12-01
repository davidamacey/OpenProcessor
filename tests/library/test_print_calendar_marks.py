"""The month photos and the day marks of a printed calendar (lane L-SRC).

Offline: the statements are answered by small fakes. The statement of the birthdays of a set of months
(P7) has its plan test in ``tests/db/test_prints_plans.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.library.people import birthdays


PROJECT = uuid.UUID(int=12)


def _rule(kind: str, level: str, person: int | None) -> SimpleNamespace:
    return SimpleNamespace(subject_kind=kind, level=level, person_key=person)


@pytest.fixture
def left_out_world(monkeypatch: pytest.MonkeyPatch) -> list[SimpleNamespace]:
    """The enabled rules the library scope carries, and the people whose erasure runs."""
    rules: list[SimpleNamespace] = []

    async def scope(*_a: Any, **_k: Any) -> object:
        return object()

    async def forgetting(*_a: Any) -> set[int]:
        return {40}

    monkeypatch.setattr(birthdays, 'library_scope', scope)
    monkeypatch.setattr(birthdays, 'rules_of', lambda _scope: tuple(rules))
    monkeypatch.setattr(birthdays.person_faces, 'persons_under_forget', forgetting)
    return rules


def test_the_people_a_created_output_leaves_out_are_the_block_and_hide_rules_and_erasures(
    left_out_world: list[SimpleNamespace],
) -> None:
    left_out_world += [
        _rule('person', 'block', 10),
        _rule('person', 'hide', 11),
        _rule('person', 'show_less', 12),
        _rule('date', 'block', None),
        _rule('person', 'block', None),
    ]
    found = asyncio.run(birthdays.left_out_people(None, PROJECT))  # type: ignore[arg-type]
    assert found == {10, 11, 40}
