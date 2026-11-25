"""Each advisory lock class is one number: two writers sharing a class would block or skip each other.

Two chapter 5 lanes picked the same free number (66) on parallel branches; this test makes a merge
like that fail instead of shipping two ticks that skip each other's projects.
"""

from __future__ import annotations

from collections import defaultdict

from src.config import advisory_locks


def _classes() -> dict[int, list[str]]:
    by_number: dict[int, list[str]] = defaultdict(list)
    for name in dir(advisory_locks):
        value = getattr(advisory_locks, name)
        if name.isupper() and isinstance(value, int) and not isinstance(value, bool):
            by_number[value].append(name)
    return by_number


def test_no_two_lock_classes_share_a_number() -> None:
    shared = {n: names for n, names in _classes().items() if len(names) > 1}
    assert shared == {}


def test_the_module_defines_lock_classes() -> None:
    assert len(_classes()) >= 10
