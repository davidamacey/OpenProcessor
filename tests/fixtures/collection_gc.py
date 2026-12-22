"""No garbage collection while pytest collects, and the collected tests kept out of every later one.

Collecting builds millions of objects that live as long as the process, and each full collection walks all of
them to free nothing. ``gc.freeze`` then moves them to the permanent generation, so a collection during the tests
looks only at what the tests made (https://docs.python.org/3/library/gc.html#gc.freeze).
"""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import pytest


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection() -> Iterator[None]:
    gc.disable()
    try:
        return (yield)
    finally:
        gc.freeze()
        gc.enable()
