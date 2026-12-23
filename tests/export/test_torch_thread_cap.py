"""A run that caps the threads of a worker keeps its cap after Ultralytics chose a CPU device."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from _torch_threads import keep_the_thread_cap
from ultralytics.utils import torch_utils


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _capped_run(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    before = torch.get_num_threads()
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    torch.set_num_threads(3)  # what an earlier test of the worker left
    keep_the_thread_cap(monkeypatch)
    yield
    torch.set_num_threads(before)


def test_the_threads_an_earlier_test_left_are_taken_back() -> None:
    assert torch.get_num_threads() == 1


def test_choosing_the_cpu_does_not_raise_the_cap() -> None:
    torch_utils.select_device('cpu', verbose=False)
    assert torch.get_num_threads() == 1
