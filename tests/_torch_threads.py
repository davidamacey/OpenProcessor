"""The torch threads of a test worker (entered for every test by ``tests/conftest.py``, ``_clean_process``)."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import pytest


def keep_the_thread_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that caps the threads of a worker (``OMP_NUM_THREADS``) keeps its cap when a test uses Ultralytics:
    its ``select_device`` sets torch to 8 threads for a CPU run, for the rest of the process. With 16 workers on
    16 cores those threads waited for each other, and every later torch test of the worker took 30 times as long."""
    cap = os.environ.get('OMP_NUM_THREADS', '')
    torch_utils = sys.modules.get('ultralytics.utils.torch_utils')
    if torch_utils is None or not cap.isdecimal():
        return
    monkeypatch.setattr(torch_utils, 'NUM_THREADS', int(cap))
    torch = sys.modules['torch']
    if torch.get_num_threads() != int(cap):
        torch.set_num_threads(int(cap))
