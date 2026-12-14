"""The trainer modules are a flat directory on ``PYTHONPATH`` in their image; so they are here.

The tests marked ``image`` run in the built trainer image and only when ``-m image`` asks (``tests/_tiers.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from _tiers import deselect_unless_asked


if TYPE_CHECKING:
    import pytest


TRAINER_DIR = Path(__file__).resolve().parents[2] / 'docker' / 'trainer'
if str(TRAINER_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINER_DIR))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'image')
