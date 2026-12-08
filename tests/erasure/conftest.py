from __future__ import annotations

from typing import TYPE_CHECKING

import pytest


if TYPE_CHECKING:
    from fixtures.job_fixtures import FakeProducer


@pytest.fixture(autouse=True)
def _no_real_broker(broker: FakeProducer) -> None:
    """A photo erase ends by starting ``library_render_sweep``; the recording fake takes that
    message so no test of this directory reaches a broker."""
