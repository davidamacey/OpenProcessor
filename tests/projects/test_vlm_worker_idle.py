"""#207: the VLM worker backs off while no project has an active VLM, and the backoff is bounded."""

from __future__ import annotations

from scripts.curation._vlm_activity import IDLE_BACKOFF_MAX_S, idle_backoff_s


def test_idle_backoff_doubles_and_is_bounded() -> None:
    assert idle_backoff_s(5.0, 1) == 5.0
    assert idle_backoff_s(5.0, 2) == 10.0
    assert idle_backoff_s(5.0, 50) == IDLE_BACKOFF_MAX_S
    assert idle_backoff_s(0.0, 50) == 0.0
