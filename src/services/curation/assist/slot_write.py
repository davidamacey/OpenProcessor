"""Who produced an assist answer: the run's identity, shared by every writer of its rows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunMeta:
    """Who produced an assist answer."""

    run_id: str
    created_at: str
    vlm_endpoint: str
    vlm_model: str
    prompt_pack: str
    prompt_pack_revision: int | None


__all__ = ['RunMeta']
