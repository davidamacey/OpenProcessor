"""The per-box clause of the region cluster cards (lane S6c moves the cards onto the record).

The box vectors of clustering and of the false-positive matcher are read from the record through
``src.db.repos.vector_stream.stream_box_vectors``; automated box states are machine verdicts written
through ``apply`` (``src.services.clustering.region_fp``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import get_region_fields


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config.region_fields import RegionFields


def box_state_clause(states: Sequence[str], F: RegionFields | None = None) -> dict[str, Any]:
    """The per-box clause ``state in states`` (one nested clause, so any
    further per-box filter ANDed into it matches the same box)."""
    F = F or get_region_fields()
    return {'terms': {f'{F.boxes}.{F.boxes_state}': list(states)}}


__all__ = ['box_state_clause']
