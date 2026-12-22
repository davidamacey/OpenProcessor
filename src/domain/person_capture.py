"""The fields of a capture row a person set, as a project that reads ``photo_capture`` knows them: the
live ``capture_corrected`` and ``text_set`` claims of the photo. Pure.

A library folds those claims over the file's values (:mod:`src.domain.fold_photo`). A project has no
photo fold, so its capture row holds the person's value and the claim says which fields a later read of
the file must leave alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import split_claims
from src.domain.claim_payloads import CaptureCorrected, TextSet


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.claims import Claim

FIELD_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    'time': (
        'taken_local', 'taken_utc', 'offset_minutes', 'time_source', 'offset_source', 'time_precision',
    ),
    'place': (
        'lat', 'lon', 'has_location', 'altitude_m', 'location_accuracy_m', 'heading_deg',
        'location_precision', 'gps_speed_mps', 'gps_direction_ref', 'gps_datum',
    ),
    'title': ('title',),
    'caption': ('caption',),
}  # fmt: skip
"""The capture columns each field a person can set covers."""


def claimed_fields(claims: Sequence[Claim]) -> frozenset[str]:
    """The keys of :data:`FIELD_COLUMNS` a live claim of ``claims`` sets."""
    said: set[str] = set()
    for claim in split_claims(claims).live:
        payload = claim.payload
        if claim.kind is ClaimKind.CAPTURE_CORRECTED and isinstance(payload, CaptureCorrected):
            said |= {'time'} if payload.taken_local is not None else set()
            said |= {'place'} if payload.lat is not None or payload.place_held else set()
        elif claim.kind is ClaimKind.TEXT_SET and isinstance(payload, TextSet):
            said |= {k for k in ('title', 'caption') if getattr(payload, k) is not None}
    return frozenset(said)


def with_held_fields(
    read: Mapping[str, Any], held: Mapping[str, Any], said: frozenset[str]
) -> dict[str, Any]:
    """``read`` (a file read's capture row) with the fields of ``said`` taken from the row ``held``."""
    return {**read, **{c: held[c] for field in said for c in FIELD_COLUMNS[field]}}


__all__ = ['FIELD_COLUMNS', 'claimed_fields', 'with_held_fields']
