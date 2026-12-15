"""Decoders for the recorded fold cases (``contracts/json/fold_oracle/``): JSON in, domain objects out,
and the JSON form of the fold's answer to compare with what was recorded."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_layers import split_claims
from src.domain.claim_payloads import PAYLOAD_MODELS
from src.domain.claims import Claim, Subject
from src.domain.fold_locks import box_is_locked, has_import_geometry, is_locked_class
from src.domain.results import (
    ClassOpinion,
    DetectionResult,
    ItemInputs,
    ItemRow,
    MachineBox,
    MachineText,
    RegionResult,
)


if TYPE_CHECKING:
    from src.domain.claim_payloads import Box4
    from src.domain.fold_state import ItemFold


def enc(value: Any) -> Any:
    """The JSON form of a value, the encoding the README of the recorded files gives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return enc(value.value)
    if isinstance(value, datetime):
        return value.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
    if isinstance(value, BaseModel):
        return enc(value.model_dump(mode='json'))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: enc(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (set, frozenset)):
        return sorted((enc(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, (list, tuple)):
        return [enc(v) for v in value]
    if isinstance(value, dict):
        return {str(k): enc(v) for k, v in value.items()}
    msg = f'no JSON form for {type(value).__name__}'
    raise TypeError(msg)


def parse_time(text: str | None) -> datetime | None:
    return (
        None
        if text is None
        else datetime.strptime(text, '%Y-%m-%dT%H:%M:%S.%fZ').replace(tzinfo=UTC)
    )


def _box(value: list[float] | None) -> Box4 | None:
    if value is None:
        return None
    x1, y1, x2, y2 = value
    return (x1, y1, x2, y2)


def decode_claim(d: dict[str, Any]) -> Claim:
    kind = ClaimKind(d['kind'])
    s = d['subject']
    subject = Subject(
        SubjectKind(s['kind']),
        s['photo_key'],
        s['crop_id'],
        s['box_id'],
        _box(s['bbox']),
        _box(s['machine_bbox']),
        s['frame'],
        s['pair_id'],
    )
    at = parse_time(d['at'])
    assert at is not None
    return Claim(
        d['claim_id'],
        at,
        ActorKind(d['actor_kind']),
        d['actor'],
        d['op_id'],
        kind,
        subject,
        PAYLOAD_MODELS[kind].model_validate(d['payload']),
        d['withdraws_claim_id'],
    )


def decode_inputs(d: dict[str, Any]) -> ItemInputs:
    """The inverse of :func:`enc` for ``ItemInputs``."""
    at = parse_time

    def detection(x: dict[str, Any]) -> DetectionResult:
        return DetectionResult(**{**x, 'bbox': tuple(x['bbox']), 'created_at': at(x['created_at'])})

    def opinion(x: dict[str, Any]) -> ClassOpinion:
        return ClassOpinion(**{**x, 'created_at': at(x['created_at'])})

    def machine_box(x: dict[str, Any]) -> MachineBox:
        text = None if x['text'] is None else MachineText(**x['text'])
        return MachineBox(**{**x, 'bbox': tuple(x['bbox']), 'text': text})

    region = d['region']
    if region is not None:
        region = RegionResult(**{**region, 'detected_at': at(region['detected_at'])})
    return ItemInputs(
        item=ItemRow(**{**d['item'], 'created_at': at(d['item']['created_at'])}),
        frame=d['frame'],
        detections=tuple(detection(x) for x in d['detections']),
        opinions=tuple(opinion(x) for x in d['opinions']),
        region=region,
        boxes=tuple(machine_box(x) for x in d['boxes']),
        claims=tuple(decode_claim(x) for x in d['claims']),
    )


def fold_predicates(folded: ItemFold, claims: tuple[Claim, ...]) -> dict[str, Any]:
    """The lock predicates (15a 4.4) read off a folded state and the claims it was folded from."""
    s = folded.state
    live = split_claims(claims).live
    return {
        'p_is_locked_class': is_locked_class(
            class_source=s.class_source, class_validated=s.class_validated, holdout=s.holdout
        ),
        'p_is_human_deleted': s.excluded_by_human and s.excluded_reason == 'not_an_object',
        'p_has_human_geometry': s.geometry_source == 'human',
        'p_has_import_geometry': has_import_geometry(
            import_ids=s.import_ids, class_source=s.class_source, class_validated=s.class_validated
        ),
        'p_is_locked_geometry': s.geometry_locked or s.geometry_source == 'human',
        'p_is_locked_item': s.label_locked,
        'p_is_human_owned_item': any(c.actor_kind is ActorKind.HUMAN for c in live),
        'p_pinned': s.geometry_pinned,
        'p_is_locked_box': tuple(
            box_is_locked(
                source=b.source,
                rejection_reason=b.rejection_reason,
                text_source=b.text_source,
                state=b.state,
            )
            for b in folded.boxes
        ),
    }
