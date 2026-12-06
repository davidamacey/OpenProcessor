"""The value of ``deployment_settings('vlm_paused_for_training')``: who pauses the VLM workers.

One jsonb document with one section per holder, so the arbiter tick and ``openprocessor vlm use``
change their own section and never each other's:

``arbiter``     the tick's record: the jobs that hold cards (``claims``), the services it stopped
                (``stopped``), the claims whose services are confirmed stopped (``acknowledged``),
                and the last Docker failure (``error``).
``vlm_switch``  ``{'at': <epoch seconds>}``: a model swap is in progress (``openprocessor vlm
                use``). A crashed command must not pause the workers forever, so a section older
                than :data:`SWITCH_TTL_S` counts for nothing.
``sequencer``   the home GPU sequencer's record (:class:`SequencerRecord`): the queues it holds while a
                claim runs (``held_queues``) and the Triton models it took off the card
                (``unloaded``). On ``tiny`` and ``small`` the sequencer, not the Docker-socket arbiter,
                serves the claims: it writes its confirmed claims into the ``arbiter`` section, so the
                VLM pause and the claim wait read them as they read the arbiter's. Its hold is a
                second source beside a person's queue pause (``queue_controls``): the worker's claim and
                the reaper read both, and each side clears only its own.

The VLM workers idle while any holder holds (:func:`is_paused`).

A train, probe or bake-off handler starts its run once its own job id is in ``acknowledged``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.config.queue import TaskQueues


KEY = 'vlm_paused_for_training'
ARBITER = 'arbiter'
VLM_SWITCH = 'vlm_switch'
SEQUENCER = 'sequencer'
HELD_QUEUES = 'held_queues'
SWITCH_TTL_S = 1800.0
SEQUENCER_QUEUES = (TaskQueues.LIBRARY, TaskQueues.MEDIA_ANALYSE)
"""The queues the sequencer holds while a claim runs: the two whose jobs call the Triton models (the library's
photo and face work, the video analysis). ``periodic`` and ``interactive`` are never held, and the erasure kinds
are exempt from every hold (:data:`src.domain.queue_words.EXEMPT_KINDS`)."""


@dataclass(frozen=True)
class ArbiterRecord:
    """The tick's section of the document."""

    claims: tuple[str, ...] = ()
    stopped: tuple[str, ...] = ()
    acknowledged: tuple[str, ...] = ()
    error: str | None = None
    at: float = field(default_factory=time.time)

    def to_json(self) -> dict[str, Any]:
        return {
            'claims': list(self.claims),
            'stopped': list(self.stopped),
            'acknowledged': list(self.acknowledged),
            'error': self.error,
            'at': self.at,
        }

    @classmethod
    def from_json(cls, raw: Any) -> ArbiterRecord:
        if not isinstance(raw, dict):
            return cls()
        return cls(
            claims=tuple(str(c) for c in raw.get('claims') or ()),
            stopped=tuple(str(s) for s in raw.get('stopped') or ()),
            acknowledged=tuple(str(a) for a in raw.get('acknowledged') or ()),
            error=raw.get('error'),
            at=float(raw.get('at') or 0.0),
        )


@dataclass(frozen=True)
class SequencerRecord:
    """The home sequencer's section of the document."""

    held_queues: tuple[str, ...] = ()
    unloaded: tuple[str, ...] = ()
    at: float = field(default_factory=time.time)

    @property
    def active(self) -> bool:
        """It holds a queue or still has models to put back."""
        return bool(self.held_queues or self.unloaded)

    def to_json(self) -> dict[str, Any]:
        return {HELD_QUEUES: list(self.held_queues), 'unloaded': list(self.unloaded), 'at': self.at}

    @classmethod
    def from_json(cls, raw: Any) -> SequencerRecord:
        if not isinstance(raw, dict):
            return cls()
        return cls(
            held_queues=_names(raw.get(HELD_QUEUES)),
            unloaded=_names(raw.get('unloaded')),
            at=float(raw.get('at') or 0.0),
        )


def _names(raw: Any) -> tuple[str, ...]:
    return tuple(str(n) for n in raw) if isinstance(raw, list) else ()


def sequencer_record(value: Any) -> SequencerRecord:
    """The sequencer section of a stored document (empty when there is none)."""
    return SequencerRecord.from_json(value.get(SEQUENCER) if isinstance(value, dict) else None)


def sequencer_holds(value: Any, queue: str) -> bool:
    """Whether the sequencer holds ``queue`` in this document (the Python twin of the SQL the claim and the
    reaper run; a person's pause is the ``queue_controls`` row and is not read here)."""
    return queue in sequencer_record(value).held_queues


def sequenced_record(
    claims: tuple[str, ...], previous: ArbiterRecord, *, confirmed: bool, error: str | None
) -> ArbiterRecord:
    """The ``arbiter`` section the sequencer writes after a pass.

    ``confirmed`` means every model the claims do not need is off the card: then every claim is acknowledged.
    Otherwise a claim keeps the acknowledgement it had (its run started on it) and a new one waits.
    """
    acknowledged = claims if confirmed else tuple(a for a in previous.acknowledged if a in claims)
    return ArbiterRecord(claims=claims, stopped=(), acknowledged=acknowledged, error=error)


def arbiter_record(value: Any) -> ArbiterRecord:
    """The arbiter section of a stored document (empty when there is none)."""
    return ArbiterRecord.from_json(value.get(ARBITER) if isinstance(value, dict) else None)


def switch_active(value: Any, *, now: float | None = None) -> bool:
    """A ``vlm use`` swap section younger than :data:`SWITCH_TTL_S`."""
    section = value.get(VLM_SWITCH) if isinstance(value, dict) else None
    if not isinstance(section, dict):
        return False
    at = float(section.get('at') or 0.0)
    return ((time.time() if now is None else now) - at) < SWITCH_TTL_S


def is_paused(value: Any, *, now: float | None = None) -> bool:
    """Whether the VLM workers must idle: a card-holding claim or a live model swap."""
    return bool(arbiter_record(value).claims) or switch_active(value, now=now)
