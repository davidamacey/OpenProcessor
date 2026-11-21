"""The state of the full-image open-vocabulary pass on a photo, as the wire names it.

The record keeps it in the analysis ledger (kind ``open_vocab``, 15a section 2.3); these are the four
words the wire and the selector use, and the ledger state and reason each one stands for.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args


if TYPE_CHECKING:
    from collections.abc import Iterable

#: ``pending`` (queued by ingest, not run yet: a segmenter outage leaves it so), ``done``,
#: ``skipped_gate`` (every target was gated off: nothing was run) or ``failed``.
OpenVocabStatus = Literal['pending', 'done', 'skipped_gate', 'failed']
OPEN_VOCAB_STATUSES: tuple[str, ...] = get_args(OpenVocabStatus)

#: The ledger state of each status; ``skipped_gate`` is the state ``skipped`` with this reason.
_LEDGER_STATE = {
    'pending': 'pending',
    'done': 'done',
    'skipped_gate': 'skipped',
    'failed': 'failed',
}
GATE_REASON = 'gate'


def ledger_state(status: OpenVocabStatus) -> tuple[str, str | None]:
    """The ledger ``(state, reason)`` that records ``status``."""
    return _LEDGER_STATE[status], GATE_REASON if status == 'skipped_gate' else None


def ledger_states(statuses: Iterable[str]) -> list[str]:
    """The ledger states the wire ``statuses`` select."""
    return sorted({_LEDGER_STATE[s] for s in statuses})


__all__ = [
    'GATE_REASON',
    'OPEN_VOCAB_STATUSES',
    'OpenVocabStatus',
    'ledger_state',
    'ledger_states',
]
