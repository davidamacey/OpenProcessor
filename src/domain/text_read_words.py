"""The plain reason a photo's whole-photo text read failed, by the reason the analysis ledger keeps.

The ledger row of kind ``text_reader`` is ``failed`` with the engine's branch state or the reprocess run's reason
(``engine_error``); the engine's branch state is ``error`` or ``not_run`` with a detail text. A screen shows the sentence the backend serves, never the code.
"""

from __future__ import annotations

from typing import Final


FAILED_FALLBACK: Final = 'The text reader reported an error while reading it.'
FAILED_WORDS: Final = {
    'engine_error': 'The reading engine stopped while it read this one.',
    'error': 'The reading engine stopped while it read this one.',
    'not_run': 'The reading engine did not get to read this one.',
}


def failed_sentence(reason: str | None) -> str:
    """The sentence for a failed read: the one of a known ``reason`` (an engine detail text is not one),
    else the general one."""
    return FAILED_WORDS.get(reason or '', FAILED_FALLBACK)
