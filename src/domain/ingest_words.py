"""The words of the ingest status panel: what an empty count means, served so the page invents none."""

from __future__ import annotations

from typing import Final


NOTHING_INGESTED: Final = (
    'No photo has been ingested into this project yet. The space used counts everything you '
    'have uploaded, including files that were not ingested here.'
)


def status_note(total: int) -> str | None:
    """What a total of nothing means beside a nonzero amount of space used; ``None`` when photos exist."""
    return NOTHING_INGESTED if total == 0 else None
