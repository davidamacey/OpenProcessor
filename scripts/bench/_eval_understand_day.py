"""The day of an understanding evaluation (lane EK10).

RQ1's expected parses were written for the library day of its vocabulary snapshot: "yesterday", "last winter" or
"2 days ago" name fixed spans. The product reads "today" from the library's own clock (``settings.day_of``: the
library's time zone, never a request parameter or header), so a stack on another day serves other spans for the
same words. The product has no way to pin "now" for an evaluation, so the kit evaluates relative to the day the
stack serves, the way RQ1 did relative to its own: every expected date span that RQ1's own date rules produce at
the library day is recomputed by the same rules at the stack's day. A span those rules do not produce (a date the
RQ1 dateparser arm read) is kept as written and counted.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, Any

from scripts.research.sentence_parser import parse as rq1


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def stack_day(yesterday_chips: Sequence[Mapping[str, Any]]) -> dt.date | None:
    """The day the stack serves, from the span of its reading of "yesterday" (the day after it)."""
    for chip in yesterday_chips:
        start = (chip['filter'].get('taken_from') or '')[:10]
        if chip['kind'] == 'date' and start:
            return dt.date.fromisoformat(start) + dt.timedelta(days=1)
    return None


def _spans(text: str, index: rq1.Index) -> list[str]:
    return [f'{a}..{b}' for _, _, a, b in rq1.dates_in(rq1.tokens(text)[: rq1.MAX_WORDS], index)]


def rebase_rows(
    rows: Sequence[dict[str, Any]], vocabulary: Mapping[str, Any], day: dt.date
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The rows with each expected date span read at ``day`` instead of the vocabulary's library day, and the
    counts of spans moved and spans kept as written."""
    base = rq1.build_index(dict(vocabulary))
    then, now = base, dataclasses.replace(base, today=day)
    moved = kept = 0
    out: list[dict[str, Any]] = []
    for row in rows:
        old, new = _spans(row['text'], then), _spans(row['text'], now)
        chips = []
        for chip in row['chips']:
            if chip['kind'] == 'date' and chip['value'] in old and len(old) == len(new):
                chips.append({**chip, 'value': new[old.index(chip['value'])]})
                moved += 1
                continue
            kept += chip['kind'] == 'date'
            chips.append(chip)
        out.append({**row, 'chips': chips})
    return out, {'date_spans_moved': moved, 'date_spans_kept_as_written': kept}
