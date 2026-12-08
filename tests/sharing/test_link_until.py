"""The date in a link's served sentence follows the one rule: month first, "December 31, 2026"."""

from __future__ import annotations

import datetime as dt

from src.services.sharing import link_access


def test_the_expiry_in_the_visitor_sentence_is_written_month_first() -> None:
    moment = dt.datetime(2026, 12, 31, 23, 30, tzinfo=dt.timezone(dt.timedelta(hours=-5)))
    assert link_access._until(moment) == 'January 1, 2027'
    assert (
        link_access._until(dt.datetime(2026, 12, 31, 9, 30, tzinfo=dt.UTC)) == 'December 31, 2026'
    )
