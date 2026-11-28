"""The titles served for events and trips come from their own data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.domain.library_event_titles import event_title


def test_the_titles_come_from_the_data() -> None:
    day = datetime(2026, 6, 13, 10, 2, tzinfo=UTC).replace(tzinfo=None)
    assert event_title('event', day, day + timedelta(hours=8), 'Sintra, Portugal') == (
        'Saturday in Sintra, Portugal'
    )
    assert event_title('event', day, day, None) == 'Saturday, June 13, 2026'
    assert event_title('trip', day, day + timedelta(days=5), 'Paris, France') == (
        'Trip to Paris, France, June 2026'
    )
    assert event_title('event', day, day + timedelta(days=1), None) == 'June 13 to June 14'
    with pytest.raises(ValueError, match='language'):
        event_title('event', day, day, None, 'xx')
