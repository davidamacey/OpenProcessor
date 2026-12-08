"""The match an event card shows names its calendar entry, so the event page can ask for that entry's album."""

from __future__ import annotations

import uuid

from src.db.repos.calendar_matches import MatchRef
from src.domain.calendar_words import PRIVATE_SUMMARY
from src.services.library.event_lists import _match_ref


def test_the_ref_carries_the_id_of_the_entry() -> None:
    entry, match = uuid.uuid4(), uuid.uuid4()
    ref = _match_ref(MatchRef(70, 'accepted', 'Easter', 'default', entry, match))
    assert ref is not None
    assert (ref.calendar_event_id, ref.summary, ref.state) == (str(entry), 'Easter', 'accepted')
    assert ref.match_id == str(match)


def test_a_private_entry_keeps_its_id_and_loses_its_words() -> None:
    entry = uuid.uuid4()
    ref = _match_ref(MatchRef(70, 'suggested', 'Dentist', 'private', entry, uuid.uuid4()))
    assert ref is not None
    assert (ref.calendar_event_id, ref.summary) == (str(entry), PRIVATE_SUMMARY)
