"""The words of the calendar codes, served so no screen keeps its own list.

The accounts answer carries these tables (``CalendarAccounts.labels``): what kind of calendar an account
is, whether it is working, where a match stands. ``tests/library/test_calendar_words.py`` pins each table
to the codes the wire declares, so a code added to the wire fails there until it has a word.
"""

from __future__ import annotations

from typing import Final


PROVIDER_LABELS: Final = {
    'google': 'Google Calendar',
    'ics_file': 'ICS file',
    'ics_url': 'ICS link',
    'caldav': 'CalDAV calendar',
}
STATE_LABELS: Final = {
    'active': 'Connected',
    'needs_reauth': 'Needs reconnecting',
    'disabled': 'Switched off',
}
MATCH_STATE_LABELS: Final = {
    'suggested': 'To review',
    'accepted': 'Accepted',
    'rejected': 'Rejected',
}
DECIDED_BY_LABELS: Final = {
    'person': 'Decided by you',
    'auto': 'Accepted automatically',
}
"""Who decided a match that is not still to review, by code (``CalendarMatch.decided_by``)."""
TRUST_OFFER_SENTENCES: Final = {
    'disable': 'You rejected {rejected} of {decided} matches from this calendar. Turn it off?',
    'auto_accept': (
        'You accepted {accepted} of {decided} matches from this calendar. '
        'Accept its matches of {score}% or more without asking?'
    ),
}
"""The offer a calendar's record earns, by offer name; the counts and the limit taking it sets fill the braces."""
UTILITY_MARK: Final = 'Looks like a screenshot or a document'
"""The mark of a candidate for a calendar album that the library counts as a utility photo."""
TAKEN_OUT_MARK: Final = 'You took it out'
"""The mark of a candidate for a calendar album that the person took out of it."""
PRIVATE_SUMMARY: Final = 'Private'
"""What the list of calendar entries shows for the title of a private or confidential entry."""
PRIVATE_VISIBILITIES: Final = frozenset({'private', 'confidential'})
