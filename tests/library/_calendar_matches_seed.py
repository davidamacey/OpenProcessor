"""Rows for the tests of the calendar match statements: an account, its calendars, entries and matches."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from db._library_people_seed import PeopleWorld


class Matches:
    """An account of ``w``'s library with calendars; each entry gets an event of its own to match."""

    def __init__(self, w: PeopleWorld) -> None:
        self.w = w
        self.account = self._one(
            'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
            "VALUES (%s, 'ics_file', 'a', 'active') RETURNING account_key",
            w.project,
        )

    def _one(self, statement: str, *args: Any) -> int:
        return int(self.w.sql(statement, *args)[0][0])

    def source(self, **columns: Any) -> int:
        """A calendar of the account; ``columns`` are its switch columns (``enabled``, the two limits)."""
        names = ['project_id', 'account_key', 'external_id', 'title', 'time_zone', *columns]
        values = [self.w.project, self.account, uuid.uuid4().hex[:8], 't', 'UTC', *columns.values()]
        return self._one(
            f'INSERT INTO calendar_sources ({", ".join(names)}) '  # nosec B608  fixed names; values are bound
            f'VALUES ({", ".join(["%s"] * len(names))}) RETURNING source_key',
            *values,
        )

    def match(
        self, source: int, *, score: float, state: str = 'suggested', decided_by: str | None = None
    ) -> int:
        """A match of a new entry of ``source`` to a new event; the entry's key."""
        entry = self._one(
            'INSERT INTO calendar_events (project_id, source_key, external_id, summary, time_zone, '
            'event_type, status, visibility, updated_at, start_at) '
            "VALUES (%s, %s, %s, 'x', 'UTC', 'default', 'confirmed', 'default', now(), now()) "
            'RETURNING calendar_event_key',
            self.w.project,
            source,
            uuid.uuid4().hex[:8],
        )
        event = self._one(
            "INSERT INTO entities (project_id, kind) VALUES (%s, 'event') RETURNING entity_key",
            self.w.project,
        )
        self.w.sql(
            'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
            'reasons, state, decided_by) VALUES (%s, %s, %s, %s, %s, %s, %s)',
            self.w.project,
            entry,
            event,
            score,
            '[]',
            state,
            decided_by,
        )
        return entry

    def states(self, *entries: int) -> dict[int, tuple[str, str | None]]:
        rows = self.w.sql(
            'SELECT calendar_event_key, state, decided_by FROM calendar_matches '
            'WHERE calendar_event_key = ANY(%s)',
            list(entries),
        )
        return {r[0]: (r[1], r[2]) for r in rows}
