"""The words of the calendar codes are served in the accounts answer, one for every code of the wire."""

from __future__ import annotations

import asyncio
import typing

from _calendar_fakes import NO_SESSION, PROJECT, FakeRepo, FakeTx, secrets_folder

from src.domain import calendar_words
from src.schemas.curation import library_calendar as wire, library_create
from src.services.library.calendar import accounts


def test_every_code_of_the_wire_has_a_word_and_no_word_lacks_a_code() -> None:
    assert set(calendar_words.PROVIDER_LABELS) == set(typing.get_args(wire.CalendarProvider))
    assert set(calendar_words.STATE_LABELS) == set(typing.get_args(wire.CalendarStatus))
    assert set(calendar_words.MATCH_STATE_LABELS) == set(
        typing.get_args(library_create.CalendarMatchState)
    )
    assert set(calendar_words.DECIDED_BY_LABELS) == set(typing.get_args(wire.MatchDecider))


def test_the_accounts_answer_carries_the_tables(tmp_path, monkeypatch) -> None:
    secrets_folder(tmp_path, monkeypatch)
    monkeypatch.setattr(accounts, 'repo', FakeRepo())
    monkeypatch.setattr(accounts, 'project_tx', FakeTx())
    listed = asyncio.run(accounts.list_accounts(NO_SESSION, PROJECT))
    assert listed.labels.providers == calendar_words.PROVIDER_LABELS
    assert listed.labels.states == calendar_words.STATE_LABELS
    assert listed.labels.match_states == calendar_words.MATCH_STATE_LABELS
    assert listed.labels.decided_by == calendar_words.DECIDED_BY_LABELS
    assert listed.labels.decided_by['auto'] == 'Accepted automatically'
    assert listed.labels.states['needs_reauth'] == 'Needs reconnecting'
