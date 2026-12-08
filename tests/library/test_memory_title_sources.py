"""Where a memory's title comes from: the order of the sources, what a hosted request holds, and that the
default never calls a model. The table's own rows are tested in ``tests/domain/test_memory_titles.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_memory_occasions import World, match

from src.db.repos.meaning_reads import PhotoMeaningRow
from src.domain.memory_titles import load_templates
from src.schemas.curation.library_create import LibrarySettings
from src.services.library import settings as library_settings
from src.services.library.memories import kinds_more, title_sources, titles
from src.services.library.memories.candidate_types import Candidate
from src.services.library.memories.title_sources import TitleFacts


NOTE = Path(__file__).resolve().parents[2] / 'docs' / 'research' / 'title_model_eval.md'
TEMPLATES = load_templates('en')
DAY = dt.date(2024, 5, 4)


def candidate(kind: str = 'event', **facts: Any) -> Candidate:
    return Candidate(
        kind,
        f'{kind}:1',
        DAY,
        DAY + dt.timedelta(days=2),
        30,
        {'day': 3, 'month': 5, 'year': 2024, 'days': 3, **facts},
    )


def facts_of(
    c: Candidate, *, variant: str = 'plain', hosted: bool = False, **more: Any
) -> TitleFacts:
    sheet = titles.fact_sheet(c, n_people=2, event_words=['Hiking'], scene_words=['Snow'])
    return TitleFacts(
        c.facts,
        variant,
        more.pop('event_kind', None),
        TEMPLATES,
        'en',
        vlm_titles=titles.HOSTED if hosted else 'off',
        sheet=sheet if hosted else None,
    )


class Labeler:
    """A model that only answers text: the one method a title request may use."""

    def __init__(self, *replies: dict[str, Any] | None) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    async def ask_json(self, system: str, user: str) -> dict[str, Any] | None:
        self.calls.append((system, user))
        return self.replies.pop(0) if self.replies else None


def with_labeler(monkeypatch: pytest.MonkeyPatch, labeler: Labeler | None) -> None:
    async def active() -> Any:
        return labeler

    monkeypatch.setattr(titles, 'active_labeler', active)


def title_of(c: Candidate, t: TitleFacts) -> tuple[str, str]:
    return asyncio.run(title_sources.title_of(c, t))


GOOD = {'title': 'Up and over', 'subtitle': 'Three days out'}


def test_the_sources_are_in_the_order_calendar_holiday_birthday_hosted_then_the_table() -> None:
    assert [s.__name__ for s in title_sources.TITLE_SOURCES] == [
        'calendar_source',
        'holiday_source',
        'birthday_source',
        'hosted_source',
        'from_table',
    ]


def test_an_accepted_entrys_own_title_comes_first_even_when_the_hosted_option_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labeler = Labeler(GOOD)
    with_labeler(monkeypatch, labeler)
    c = candidate('calendar', calendar_title='Anna and Bo wedding')
    assert title_of(c, facts_of(c, hosted=True)) == ('Anna and Bo wedding', 'calendar')
    assert labeler.calls == []


def test_a_holiday_is_titled_by_its_name_and_a_birthday_by_its_person() -> None:
    h = candidate('holiday', event='Christmas Day', holiday='Christmas Day')
    assert title_of(h, facts_of(h)) == ('Christmas Day, 2024', 'holiday')
    assert title_of(h, facts_of(h, variant='place')) == ('Christmas Day, 2024', 'holiday')
    b = candidate('birthday', person='Ana')
    assert title_of(b, facts_of(b)) == ("Ana's birthday", 'birthday')


def test_a_holiday_or_birthday_without_a_name_falls_to_the_table() -> None:
    assert title_of(candidate('holiday'), facts_of(candidate('holiday')))[1] == 'template'
    assert title_of(candidate('birthday'), facts_of(candidate('birthday')))[1] == 'template'


def test_a_private_entrys_text_is_in_no_request(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(monkeypatch)
    world.matches = [match(5, 'Doctor: results for Ana', 'private', entity=90)]
    world.entity_counts = {90: 40}
    (c,) = kinds_more_run(world)
    labeler = Labeler(GOOD)
    with_labeler(monkeypatch, labeler)
    assert title_of(c, facts_of(c, hosted=True))[1] == 'vlm'
    sent = ' '.join(labeler.calls[0])
    assert 'Doctor' not in sent
    assert 'results' not in sent


def kinds_more_run(world: World) -> list[Candidate]:
    from test_memory_occasions import run

    return run(kinds_more.calendar_entries)


def test_a_request_is_two_strings_of_text_and_no_name_or_picture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labeler = Labeler(GOOD)
    with_labeler(monkeypatch, labeler)
    c = candidate('event', place='Lisbon', person='Ana', people=['Ana', 'Ben'])
    title_of(c, facts_of(c, hosted=True))
    ((system, user),) = labeler.calls
    assert system == titles.SYSTEM
    assert isinstance(system, str)
    assert isinstance(user, str)
    assert 'Place: Lisbon' in user
    assert 'Dates: 2024-05-04 to 2024-05-06' in user
    assert 'People: 2' in user
    assert 'Event: Hiking' in user
    assert 'Scene words: Snow' in user
    assert 'Ana' not in user
    assert not re.search(r'\{(dates|place|people|named|event|scene_words)\}', user)
    # the only method the labeler offers is the text one: a picture could not be sent through it
    assert [m for m in dir(labeler) if not m.startswith('_') and m not in ('calls', 'replies')] == [
        'ask_json'
    ]


def test_off_is_the_default_and_never_calls_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert library_settings.values_of({}).vlm_titles == 'off'
    assert LibrarySettings.model_json_schema()['properties']['vlm_titles']['enum'] == [
        'off',
        'hosted_text_only',
    ]

    async def must_not_be_asked() -> Any:
        raise AssertionError('a model was looked up while vlm_titles is off')

    monkeypatch.setattr(titles, 'active_labeler', must_not_be_asked)
    c = candidate('event')
    assert title_of(c, facts_of(c)) == ('May 3, 2024', 'template')
    # even with a sheet in hand, only the setting allows the call
    t = facts_of(c, hosted=True)
    off = TitleFacts(t.facts, t.variant, t.event_kind, t.templates, t.language, 'off', t.sheet)
    assert title_of(c, off)[1] == 'template'


def test_hosted_without_a_sheet_or_without_an_endpoint_gives_the_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = candidate('event')
    with_labeler(monkeypatch, None)
    assert title_of(c, facts_of(c, hosted=True)) == ('May 3, 2024', 'template')
    labeler = Labeler(GOOD)
    with_labeler(monkeypatch, labeler)
    t = facts_of(c, hosted=True)
    no_sheet = TitleFacts(t.facts, t.variant, t.event_kind, t.templates, t.language, titles.HOSTED)
    assert title_of(c, no_sheet)[1] == 'template'
    assert labeler.calls == []


def test_a_good_reply_is_a_vlm_title(monkeypatch: pytest.MonkeyPatch) -> None:
    with_labeler(monkeypatch, Labeler(GOOD))
    c = candidate('event')
    assert title_of(c, facts_of(c, hosted=True)) == ('Up and over', 'vlm')


@pytest.mark.parametrize(
    'bad',
    [
        None,
        {'title': 'x'},
        {'title': 'x', 'subtitle': 'y', 'extra': 1},
        {'title': 7, 'subtitle': 'y'},
        {'title': 'a' * 51, 'subtitle': 'y'},
        {'title': 'ok', 'subtitle': 'b' * 71},
        {'title': '  ', 'subtitle': 'y'},
    ],
)
def test_a_failed_schema_check_or_a_failed_call_gives_the_table_after_one_retry(
    monkeypatch: pytest.MonkeyPatch, bad: dict[str, Any] | None
) -> None:
    labeler = Labeler(bad, bad)
    with_labeler(monkeypatch, labeler)
    c = candidate('event')
    assert title_of(c, facts_of(c, hosted=True)) == ('May 3, 2024', 'template')
    assert len(labeler.calls) == 2


def test_the_retry_can_save_the_title(monkeypatch: pytest.MonkeyPatch) -> None:
    labeler = Labeler(None, GOOD)
    with_labeler(monkeypatch, labeler)
    c = candidate('event')
    assert title_of(c, facts_of(c, hosted=True)) == ('Up and over', 'vlm')
    assert len(labeler.calls) == 2


def _block_after(note: str, marker: str, fence: str) -> str:
    start = note.index(marker)
    opened = note.index(f'```{fence}\n', start) + len(f'```{fence}\n')
    return note[opened : note.index('\n```', opened)]


def test_the_prompt_and_schema_constants_are_the_ones_of_the_r8_note() -> None:
    note = NOTE.read_text(encoding='utf-8')
    assert _block_after(note, 'System message:', '').strip() == titles.SYSTEM
    assert _block_after(note, 'User message', '').strip() == titles.USER
    assert json.loads(_block_after(note, 'JSON schema', 'json')) == titles.TITLE_SCHEMA


def row(photo: int, name: str, kind: str, weight: float | None = 0.5) -> Any:
    return PhotoMeaningRow(photo, 1, str(uuid.uuid4()), name, kind, weight)


def test_scene_words_are_at_most_three_theme_or_setting_meanings_of_two_photos_best_first() -> None:
    rows = {
        1: [
            row(1, 'snow', 'theme', 0.9),
            row(1, 'city', 'setting', 0.4),
            row(1, 'hiking', 'event_kind'),
        ],
        2: [
            row(2, 'snow', 'theme', 0.8),
            row(2, 'city', 'setting', 0.4),
            row(2, 'hiking', 'event_kind'),
        ],
        3: [row(3, 'food', 'theme', 0.99), row(3, 'nature', 'setting', 0.7)],
        4: [row(4, 'nature', 'setting', 0.7), row(4, 'forest', 'theme', 0.6)],
        5: [row(5, 'forest', 'theme', 0.6), row(5, 'water', 'theme', 0.5)],
        6: [row(6, 'water', 'theme', 0.5)],
    }
    labels = {n: n.title() for n in ('snow', 'city', 'food', 'nature', 'forest', 'water', 'hiking')}
    assert titles.scene_words_of(rows, labels) == ['Snow', 'Nature', 'Forest']
    # one photo is not enough ("food"), and an event kind is never a scene word ("hiking")
    assert 'Food' not in titles.scene_words_of(rows, labels)
    assert 'Hiking' not in titles.scene_words_of(rows, labels)


def test_an_empty_sheet_says_none_and_never_holds_a_name_or_calendar_text() -> None:
    c = candidate('calendar', calendar_title='Private plans', person='Ana')
    sheet = titles.fact_sheet(c, n_people=0, event_words=[], scene_words=[])
    assert sheet['place'] == sheet['event'] == sheet['scene_words'] == 'none'
    assert 'Private' not in ' '.join(sheet.values())
    assert 'Ana' not in ' '.join(sheet.values())
