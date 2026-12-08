"""Stand-ins for the tests of a typed question (``test_search_ask*.py``): the job's project binding, session
and settings, and a library's names given as the sentence parser's tests give them."""

from __future__ import annotations

import datetime as dt
import types
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.domain import query_sentence as qs
from src.services.library import ask, settings, understand


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.uuid4()
TODAY = dt.date(2026, 7, 15)
WORDS_EN = qs.load_words('en')
CTX = qs.Context(TODAY, WORDS_EN, southern=False, first_year=1998)
CANARY_PERSON = 'Canaria Vexilla'


def reading(kind: str, value: str, label: str, photos: int = 0, **terms: Any) -> qs.Reading:
    return qs.Reading(kind, value, label, photos, terms)


VOCAB = qs.Vocabulary(
    names={
        'person': {
            'canaria vexilla': [reading('person', 'p-1', CANARY_PERSON, 40, person=['p-1'])]
        },
        'place': {
            'florence': [
                reading('place', 'locality:3176959', 'Florence', 90, place=['locality:3176959'])
            ]
        },
        'keyword': {'snow': [reading('keyword', 'snow', 'snow', 30, keyword=['snow'])]},
        'class': {'dog': [reading('class', 'dog', 'dog', 0, class_name=['dog'])]},
    }
)


def stand_in_library(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Bind the job to :data:`PROJECT` over :data:`VOCAB`; ``questions`` is the setting it reads and
    ``parsed`` the rests the sentence parser was given."""
    monkeypatch.setattr(qs, 'dateparser_dates', lambda _text, _ctx: [])
    state: dict[str, Any] = {'questions': 'local', 'parsed': []}

    @asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    class Session:
        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues(questions=state['questions'])

    async def parse_rest(_session: Any, _project: Any, q: Any, _language: Any) -> Any:
        state['parsed'].append(q.q)
        return qs.parse(q.q, VOCAB, CTX), understand._served('en'), WORDS_EN

    monkeypatch.setattr(ask, 'bound_job_project', bound)
    monkeypatch.setattr(ask, 'async_session_factory', lambda: lambda: Session())
    monkeypatch.setattr(ask, '_values', values)
    monkeypatch.setattr(understand, '_parsed', parse_rest)
    return state


def job(question: str) -> Any:
    return types.SimpleNamespace(job_id=uuid.uuid4(), params={'question': question})
