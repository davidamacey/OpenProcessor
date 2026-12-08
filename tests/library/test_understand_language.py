"""The sentence is read in its own language (src/services/library/understand.py): the language is chosen
from the library's ``search_languages``, a meaning is matched in it and its chip is labelled in the library's
language. The database reads of ``understand`` itself are covered by ``test_search_languages_db.py``."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from src.domain import query_sentence as qs
from src.domain.query_language import Detected
from src.schemas.curation.library_understand import UnderstandQuery
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.library import settings, understand
from src.services.library.meanings import document


DEFAULT = Path(__file__).resolve().parents[2] / 'examples' / 'meanings' / 'default.json'


def _loaded() -> document.LoadedSet:
    return document.LoadedSet(
        MeaningSetBody.model_validate(json.loads(DEFAULT.read_text(encoding='utf-8'))), 1
    )


def test_a_chosen_language_is_the_sentences_and_an_unchosen_one_is_english(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = settings.LibraryValues(search_languages=('es',))
    monkeypatch.setattr(understand, 'query_language', lambda _t, _c: Detected('es', chosen=True))
    assert understand._sentence_language(values, 'la playa') == 'es'
    monkeypatch.setattr(understand, 'query_language', lambda _t, _c: Detected('de', chosen=False))
    assert understand._sentence_language(values, 'am Strand') == 'en'
    monkeypatch.setattr(understand, 'query_language', lambda _t, _c: Detected('en', chosen=True))
    assert understand._sentence_language(values, 'the beach') == 'en'


def test_a_meaning_is_matched_in_the_sentences_language_and_labelled_in_the_librarys() -> None:
    named = understand._meaning_reader(_loaded(), 'es', 'en')
    assert named('nieve') == qs.Reading('meaning', 'snow', 'Snow')
    assert named('dia de playa') == qs.Reading('meaning', 'beach_day', 'Beach day')
    assert named('no es una cosa') is None
    english = understand._meaning_reader(_loaded(), 'en', 'en')
    assert english('nieve') is None
    assert english('snow') == qs.Reading('meaning', 'snow', 'Snow')
    assert understand._meaning_reader(None, 'es', 'en')('nieve') is None


@pytest.mark.asyncio
async def test_understand_detects_and_model_words_in_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str | None] = []

    async def fake(
        _s: Any, _p: uuid.UUID, _q: UnderstandQuery, language: str | None
    ) -> tuple[qs.Parsed, dict[str, Any], qs.Words]:
        seen.append(language)
        return qs.Parsed((), ('playa',)), {}, qs.load_words('es')

    monkeypatch.setattr(understand, '_parsed', fake)
    answer = object()
    monkeypatch.setattr(understand, '_answer', lambda *_a, **_k: answer)
    q = UnderstandQuery(q='la playa')
    assert await understand.understand(None, uuid.uuid4(), q) is answer  # type: ignore[arg-type]
    # nothing resolved: the model may read the whole sentence, its little words included
    assert await understand.model_words_in(None, uuid.uuid4(), q, 'es') == 'la playa'  # type: ignore[arg-type]
    assert seen == [None, 'es']


@pytest.mark.parametrize(
    ('sentence', 'code'),
    [
        ('Xiaomi shots of Ben', 'en'),
        ('Ana en la playa el verano pasado', 'es'),
        ('Léa au parc avec Anna', 'fr'),
        ('Berlin im Schnee', 'de'),
        ('Ben mit Hund', 'de'),
        ('Léa au parc', 'fr'),
        ('photos of Ben', 'en'),
        ('Ben mit dem Hund am Strand', 'de'),
        ('photos de mon chien au parc', 'fr'),
    ],
)
def test_the_names_of_the_library_do_not_vote_for_the_language_of_a_sentence(
    sentence: str, code: str
) -> None:
    pytest.importorskip('lingua')

    def person(name: str) -> qs.Reading:
        return qs.Reading('person', name, name.title(), 5, {'person': [name]})

    vocab = qs.Vocabulary(
        names={
            'person': {n: [person(n)] for n in ('ben', 'ana', 'lea', 'anna')},
            'place': {'berlin': [qs.Reading('place', 'l:1', 'Berlin', 5, {'place': ['l:1']})]},
        },
        cameras=[('Xiaomi', 'Mi 11')],
    )
    ctx = qs.Context(dt.date(2026, 7, 15), qs.load_words('en'))
    values = settings.LibraryValues(search_languages=('es', 'fr', 'de', 'pt', 'zh'))
    voting = qs.without_names(sentence, vocab, ctx)
    assert understand._sentence_language(values, sentence, voting) == code
