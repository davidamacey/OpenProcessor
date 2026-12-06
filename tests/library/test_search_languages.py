"""The search of words in another language (src/services/library/search.py): the English goes to the
text tower of the library's own space, the typed words stay the words, the notes are echoed in order, and
a meaning is named by its shipped label or by the English text. The translation itself is
``test_search_text.py``."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.schemas.curation.library_search import LibrarySearch, SearchQuery
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.library import search
from src.services.library.meanings import document
from src.services.library.search_language import SearchText


PROJECT = uuid.uuid4()
NO_SESSION: Any = None
DEFAULT = Path(__file__).resolve().parents[2] / 'examples' / 'meanings' / 'default.json'
PE = SimpleNamespace(model_key='pe_core_l14_336', model_version=1, vector_table='vec.v1_f_x')
MOBILE = SimpleNamespace(model_key='mobileclip2_s2', model_version=2, vector_table='vec.v2_f_y')


def _loaded() -> document.LoadedSet:
    body = MeaningSetBody.model_validate(json.loads(DEFAULT.read_text(encoding='utf-8')))
    return document.LoadedSet(body, 1)


class Recorder:
    def __init__(self, space: Any, text: SearchText) -> None:
        self.space = space
        self.text = text
        self.encoded: list[tuple[Any, str]] = []
        self.carried: list[str | None] = []


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    rec = Recorder(PE, SearchText('x', 'x', 'en'))

    async def frame_space() -> Any:
        return rec.space

    async def search_text(
        _s: Any, _p: uuid.UUID, words: str, language: str | None = None
    ) -> SearchText:
        rec.carried.append(language)
        return rec.text if rec.text.words == words else SearchText(words, words, 'en')

    async def encode(tower: Any, _executor: Any, text: str, _space: Any) -> Any:
        rec.encoded.append((tower, text))
        return SimpleNamespace(literal='[1]')

    async def load_set() -> document.LoadedSet:
        return _loaded()

    monkeypatch.setattr(search, 'frame_space', frame_space)
    monkeypatch.setattr(search, 'search_text', search_text)
    monkeypatch.setattr(search, 'encode_query_text', encode)
    monkeypatch.setattr(search.document, 'load_set', load_set)
    return rec


def _encoder() -> search.TextEncoder:
    return search.TextEncoder(lambda space: f'tower-of-{space.model_key}', None)


@pytest.mark.asyncio
async def test_english_words_are_encoded_as_typed(recorder: Recorder) -> None:
    prepared = await search._prepare(NO_SESSION, PROJECT, SearchQuery(q='a red car'), _encoder())
    assert recorder.encoded == [('tower-of-pe_core_l14_336', 'a red car')]
    assert (prepared.words, prepared.language, prepared.note) == ('a red car', None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize('space', [PE, MOBILE])
async def test_the_english_goes_to_the_tower_of_the_librarys_own_space(
    recorder: Recorder, space: Any
) -> None:
    recorder.space = space
    recorder.text = SearchText('Ana en la playa', 'beach', 'es', 'Searched as "beach".')
    prepared = await search._prepare(
        NO_SESSION,
        PROJECT,
        SearchQuery(q='Ana en la playa'),
        _encoder(),
    )
    assert recorder.encoded == [(f'tower-of-{space.model_key}', 'beach')]
    assert prepared.words == 'Ana en la playa'
    assert prepared.meaning_text == 'beach'
    assert (prepared.language, prepared.note) == ('es', 'Searched as "beach".')


@pytest.mark.asyncio
async def test_the_language_the_sentence_was_read_in_reaches_the_text_step(
    recorder: Recorder,
) -> None:
    await search._prepare(NO_SESSION, PROJECT, SearchQuery(q='beach', language='es'), _encoder())
    await search._prepare(NO_SESSION, PROJECT, SearchQuery(q='beach'), _encoder())
    assert recorder.carried == ['es', None]


@pytest.mark.asyncio
async def test_no_words_means_no_translation(recorder: Recorder) -> None:
    prepared = await search._prepare(NO_SESSION, PROJECT, SearchQuery(), _encoder())
    assert recorder.encoded == []
    assert prepared.words is None


def test_the_echo_is_the_words_and_then_the_note_in_brackets() -> None:
    assert search._echo('la playa', None) == 'la playa'
    assert search._echo('la playa', 'Searched as "the beach".') == (
        'la playa (Searched as "the beach".)'
    )
    assert search._echo(None, None) == ''


def _found(echo: str) -> LibrarySearch:
    return LibrarySearch(photos=[], next_cursor=None, query_echo=echo, total=0, total_capped=False)


def test_a_saved_search_note_comes_first_and_the_translation_note_follows() -> None:
    found = _found('la playa (Searched as "the beach".)')
    assert search._echoed(found, None, 'x') is found
    assert (
        search._echoed(found, 'This search is saved.', None).query_echo == 'This search is saved.'
    )
    assert search._echoed(
        found, 'This search is saved.', 'Searched as "the beach".'
    ).query_echo == ('This search is saved. Searched as "the beach".')


@pytest.mark.asyncio
async def test_a_meaning_is_named_by_its_shipped_label_or_by_the_english_text() -> None:
    loaded = _loaded()
    assert (
        await search.named_thing(NO_SESSION, PROJECT, loaded, 'día de playa', language='es')
        == 'beach_day'
    )
    assert await search.named_thing(NO_SESSION, PROJECT, loaded, 'playa', language='es') is None
    assert (
        await search.named_thing(
            NO_SESSION,
            PROJECT,
            loaded,
            'playa',
            language='es',
            english='Beach day',
        )
        == 'beach_day'
    )
    assert (
        await search.named_thing(
            NO_SESSION,
            PROJECT,
            loaded,
            'nieve',
            language='fr',
            english='snow',
        )
        == 'snow'
    )
