"""The words of a search in another language: which language they are in, whether a model may translate
them, and the English the text tower encodes.

An English search, or one with no language chosen, goes through here untouched and calls no model. Any
other search first runs the understand step on its words and sends **the sentence as typed without what
the parser resolved** to the library's active vision endpoint, as text: a person, place, album, keyword,
camera or date the parser resolved never reaches a model. Words it did not resolve (an unknown nickname, a
person under a hide rule, a place no photo in view holds) are sent as typed, and so are the little words
and the words of a class or meaning, so the model translates a sentence rather than a list of words.

The call is a bounded awaited call inside the search request (one deadline for the gate and the call, one
attempt, at most :data:`TRANSLATE_CONCURRENCY` at once per process), not a job: it is shorter than the
search it serves and a job would hold the typed words in a stored result. No database session is open
across it. Translations are kept in a per-process cache as a speed hint only; the settings and the gate
run before it on every search. Nothing typed, left over or translated is logged.
"""

from __future__ import annotations

import asyncio
import time
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from cachetools import TLRUCache

from src.core.logging import get_logger
from src.db.session import project_tx
from src.domain.query_language import Detected, query_language
from src.domain.query_sentence_text import load_words, shipped_languages
from src.domain.understand_words import WORDS
from src.schemas.curation.library_understand import UnderstandQuery
from src.services.labeling.vlm_labeler_translate import TRANSLATE_TIMEOUT_S
from src.services.library import settings, understand


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.labeling.vlm_labeler import VlmLabeler

logger = get_logger(__name__)

TRANSLATE_CONCURRENCY: Final = 8
SENT_MAX_CHARS: Final = 200
CACHE_SIZE: Final = 1_024
TRANSLATION_TTL_S: Final = 600.0
FAILURE_TTL_S: Final = 30.0
ENGLISH: Final = 'en'


@dataclass(frozen=True)
class SearchText:
    """``words`` as typed, ``meaning_text`` as the text tower encodes it, the ``language`` the parser
    reads them in and the served ``note`` when they were not translated (or were)."""

    words: str
    meaning_text: str
    language: str
    note: str | None = None


class _Failed:
    """The stored sentinel of a failed translation, kept per endpoint."""


_FAILED: Final = _Failed()


def _time_to_use(_key: object, value: object, now: float) -> float:
    return now + (FAILURE_TTL_S if value is _FAILED else TRANSLATION_TTL_S)


def new_cache(
    timer: Callable[[], float] = time.monotonic,
) -> TLRUCache[tuple[object, ...], object, float]:
    """The translation cache: at most :data:`CACHE_SIZE` entries, each kept for the time its value
    sets. Touched only on the event-loop thread, with no ``await`` between a read and a store
    (cachetools classes are not thread-safe), and never from the CPU pool."""
    return TLRUCache(CACHE_SIZE, _time_to_use, timer)


_cache = new_cache()
_semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _semaphore() -> asyncio.Semaphore:
    """The limit of this loop: asyncio primitives bind to one loop, so it is made once per running loop,
    never at import."""
    loop = asyncio.get_running_loop()
    if loop not in _semaphores:
        _semaphores[loop] = asyncio.Semaphore(TRANSLATE_CONCURRENCY)
    return _semaphores[loop]


def _note(key: str, library_language: str, code: str, english: str = '') -> str:
    served = (WORDS.get(library_language) or WORDS[ENGLISH])['search_language']
    assert isinstance(served, dict)
    return str(served[key]).format(language=load_words(code).english_name, english=english)


def _cut(words: str) -> str:
    """``words`` within :data:`SENT_MAX_CHARS` characters, cut at a word boundary."""
    if len(words) <= SENT_MAX_CHARS:
        return words
    head = words[:SENT_MAX_CHARS]
    return head.rsplit(' ', 1)[0] if not words[SENT_MAX_CHARS].isspace() and ' ' in head else head


async def _gate(values: settings.LibraryValues) -> tuple[VlmLabeler | None, str | None]:
    """The labeler to ask, or the key of the note that says why none is: no model, the model cannot
    answer in JSON, it is not on this host while the setting is ``local``, or this endpoint failed a
    moment ago."""
    labeler, on_host = await settings.active_labeler_here()
    if labeler is None:
        return None, 'no_model'
    if not labeler.json_mode:
        return None, 'not_json'
    if not on_host and values.search_translation == 'local':
        return None, 'not_on_host'
    if _cache.get(('failed', *_endpoint(labeler))) is _FAILED:
        return None, 'failed'
    return labeler, None


def _endpoint(labeler: VlmLabeler) -> tuple[str, str]:
    return labeler.base_url, labeler.model


async def search_text(
    session: AsyncSession, project_id: uuid.UUID, words: str, language: str | None = None
) -> SearchText:
    """What the search of ``words`` encodes and how it is read: the settings and the language first;
    English, or nothing chosen, ends here with no model and no parser.

    ``language`` is the code the whole sentence was read in (``Understood.language``): the words left over
    after the chips are few, so the language of the sentence stands in for detecting theirs. A code that is
    not English or a shipped words file is refused."""
    async with project_tx(session, project_id):
        values = await settings.read_values(session, project_id)
    if language is None:
        found = query_language(words, values.search_languages)
    elif language == ENGLISH or language in shipped_languages():
        found = Detected(
            language, chosen=language == ENGLISH or language in values.search_languages
        )
    else:
        msg = f'language {language!r} is not a language the search reads'
        raise ValueError(msg)
    if found.code == ENGLISH:
        return SearchText(words, words, ENGLISH)
    if not found.chosen:
        return SearchText(words, words, ENGLISH, _note('not_chosen', values.language, found.code))
    return await _translated(session, project_id, values, SearchText(words, words, found.code))


async def _translated(
    session: AsyncSession,
    project_id: uuid.UUID,
    values: settings.LibraryValues,
    typed: SearchText,
) -> SearchText:
    """``typed`` with the English of what a model may read of it, or with the note that says why not.
    Order: the setting, the gate (both before the cache, on every search), the words a model may read, the
    cache, then the bounded call."""

    def untranslated(key: str) -> SearchText:
        note = _note(key, values.language, typed.language)
        return SearchText(typed.words, typed.words, typed.language, note)

    if values.search_translation == 'off':
        return untranslated('off')
    deadline = asyncio.get_running_loop().time() + TRANSLATE_TIMEOUT_S
    try:
        async with asyncio.timeout_at(deadline):
            labeler, refused = await _gate(values)
    except TimeoutError:
        return untranslated('failed')
    if labeler is None:
        return untranslated(str(refused))
    readable = await understand.model_words_in(
        session, project_id, UnderstandQuery(q=typed.words), typed.language
    )
    if readable is None:
        return typed
    leftover = _cut(readable)
    key = (
        'translation',
        project_id,
        *_endpoint(labeler),
        values.search_translation,
        typed.language,
        leftover,
    )
    english = _cache.get(key)
    if english is None:
        english = await _translate(deadline, labeler, leftover, typed.language, key)
    if not isinstance(english, str):
        return untranslated('failed')
    note = _note('translated', values.language, typed.language, english)
    return SearchText(typed.words, english, typed.language, note)


async def _translate(
    deadline: float, labeler: VlmLabeler, leftover: str, code: str, key: tuple[object, ...]
) -> str | None:
    """The English of ``leftover`` under the search's deadline; a failure is stored for the endpoint."""
    english: str | None = None
    try:
        async with asyncio.timeout_at(deadline), _semaphore():
            english = await labeler.translate_to_english(leftover, load_words(code).english_name)
    except TimeoutError:
        english = None
    if english is None:
        _cache[('failed', *_endpoint(labeler))] = _FAILED
        logger.info('search_language.translation_failed')
        return None
    _cache[key] = english
    return english
