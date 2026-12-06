"""The words of a search in another language (src/services/library/search_language.py): which language,
what may be sent to a model and the English the text tower encodes. Settings, the parser, the active
labeler and the language detector are fakes; a recording translator stands in for the model."""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

import pytest

from src.domain.query_language import Detected
from src.services.library import search_language as sl
from src.services.library.settings import LibraryValues


PROJECT = uuid.uuid4()
MODEL_WORDS = {
    'Ana en la playa': 'en la playa',
    'playa': 'playa',
    'nieve': 'nieve',
    'Ana en la nieve': 'en la nieve',
    'Ana': None,
}
LANGUAGE = {
    'Ana en la playa': 'es',
    'playa': 'es',
    'nieve': 'es',
    'Ana en la nieve': 'es',
    'Ana': 'es',
    'am Strand': 'de',
    'beach': 'en',
    'long': 'es',
}


class FakeSession:
    def __init__(self) -> None:
        self.open = False

    def in_transaction(self) -> bool:
        return self.open


class FakeLabeler:
    def __init__(self, *, json_mode: bool = True, delay: float = 0.0, reply: str | None = 'beach'):
        self.base_url = 'http://vlm.invalid/v1'
        self.model = 'm'
        self.json_mode = json_mode
        self.delay = delay
        self.reply = reply
        self.sent: list[tuple[str, str]] = []
        self.open_when_called: list[bool] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.session: FakeSession | None = None
        self.gate: asyncio.Event | None = None

    async def translate_to_english(self, text: str, language_name: str) -> str | None:
        self.sent.append((text, language_name))
        if self.session is not None:
            self.open_when_called.append(self.session.in_transaction())
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.gate is not None:
                await self.gate.wait()
            if self.delay:
                await asyncio.sleep(self.delay)
            return self.reply
        finally:
            self.in_flight -= 1


class World:
    def __init__(self) -> None:
        self.session = FakeSession()
        self.values = LibraryValues(search_languages=('es', 'zh'))
        self.labeler: FakeLabeler | None = FakeLabeler()
        self.on_host = True
        self.gate_delay = 0.0
        self.understood: list[str] = []
        self.clock = 0.0

    async def run(self, words: str, language: str | None = None) -> sl.SearchText:
        return await sl.search_text(self.session, PROJECT, words, language)  # type: ignore[arg-type]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    w.labeler.session = w.session  # type: ignore[union-attr]

    @asynccontextmanager
    async def tx(session: FakeSession, _project: uuid.UUID) -> Any:
        session.open = True
        try:
            yield
        finally:
            session.open = False

    async def read_values(_session: Any, _project: uuid.UUID) -> LibraryValues:
        return w.values

    async def here() -> tuple[FakeLabeler | None, bool]:
        if w.gate_delay:
            await asyncio.sleep(w.gate_delay)
        return w.labeler, w.on_host and w.labeler is not None

    async def model_words_in(_s: Any, _p: uuid.UUID, q: Any, language: str) -> str | None:
        assert not w.session.in_transaction()
        w.understood.append(q.q)
        return MODEL_WORDS.get(q.q, q.q)

    def detect(text: str, chosen: Any) -> Detected:
        code = LANGUAGE.get(text, 'es' if text.startswith('word') else 'en')
        return Detected(code, chosen=code in set(chosen)) if code != 'en' else Detected('en', True)

    monkeypatch.setattr(sl, 'project_tx', tx)
    monkeypatch.setattr(sl.settings, 'read_values', read_values)
    monkeypatch.setattr(sl.settings, 'active_labeler_here', here)
    monkeypatch.setattr(sl.understand, 'model_words_in', model_words_in)
    monkeypatch.setattr(sl, 'query_language', detect)
    monkeypatch.setattr(sl, '_cache', sl.new_cache(lambda: w.clock))
    return w


@pytest.mark.asyncio
async def test_english_words_are_encoded_as_typed_and_nothing_else_runs(world: World) -> None:
    out = await world.run('beach')
    assert out == sl.SearchText('beach', 'beach', 'en', None)
    assert world.understood == []
    assert world.labeler.sent == []  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_a_spanish_search_sends_the_sentence_without_what_the_parser_resolved(
    world: World,
) -> None:
    out = await world.run('Ana en la playa')
    assert world.labeler.sent == [('en la playa', 'Spanish')]  # type: ignore[union-attr]
    assert (out.words, out.meaning_text, out.language) == ('Ana en la playa', 'beach', 'es')
    assert out.note is not None
    assert 'beach' in out.note
    assert 'Spanish' in out.note


@pytest.mark.asyncio
async def test_the_language_the_sentence_was_read_in_is_used_in_place_of_detecting_the_leftover(
    world: World,
) -> None:
    # "beach" alone reads as English; the sentence it was left over from was Spanish
    out = await world.run('beach', 'es')
    assert world.labeler.sent == [('beach', 'Spanish')]  # type: ignore[union-attr]
    assert (out.words, out.language) == ('beach', 'es')
    # an English sentence stays English whatever its leftover looks like
    plain = await world.run('playa', 'en')
    assert plain == sl.SearchText('playa', 'playa', 'en', None)
    assert world.labeler.sent == [('beach', 'Spanish')]  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_a_carried_language_that_is_not_chosen_is_searched_as_typed_with_its_note(
    world: World,
) -> None:
    out = await world.run('beach', 'de')
    assert world.labeler.sent == []  # type: ignore[union-attr]
    assert (out.meaning_text, out.language) == ('beach', 'en')
    assert out.note is not None


@pytest.mark.asyncio
async def test_a_carried_language_that_is_no_words_file_is_refused(world: World) -> None:
    with pytest.raises(ValueError, match='language'):
        await world.run('beach', 'xx')


@pytest.mark.asyncio
async def test_nothing_left_after_the_chips_sends_nothing(world: World) -> None:
    out = await world.run('Ana')
    assert world.labeler.sent == []  # type: ignore[union-attr]
    assert out == sl.SearchText('Ana', 'Ana', 'es', None)


@pytest.mark.asyncio
async def test_local_sends_nothing_to_a_model_elsewhere_and_hosted_text_only_sends_the_rest(
    world: World,
) -> None:
    world.on_host = False
    refused = await world.run('Ana en la playa')
    assert world.labeler.sent == []  # type: ignore[union-attr]
    assert refused.meaning_text == 'Ana en la playa'
    assert refused.note is not None
    assert 'not on this computer' in refused.note
    world.values = replace(world.values, search_translation='hosted_text_only')
    sent = await world.run('Ana en la playa')
    assert world.labeler.sent == [('en la playa', 'Spanish')]  # type: ignore[union-attr]
    assert sent.meaning_text == 'beach'


@pytest.mark.asyncio
async def test_no_model_json_mode_off_and_off_each_send_nothing_and_say_why(world: World) -> None:
    world.labeler = None
    no_model = await world.run('Ana en la playa')
    world.labeler = FakeLabeler(json_mode=False)
    not_json = await world.run('Ana en la playa')
    world.labeler = FakeLabeler()
    world.values = replace(world.values, search_translation='off')
    off = await world.run('Ana en la playa')
    assert world.labeler.sent == []
    notes = {no_model.note, not_json.note, off.note}
    assert len(notes) == 3
    assert None not in notes
    for out in (no_model, not_json, off):
        assert out.meaning_text == 'Ana en la playa'
        assert out.language == 'es'


@pytest.mark.asyncio
async def test_a_language_that_is_not_chosen_is_searched_as_typed_with_its_note(
    world: World,
) -> None:
    out = await world.run('am Strand')
    assert world.labeler.sent == []  # type: ignore[union-attr]
    assert (out.meaning_text, out.language) == ('am Strand', 'en')
    assert out.note is not None
    assert 'German' in out.note


@pytest.mark.asyncio
async def test_the_gate_runs_before_the_cache_on_every_search(world: World) -> None:
    first = await world.run('Ana en la playa')
    assert first.meaning_text == 'beach'
    world.values = replace(world.values, search_translation='off')
    off = await world.run('Ana en la playa')
    assert off.meaning_text == 'Ana en la playa'
    world.values = replace(world.values, search_translation='local')
    world.on_host = False
    away = await world.run('Ana en la playa')
    assert away.meaning_text == 'Ana en la playa'
    assert len(world.labeler.sent) == 1  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_the_same_search_twice_asks_the_model_once(world: World) -> None:
    await world.run('Ana en la playa')
    again = await world.run('Ana en la playa')
    assert again.meaning_text == 'beach'
    assert len(world.labeler.sent) == 1  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_a_gate_that_hangs_ends_within_the_deadline_with_the_failed_note(
    world: World,
) -> None:
    world.gate_delay = 5.0
    started = time.monotonic()
    out = await world.run('Ana en la playa')
    assert time.monotonic() - started < sl.TRANSLATE_TIMEOUT_S + 0.5
    assert out.meaning_text == 'Ana en la playa'
    assert out.note is not None


@pytest.mark.asyncio
async def test_a_call_that_times_out_answers_untranslated_and_the_endpoint_is_left_alone_30_s(
    world: World,
) -> None:
    world.labeler.delay = 5.0  # type: ignore[union-attr]
    started = time.monotonic()
    out = await world.run('Ana en la playa')
    assert time.monotonic() - started < sl.TRANSLATE_TIMEOUT_S + 0.5
    assert out.meaning_text == 'Ana en la playa'
    assert out.note is not None
    assert len(world.labeler.sent) == 1  # type: ignore[union-attr]
    world.clock = 29.0
    other = await world.run('Ana en la nieve')
    assert other.meaning_text == 'Ana en la nieve'
    assert len(world.labeler.sent) == 1  # type: ignore[union-attr]
    world.clock = 31.0
    world.labeler.delay = 0.0  # type: ignore[union-attr]
    again = await world.run('Ana en la nieve')
    assert len(world.labeler.sent) == 2  # type: ignore[union-attr]
    assert again.meaning_text == 'beach'


@pytest.mark.asyncio
async def test_a_reply_that_is_no_translation_is_a_failure_too(world: World) -> None:
    world.labeler.reply = None  # type: ignore[union-attr]
    out = await world.run('Ana en la playa')
    assert out.meaning_text == 'Ana en la playa'
    assert out.note is not None


@pytest.mark.asyncio
async def test_at_most_eight_translations_are_in_flight_per_process(world: World) -> None:
    labeler = world.labeler
    assert labeler is not None
    labeler.gate = asyncio.Event()
    labeler.reply = 'x'
    tasks = [asyncio.create_task(world.run(f'word{i}')) for i in range(9)]
    for _ in range(50):
        await asyncio.sleep(0)
    assert labeler.max_in_flight == sl.TRANSLATE_CONCURRENCY == 8
    labeler.gate.set()
    await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_long_words_are_cut_at_a_word_boundary_to_200_characters(world: World) -> None:
    long = ' '.join(['palabra'] * 80)
    MODEL_WORDS['long'] = long
    out = await world.run('long')
    sent = world.labeler.sent[0][0]  # type: ignore[union-attr]
    assert out.meaning_text == 'beach'
    assert len(sent) <= sl.SENT_MAX_CHARS
    assert len(sent) > sl.SENT_MAX_CHARS - len('palabra') - 1
    assert sent.split(' ') == ['palabra'] * len(sent.split(' '))


@pytest.mark.asyncio
async def test_the_translator_is_called_with_no_open_transaction(world: World) -> None:
    await world.run('Ana en la playa')
    assert world.labeler.open_when_called == [False]  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_no_log_line_holds_the_words_the_leftover_or_the_english(
    world: World, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level('DEBUG')
    world.labeler.reply = None  # type: ignore[union-attr]
    await world.run('Ana en la playa')
    world.labeler.reply = 'secret english'  # type: ignore[union-attr]
    world.clock = 100.0
    await world.run('Ana en la nieve')
    shown = capsys.readouterr()
    logged = caplog.text + shown.out + shown.err
    for secret in ('Ana', 'playa', 'nieve', 'secret english'):
        assert secret not in logged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('words', 'sent'),
    [
        ('atardecer', True),
        ('plage', True),
        ('la neige', True),
        ('person', False),
        ('kite', False),
        ('lighthouse', False),
        ('red car', False),
    ],
)
async def test_short_queries_reach_the_translator_by_the_real_detector(
    world: World, monkeypatch: pytest.MonkeyPatch, words: str, sent: bool
) -> None:
    pytest.importorskip('lingua')
    from src.domain import query_language as ql

    monkeypatch.setattr(sl, 'query_language', ql.query_language)
    world.values = replace(world.values, search_languages=('es', 'fr', 'de', 'pt', 'zh'))
    await world.run(words)
    assert bool(world.labeler.sent) is sent  # type: ignore[union-attr]
