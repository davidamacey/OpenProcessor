"""The ``languages`` row and the translator's privacy check (scripts/bench/_eval_languages.py), against a fake
API: the sample, the counting of recall at 10, the English comparison, the registered bars, the precondition."""

from __future__ import annotations

import json
import zipfile
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import _eval_languages as el, library_eval_understand as lu
from scripts.bench._eval_api import EXIT_TOO_FEW
from scripts.bench._eval_run_ch9 import UnregisteredBarError


if TYPE_CHECKING:
    from pathlib import Path

BARS = {b.name: b for b in el.language_bars()}
PRIVACY = {el.PRIVACY_BAR.name: el.PRIVACY_BAR}


def _pin(n: int, missing: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        'missing': list(missing),
        'photos': [{'image_id': f'p{i:03d}', 'source': 'x'} for i in range(n)],
    }


def test_the_flagged_and_absent_photos_are_never_used(tmp_path: Path) -> None:
    for i in range(6):
        (tmp_path / f'p{i:03d}.jpg').write_bytes(b'x')
    pin = _pin(8, missing=('p001',))
    pin['photos'][2]['source'] = 'missing'
    assert el.present_photos(pin, tmp_path) == ['p000', 'p003', 'p004', 'p005']


def test_the_sample_is_seeded_sorted_and_bounded() -> None:
    ids = [f'p{i:03d}' for i in range(300)]
    first = el.sample_photos(ids, 50)
    assert first == el.sample_photos(list(reversed(ids)), 50)
    assert first == sorted(first)
    assert len(set(first)) == 50
    assert el.sample_photos(ids[:5], 50) == ids[:5]
    assert first != el.sample_photos(ids, 50, seed=5)


def _zip(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / 'captions.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('captions.jsonl', '\n'.join(json.dumps(r) for r in rows))
    return path


def test_the_first_caption_of_each_present_photo_per_language(tmp_path: Path) -> None:
    rows = [
        {'image/key': 'p000', 'en': {'caption': ['a b', 'c']}, 'es': {'caption': ['uno', 'dos']}},
        {'image/key': 'p999', 'en': {'caption': ['x']}, 'es': {'caption': ['y']}},
    ]
    got = el.read_first_captions(_zip(tmp_path, rows), ('es', 'fr'), {'p000'})
    assert got == {'en': {'p000': 'a b'}, 'es': {'p000': 'uno'}, 'fr': {}}


class FakeApi:
    """A search whose answers depend on the words (``answers``) and on whether the five languages are on."""

    def __init__(self, answers: dict[str, list[str]], encoder: str = 'pe') -> None:
        self.answers = answers
        self.encoder = encoder
        self.languages: list[str] = list(el.LANGUAGES)
        self.patched: list[dict[str, Any]] = []

    def get(self, path: str, **params: Any) -> Any:
        if path == el.ENCODER:
            return {'encoder': self.encoder}
        if path == el.SETTINGS:
            return {'search_languages': self.languages, 'revision': len(self.patched)}
        assert path == el.SEARCH
        assert params['limit'] == 10
        return {'photos': [{'image_id': i} for i in self.answers.get(params['q'], [])]}

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        self.patched.append(body)
        self.languages = body['search_languages']


def test_recall_is_counted_on_the_served_list() -> None:
    api = FakeApi({'q1': ['i1', 'i2'], 'q2': ['i9']})
    hits, times, lists = el.recall_hits(
        api, {'p1': 'q1', 'p2': 'q2', 'p3': 'q3'}, {'p1': 'i2', 'p2': 'i2', 'p3': 'i3'}
    )
    assert hits == 1
    assert len(times) == 3
    assert lists == {'p1': ['i1', 'i2'], 'p2': ['i9'], 'p3': []}


def test_every_bar_is_registered_with_the_row_before_it_is_scored() -> None:
    names = {b.name for b in lu.ROW_BARS['languages']}
    assert 'languages_english_unchanged' in names
    assert {f'languages_r10_{e}_{lang}' for e in el.ARM_A for lang in el.LANGUAGES} <= names
    assert el.PRIVACY_BAR.name in {b.name for b in lu.ROW_BARS['privacy']}
    assert 'languages' not in lu.STUB_ROWS
    assert BARS['languages_r10_pe_es'].point == pytest.approx(0.915)
    assert BARS['languages_r10_mobileclip_zh'].point == pytest.approx(0.911)


def _corpus(tmp_path: Path, n: int = 4) -> tuple[Path, dict[str, str], dict[str, list[str]]]:
    rows = []
    manifest = {}
    answers: dict[str, list[str]] = {}
    for i in range(n):
        pid = f'p{i:03d}'
        manifest[f'{pid}.jpg'] = f'img{i}'
        row: dict[str, Any] = {'image/key': pid, 'en': {'caption': [f'en {pid}']}}
        answers[f'en {pid}'] = [f'img{i}']
        for lang in el.LANGUAGES:
            row[lang] = {'caption': [f'{lang} {pid}']}
            answers[f'{lang} {pid}'] = [f'img{i}']
        rows.append(row)
    return _zip(tmp_path, rows), manifest, answers


def test_english_is_run_with_and_without_the_languages_and_the_lists_compared(
    tmp_path: Path,
) -> None:
    captions, manifest, answers = _corpus(tmp_path)
    api = FakeApi(answers)
    rows = el.row_languages(api, BARS, manifest, captions, sample=4)
    assert [b['search_languages'] for b in api.patched] == [[], list(el.LANGUAGES)]
    english = next(r for r in rows if r['bar'] == 'languages_english_unchanged')
    assert english['verdict'] == 'pass'
    assert english['identical_lists'] is True
    langs = {r['language']: r for r in rows if 'language' in r}
    assert set(langs) == set(el.LANGUAGES)
    assert all(r['k'] == 4 and r['n'] == 4 for r in langs.values())
    assert all('p95_seconds' in r for r in langs.values())


def test_the_hit_list_of_every_query_is_written_when_a_file_is_given(tmp_path: Path) -> None:
    captions, manifest, answers = _corpus(tmp_path)
    answers['es p001'] = ['other']
    hits = tmp_path / 'out' / 'languages_hits.jsonl'
    rows = el.row_languages(FakeApi(answers), BARS, manifest, captions, sample=4, hits_path=hits)
    lines = [json.loads(line) for line in hits.read_text().splitlines()]
    assert len(lines) == 4 * (2 + len(el.LANGUAGES))
    assert {r['language'] for r in lines} == {'en_plain', 'en', *el.LANGUAGES}
    miss = [r for r in lines if not r['hit']]
    assert miss == [{'query': 'p001', 'language': 'es', 'top': ['other'], 'hit': False}]
    assert all(r['hits_file'] == str(hits) for r in rows)


def test_a_library_whose_english_recall_is_far_under_rq4s_is_a_precondition(tmp_path: Path) -> None:
    captions, manifest, answers = _corpus(tmp_path)
    api = FakeApi({q: [] for q in answers})
    with pytest.raises(SystemExit) as stop:
        el.row_languages(api, BARS, manifest, captions, sample=4)
    assert stop.value.code == EXIT_TOO_FEW == 3


def test_a_missing_caption_file_is_not_measured(tmp_path: Path) -> None:
    rows = el.row_languages(FakeApi({}), BARS, {}, tmp_path / 'none.zip')
    assert rows[0]['verdict'] == 'not_measured'


def test_an_unregistered_bar_is_refused_before_anything_is_scored(tmp_path: Path) -> None:
    captions, manifest, answers = _corpus(tmp_path)
    without = {k: v for k, v in BARS.items() if k != 'languages_r10_pe_es'}
    with pytest.raises(UnregisteredBarError):
        el.row_languages(FakeApi(answers), without, manifest, captions, sample=4)


HELD = {'person': ['Ana Silva'], 'place': ['Lisboa']}


def test_a_request_that_holds_no_typed_word_of_a_name_chip_passes_whatever_it_says() -> None:
    # the rule is "no typed word of a name chip reaches a model"; the request is the sentence as typed
    # without the names, so it need not equal the parser's leftover words
    rows = el.privacy_translation(
        PRIVACY, ['s1', 's2'], HELD, lambda _s: (['ana'], ['playa y mar'])
    )
    assert rows[0]['verdict'] == 'pass'
    assert rows[0]['requests'] == 2


def test_a_request_that_leaks_a_persons_name_fails() -> None:
    rows = el.privacy_translation(
        PRIVACY, ['s1'], HELD, lambda _s: (['ana', 'silva'], ['Ana con la playa'])
    )
    assert rows[0]['verdict'] == 'fail'
    assert rows[0]['resolved_names_sent'] == 1


def test_a_typed_word_is_found_as_a_whole_word_only() -> None:
    rows = el.privacy_translation(
        PRIVACY, ['s1'], HELD, lambda _s: (['ana'], ['banana en la playa'])
    )
    assert rows[0]['verdict'] == 'pass'


def test_the_typed_words_of_a_name_chip_are_read_without_the_little_words() -> None:
    chips = [
        {'kind': 'place', 'typed': 'en Lisboa'},
        {'kind': 'person', 'typed': 'Ana Silva'},
        {'kind': 'class', 'typed': 'un gato'},
        {'kind': 'date', 'typed': 'el verano pasado'},
    ]
    assert el.name_words(chips, {'en', 'el', 'un'}) == [
        'lisboa',
        'ana',
        'silva',
        'verano',
        'pasado',
    ]


def test_no_request_recorded_or_nothing_resolved_or_nothing_held_is_not_measured() -> None:
    assert (
        el.privacy_translation(PRIVACY, ['s1'], HELD, lambda _s: (['ana'], []))[0]['verdict']
        == 'not_measured'
    )
    assert (
        el.privacy_translation(PRIVACY, ['s1'], HELD, lambda _s: ([], ['playa']))[0]['verdict']
        == 'not_measured'
    )
    assert (
        el.privacy_translation(
            PRIVACY, ['s1'], {'person': [], 'place': ['x']}, lambda _s: (['x'], ['y'])
        )[0]['verdict']
        == 'not_measured'
    )


def test_the_sentences_name_a_person_and_a_place_each() -> None:
    sentences = el.spanish_sentences(['Ana', 'Ben'], ['Lisboa'], 4)
    assert len(sentences) == 4
    assert all(('Ana' in s or 'Ben' in s) and 'Lisboa' in s for s in sentences)


def test_the_user_texts_of_a_recording_are_read_from_its_messages() -> None:
    bodies = [
        {'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'playa'}]}
    ]
    assert el.recorded_user_texts(bodies) == ['playa']


def test_the_manifest_dir_exists_before_the_slow_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = tmp_path / 'images'
    images.mkdir()
    (images / 'p000.jpg').write_bytes(b'x')
    manifest = tmp_path / 'not' / 'yet' / 'languages_manifest.json'
    seen: list[bool] = []

    def fake_ingest(_api: Any, photos: list[dict[str, Any]], _root: str, _source: str) -> list[Any]:
        seen.append(manifest.parent.is_dir())
        photos[0]['image_id'] = 'img-0'
        return []

    monkeypatch.setattr(el, 'ingest', fake_ingest)
    assert el.build_languages(None, _pin(1), images, str(images), manifest) == []
    assert seen == [True], 'the work dir must exist before the ingest, not after it'
    assert json.loads(manifest.read_text()) == {'p000.jpg': 'img-0'}
