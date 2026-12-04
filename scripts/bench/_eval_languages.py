"""The ``languages`` row of the understand gate and the translator's privacy check (lane L-ML, chapter 10).

``build_languages`` ingests the photos of the pinned XM3600 set that are present on disk (the ones the pin
flags as missing are never used) and writes ``languages_manifest.json`` (file to ``image_id``). ``row_languages``
searches the library with the first caption of a seeded sample of those photos in each of the five languages
(``GET {L}/search``, ``limit=10``, eight clients) and scores recall at 10 against RQ4's arm A figure of the
encoder, minus 0.02; English runs twice, with ``search_languages`` empty and with the five, and the two lists
are compared. ``privacy_translation`` understands and searches 30 Spanish sentences that name the kit's people
and places and checks that no request to the recording endpoint holds a typed word of a person, place, album,
keyword, camera or date chip the parser resolved (INTERFACE section 7). The captions are read here by the one rule the
research run used (the first caption of a present photo, per language); no research script is imported.
"""

from __future__ import annotations

import json
import random
import statistics
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _eval_fake_endpoint as fake
from scripts.bench._eval_api import EXIT_TOO_FEW, Bar, ingest, write_jsonl
from scripts.bench._eval_run_ch9 import UnregisteredBarError, not_measured, score
from scripts.bench._eval_stats import wilson


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

LANGUAGES: Final = ('es', 'fr', 'de', 'pt', 'zh')
SAMPLE_SEED: Final = 4
DEFAULT_SAMPLE: Final = 1000
CLIENTS: Final = 8
RECALL_TOP: Final = 10
HITS_FILE: Final = 'languages_hits.jsonl'
SEARCH: Final = '/library/search'
SETTINGS: Final = '/library/settings'
ENCODER: Final = '/library/encoder'
UNDERSTAND: Final = '/library/search/understand'
MARGIN: Final = 0.02
ENGLISH_DELTA_MAX: Final = 0.01
PRIVACY_SENTENCES: Final = 30
SOURCE: Final = 'xm3600'

ARM_A: Final[dict[str, dict[str, float]]] = {
    'pe': {'es': 0.935, 'fr': 0.973, 'de': 0.982, 'pt': 0.938, 'zh': 0.933},
    'mobileclip': {'es': 0.937, 'fr': 0.969, 'de': 0.977, 'pt': 0.932, 'zh': 0.931},
}
"""RQ4's recall at 10 of arm A on the catalogue model, per encoder and language, before the margin."""
ENGLISH_RQ4: Final = {'pe': 0.892, 'mobileclip': 0.891}


PRIVACY_BAR: Final = Bar('privacy_translation_resolved_names', 0.0, 1.0, 'upper', 1)


def language_bars() -> tuple[Bar, ...]:
    """The bars of the row, registered before any query runs: one per encoder and language, and the
    English delta. The translator's privacy bar is :data:`PRIVACY_BAR`, a bar of the ``privacy`` row."""
    bars = [
        Bar(f'languages_r10_{enc}_{lang}', round(figure - MARGIN, 4), 0.0, 'lower', 100)
        for enc, table in ARM_A.items()
        for lang, figure in table.items()
    ]
    bars.append(Bar('languages_english_unchanged', ENGLISH_DELTA_MAX, 1.0, 'upper', 1))
    return tuple(bars)


# ------------------------------------------------------------------ the library


def present_photos(pin: Mapping[str, Any], images_dir: Path) -> list[str]:
    """The photos of the pin that are fetched and on disk; the ones it flags as missing are never used."""
    flagged = set(pin.get('missing', []))
    return [
        p['image_id']
        for p in pin['photos']
        if p['image_id'] not in flagged
        and p.get('source') != 'missing'
        and (images_dir / f'{p["image_id"]}.jpg').is_file()
    ]


def build_languages(
    api: Any, pin: Mapping[str, Any], images_dir: Path, ingest_root: str, manifest_path: Path
) -> list[dict[str, str]]:
    """Ingest the present photos and write the manifest; returns the photos that failed. The manifest's
    folder is made first: the ingest takes hours, and a missing ``--work`` must not lose it."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    photos: list[dict[str, Any]] = [
        {'file': f'{image_id}.jpg', 'image_id': ''} for image_id in present_photos(pin, images_dir)
    ]
    for p in photos:
        p.pop('image_id')
    failed = ingest(api, photos, ingest_root, SOURCE)
    manifest_path.write_text(
        json.dumps({p['file']: p['image_id'] for p in photos if p.get('image_id')}),
        encoding='utf-8',
    )
    return failed


# ------------------------------------------------------------------ the queries


def read_first_captions(
    captions_zip: Path, languages: Sequence[str], photo_ids: set[str]
) -> dict[str, dict[str, str]]:
    """``{language: {photo id: first caption}}`` for English and ``languages``, present photos only."""
    out: dict[str, dict[str, str]] = {lang: {} for lang in ('en', *languages)}
    with zipfile.ZipFile(captions_zip) as archive, archive.open('captions.jsonl') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row['image/key'] not in photo_ids:
                continue
            for lang, table in out.items():
                captions = row.get(lang, {}).get('caption', [])
                if captions:
                    table[row['image/key']] = captions[0]
    return out


def sample_photos(photo_ids: Sequence[str], size: int, seed: int = SAMPLE_SEED) -> list[str]:
    """A seeded sample of the photos, in id order."""
    return sorted(random.Random(seed).sample(sorted(photo_ids), min(size, len(photo_ids))))


def recall_hits(
    api: Any, queries: Mapping[str, str], by_image: Mapping[str, str]
) -> tuple[int, list[float], dict[str, list[str]]]:
    """Recall at 10 of ``queries`` (photo id to text): hits, the seconds of each search and the ranked
    image ids of each query, with ``CLIENTS`` searches at a time."""

    def one(item: tuple[str, str]) -> tuple[str, list[str], float]:
        photo, text = item
        started = time.monotonic()
        page = api.get(SEARCH, q=text, limit=RECALL_TOP)['photos']
        return photo, [p['image_id'] for p in page], time.monotonic() - started

    with ThreadPoolExecutor(max_workers=CLIENTS) as pool:
        done = list(pool.map(one, sorted(queries.items())))
    lists = {photo: ids for photo, ids, _ in done}
    hits = sum(by_image[photo] in ids for photo, ids in lists.items())
    return hits, [seconds for _, _, seconds in done], lists


def hit_records(
    language: str, lists: Mapping[str, Sequence[str]], by_image: Mapping[str, str]
) -> list[dict[str, Any]]:
    """The per-query evidence of one recall run: the photo id as the query id, the ranked ids, hit or not."""
    return [
        {'query': photo, 'language': language, 'top': list(ids), 'hit': by_image[photo] in ids}
        for photo, ids in sorted(lists.items())
    ]


def set_search_languages(api: Any, languages: Sequence[str]) -> None:
    current = api.get(SETTINGS)
    if list(current['search_languages']) != list(languages):
        api.patch(
            SETTINGS,
            {'search_languages': list(languages), 'expected_revision': current['revision']},
        )


def _percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(share * len(ordered)), len(ordered) - 1)]


def row_languages(
    api: Any,
    bars: Mapping[str, Bar],
    manifest: Mapping[str, str],
    captions_zip: Path | None,
    sample: int = DEFAULT_SAMPLE,
    hits_path: Path | None = None,
) -> list[dict[str, Any]]:
    """The recall of each language against its bar, English with and without the languages, and the
    search times; with ``hits_path`` every query's ranked ids go to that JSONL file, so two runs compare
    query by query, and each row names it. A missing caption file is "not measured"; a library whose English recall is more than
    0.02 under RQ4's stops the row (exit 3): the library or the search floor differs, not the translation."""
    if captions_zip is None or not captions_zip.is_file():
        return [
            not_measured(
                bars,
                'languages_english_unchanged',
                'truth missing: the XM3600 captions (--languages-captions)',
            )
        ]
    encoder = str(api.get(ENCODER)['encoder'])
    by_file = {PurePosixPath(file).stem: image_id for file, image_id in manifest.items()}
    captions = read_first_captions(captions_zip, LANGUAGES, set(by_file))
    chosen = sample_photos(sorted(captions['en']), sample)
    ids = {photo: by_file[photo] for photo in chosen}
    english = {photo: captions['en'][photo] for photo in chosen if photo in captions['en']}
    set_search_languages(api, [])
    plain_hits, _, plain_lists = recall_hits(api, english, ids)
    records = hit_records('en_plain', plain_lists, ids)
    floor = ENGLISH_RQ4[encoder] - MARGIN
    if plain_hits / max(len(english), 1) < floor:
        raise SystemExit(EXIT_TOO_FEW)
    set_search_languages(api, LANGUAGES)
    rows: list[dict[str, Any]] = []
    try:
        eng_hits, eng_times, eng_lists = recall_hits(api, english, ids)
        delta = abs(eng_hits - plain_hits) / max(len(english), 1)
        rows.append(_delta_row(bars, delta, eng_lists == plain_lists, len(english), eng_times))
        records += hit_records('en', eng_lists, ids)
        for lang in LANGUAGES:
            texts = {p: captions[lang][p] for p in chosen if p in captions[lang]}
            hits, times, lists = recall_hits(api, texts, ids)
            records += hit_records(lang, lists, ids)
            row = score(bars, f'languages_r10_{encoder}_{lang}', hits, len(texts))
            row |= {
                'language': lang,
                'p50_seconds': statistics.median(times),
                'p95_seconds': _percentile(times, 0.95),
            }
            rows.append(row)
    finally:
        set_search_languages(api, LANGUAGES)
    if hits_path is not None:
        write_jsonl(hits_path, records)
        rows = [{**row, 'hits_file': str(hits_path)} for row in rows]
    return rows


def _delta_row(
    bars: Mapping[str, Bar], delta: float, same_lists: bool, n: int, times: Sequence[float]
) -> dict[str, Any]:
    name = 'languages_english_unchanged'
    if name not in bars:
        raise UnregisteredBarError(f'no bar is registered under {name!r}')
    low, high = wilson(round(delta * n), n)
    return {
        'bar': name,
        'verdict': 'pass' if delta <= bars[name].point else 'fail',
        'k': round(delta * n),
        'n': n,
        'rate': delta,
        'lower95': low,
        'upper95': high,
        'identical_lists': same_lists,
        'p50_seconds': statistics.median(times),
        'p95_seconds': _percentile(times, 0.95),
    }


# ------------------------------------------------------------------ the privacy check


NAME_KINDS: Final = frozenset({'person', 'place', 'album', 'keyword', 'camera', 'date'})
"""The chips whose typed words never reach a model: they name something of the library (a class, a meaning
and the little words are common words of the language and may)."""


def name_words(chips: Sequence[Mapping[str, Any]], little: Collection[str]) -> list[str]:
    """The folded words typed for the name chips of an ``Understood`` answer, the language's little words
    (``en``, ``el``) aside: the words no translation request may hold."""
    return [
        word
        for chip in chips
        if chip['kind'] in NAME_KINDS
        for word in fake.fold(str(chip['typed'])).split()
        if word not in little
    ]


def _holds_word(request: str, words: Collection[str]) -> bool:
    return not set(fake.fold(request).split()).isdisjoint(words)


def privacy_translation(
    bars: Mapping[str, Bar],
    sentences: Sequence[str],
    held: Mapping[str, Sequence[str]],
    run: Callable[[str], tuple[Sequence[str], Sequence[str]]],
) -> list[dict[str, Any]]:
    """Score the translator's requests. ``run(sentence)`` understands then searches one Spanish sentence and
    returns the typed words of the name chips the parser resolved (:func:`name_words`) and the user texts the
    recording endpoint received for it. A request that holds one of those words, as a whole word, fails.
    ``held`` are the people and places the library holds: with none of a kind there is nothing to look for.
    Nothing recorded, or no name resolved in any sentence, is "not measured"."""
    name = 'privacy_translation_resolved_names'
    if name not in bars:
        raise UnregisteredBarError(f'no bar is registered under {name!r}')
    empty = sorted(kind for kind, names in held.items() if not names)
    if empty:
        return [not_measured(bars, name, f'no {", ".join(empty)} to look for in the requests')]
    leaks = sent = looked_for = 0
    for sentence in sentences:
        typed, requests = run(sentence)
        sent += len(requests)
        looked_for += bool(typed)
        leaks += sum(_holds_word(r, typed) for r in requests) if typed else 0
    if sent == 0:
        return [not_measured(bars, name, 'no translation request reached the recording endpoint')]
    if looked_for == 0:
        return [not_measured(bars, name, 'the parser resolved no name in the sentences')]
    return [score(bars, name, leaks, sent) | {'requests': sent, 'resolved_names_sent': leaks}]


def spanish_sentences(people: Sequence[str], places: Sequence[str], count: int) -> list[str]:
    """``count`` Spanish sentences that each name one of the kit's people and one of its places."""
    return [
        f'{people[i % len(people)]} en {places[i % len(places)]} la playa' for i in range(count)
    ]


def recorded_user_texts(bodies: Sequence[Mapping[str, Any]]) -> list[str]:
    """The user texts of the chat requests the recording endpoint received."""
    return [
        str(m['content'])
        for body in bodies
        for m in body.get('messages', [])
        if m.get('role') == 'user'
    ]


def check_translation_requests(
    api: Any,
    bars: Mapping[str, Bar],
    recording: Path,
    people: Sequence[str],
    places: Sequence[str],
    resolved_chips: Callable[[str], Sequence[Mapping[str, Any]]],
    little: Collection[str],
) -> list[dict[str, Any]]:
    """Run :func:`privacy_translation` on the library: each sentence is understood (``resolved_chips``, its
    ``Understood.chips``) and then searched, and the requests the recording endpoint received meanwhile
    are its translations."""
    name = PRIVACY_BAR.name
    if not people or not places:
        return [
            not_measured(bars, name, 'the library holds no named person or no place to look for')
        ]

    def run(sentence: str) -> tuple[Sequence[str], Sequence[str]]:
        typed = name_words(resolved_chips(sentence), little)
        before = len(fake.read_recording(recording))
        api.get(SEARCH, q=sentence, limit=RECALL_TOP)
        sent = fake.read_recording(recording)[before:]
        return typed, recorded_user_texts([r.body for r in sent])

    set_search_languages(api, LANGUAGES)
    sentences = spanish_sentences(people, places, PRIVACY_SENTENCES)
    return privacy_translation(bars, sentences, {'person': people, 'place': places}, run)
