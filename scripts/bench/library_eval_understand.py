#!/usr/bin/env python3
"""Chapter 10 evaluation of the understood sentence, questions, look-up and privacy (lane EK10).

Every gate row of chapter 10 through the product's own routes, on a public test library (chapter 8's memories
library plus geotagged Commons photos, written by ``_eval_understand_data``), ingested once per encoder (one
``--project`` per encoder; the rows repeat for each).

    # once: the library, offline (no API). Exit 3 when RQ1's vocabulary and the library disagree.
    python -I scripts/bench/library_eval_understand.py --prepare --work <dir> --commons <commons_faces dir> \\
        --utility <utility_photos dir> --fill <coco val2017 images> --fill-annotations <instances_val2017.json> \\
        --geotagged <folder of Commons geotagged JPEGs> [--geotagged <folder> ...] [--series 45] [--seed 0] \\
        [--events-root <folder of the Commons event photos>]  # plants held-half event groups for the event meanings the sentences name

    # once per project: ingest, group, name the people, make the albums and keywords (the routes)
    .venv/bin/python scripts/bench/library_eval_understand.py --build --project <slug> --work <dir> \\
        --ingest-root <path of --work seen by the API> [--api http://localhost:4603] [--utility <utility_photos dir>]

    # the rows of the gate (section 5 of the chapter file)
    .venv/bin/python scripts/bench/library_eval_understand.py --project <slug> --work <dir> \\
        --row sentences|grounding|questions|privacy|lookup|recall|keep_out_union|pets|all
    # rows languages, event_meanings and keep_out_union are chosen by name only (below)

    # row event_meanings (RQ7's adopted event cuts replayed on the product), one library and one --work per encoder;
    # it has its own project and is chosen by name only: --row all never runs it. Row languages is the same
    # (the XM3600 library of --build-languages; it needs only languages_manifest.json in --work)
    .venv/bin/python scripts/bench/library_eval_understand.py --build-event-groups --project <slug> --work <dir> \\
        --events-root <folder of the Commons event photos> --events-groups <groups.json> --events-truth <event_truth.json> \\
        --ingest-root <path of --work seen by the API>
    .venv/bin/python scripts/bench/library_eval_understand.py --row event_meanings --project <slug> --work <dir>

    # row keep_out_union (the extra ordinary photos the meanings keep out of created outputs, over one baseline):
    # reads the database as the application role, so run it where OP_DB_* and its secrets resolve. The judged
    # utility truth is <work>/utility_truth.json (--build writes it when given --utility) or --keep-out-truth; write
    # the baseline ONCE per lane, before the first step that adds or lowers a keep-out, then score every step
    .venv/bin/python scripts/bench/library_eval_understand.py --keep-out-write-baseline --project <slug> --work <dir>
    .venv/bin/python scripts/bench/library_eval_understand.py --row keep_out_union --project <slug> --work <dir>

    # the sheet for the owner's walk (20 lines)
    python -I scripts/bench/library_eval_understand.py --walk-sheet --out <file.csv>

Every bar is in ``ROW_BARS``, written before anything is scored (``--bars`` prints them). A run first checks
the vocabulary RQ1's sets were written against (exit 3 on a mismatch) and reads the sets' expected date spans at
the day the stack serves (the product has no way to pin "now"; ``_eval_understand_day``). Exit codes: 0 pass, 1 below a bar, 3 precondition missing or sets and library disagree, 8 truth missing
or a recorder that cannot be trusted.

Chips are compared by kind and value (RQ1's ids are not the library's): a place by its key (the product may
resolve a typed name through an alias, so the label differs from the typed name), a person, album or meaning
by its served label, a date by its span, a camera make by the make, a camera model by the brief's prefix rule, a
keyword and a class by name; a ``rule`` chip is one unit (its match and its leaves). Order is ignored. The
fully-right bar counts the chip the product serves first; a sentence that is right only after one ``pick`` of an
alternative is counted beside it (``right_after_one_pick``), because RQ1's expected parse follows the kind order and
the product follows the photo count.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import secrets
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    _eval_event_meanings as events,
    _eval_fake_endpoint as fake,
    _eval_keep_out as keep_out,
    _eval_languages as languages,
    _eval_understand_data as data,
    _eval_understand_day as day_pin,
    _eval_understand_events as event_plants,
    _eval_understand_lookup as lookups,
    _eval_wire_ch9 as wire,
    identity_references as refs,
    library_eval_utility as utility_eval,
)
from scripts.bench._eval_api import (
    EXIT_PRECONDITION,
    EXIT_TOO_FEW,
    Bar,
    HttpApi,
    exit_code,
    group_people,
    ingest,
    paged,
    post_when_free,
    report_ingest_failures,
    wait_job,
    write_jsonl,
)
from scripts.bench._eval_fake_endpoint import fold
from scripts.bench._eval_run_ch9 import UnregisteredBarError, not_measured, score
from scripts.bench._eval_stats import wilson
from scripts.lib import api_auth


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from scripts.bench._eval_api import Api

UNDERSTAND = '/library/search/understand'
ASK = '/library/search/ask'
LOOKUP = '/library/photos/{image_id}/lookup'
SETTINGS = '/library/settings'
EVENTS = '/library/events'
MEMORIES_BUILD = '/library/memories/build'
MEANINGS_BUILD = '/library/meanings/build'

ROWS = (
    'sentences',
    'grounding',
    'questions',
    'privacy',
    'lookup',
    'recall',
    'languages',
    'event_meanings',
    'keep_out_union',
    'pets',
)
OWN_PROJECT_ROWS = frozenset({'event_meanings', 'keep_out_union', 'languages'})
"""Rows that read no ``understand_manifest.json``, run no precondition check of the understanding library and are
chosen by name only: ``event_meanings`` and the XM3600 ``languages`` have a library of their own, and
``keep_out_union`` reads the library of a judged utility truth and one baseline file per project."""
STUB_ROWS = {
    'pets': 'L-PET supplies its pet set and truth',
}
SENTENCES_FLOOR = 100
"""The sample the sentence bars are written for: the 100 held-out sentences. A library that can serve fewer
leaves the two bars not measurable; the floor is part of the bar and is never lowered."""
DEFAULT_API = 'http://localhost:4603'
JOB_TIMEOUT_SECONDS = 3600.0
ASK_TIMEOUT_SECONDS = 120.0
HTTP_NOT_FOUND = 404
NOT_BUILT_QUESTIONS = 'not built: L-Q2 (POST /library/search/ask answers 404)'
ASK_POLL_SECONDS = 0.5
SETTINGS_SETTLE_SECONDS = 2.0
"""Another process shows a change of the library settings within about a second (``settings.read_values``: the
revision counter is read at most once a second), so a question asked at once after the change may meet the old value."""
LOOKUP_TIMING_RUNS = 20
LOOKUP_P95_MAX_SECONDS = 10.0
PRIVACY_QUESTIONS = 30
PRIVACY_LOOKUPS = 10
PRIVACY_NOTES = 3
SEARCH_PAGE = 100
RECALL_TOP = 10
RECALL_HITS_FILE = 'recall_hits.jsonl'
WALK_LINES = 20
WALK_COLUMNS = ('line', 'my_sentence', 'chips_shown', 'found_what_i_meant_yes_or_no', 'note')
CONTROL_QUESTION = 'xyzzy plugh quux'

ROW_BARS: dict[str, tuple[Bar, ...]] = {
    'sentences': (
        Bar('sentences_fully_right', 0.90, 0.0, 'lower', SENTENCES_FLOOR),
        Bar('sentences_silent_drops', 0.0, 1.0, 'upper', SENTENCES_FLOOR),
        Bar('sentences_drop_gives_words_back', 0.0, 1.0, 'upper', 50),
    ),
    'grounding': (Bar('grounding_photos_outside_the_filter', 0.0, 1.0, 'upper', 100),),
    'questions': (
        Bar('questions_right', 0.85, 0.0, 'lower', 100),
        Bar('questions_ungrounded_filters', 0.0, 1.0, 'upper', 1),
        Bar('questions_off_answers_off_and_calls_nothing', 0.0, 1.0, 'upper', 1),
    ),
    'privacy': (
        Bar('privacy_private_text_in_requests', 0.0, 1.0, 'upper', 1),
        Bar('privacy_lookup_requests_without_exactly_one_picture', 0.0, 1.0, 'upper', 1),
        Bar('privacy_question_requests_with_a_picture', 0.0, 1.0, 'upper', 1),
        languages.PRIVACY_BAR,
    ),
    'languages': languages.language_bars(),
    'event_meanings': events.event_meaning_bars(),
    'keep_out_union': keep_out.keep_out_bars(),
}


# ------------------------------------------------------------------ comparing a parse with the expected one

Key = tuple[Any, ...]


@dataclass
class Matcher:
    """What comparing needs beyond the chips: the library's names of ids, and a camera model's make."""

    person: dict[str, str] = field(default_factory=dict)
    album: dict[str, str] = field(default_factory=dict)
    make_of: dict[str, str] = field(default_factory=dict)  # folded model -> folded make


def _leaf_key(field_name: str, value: Any, names: Matcher) -> Key:
    if field_name == 'class_name':
        return ('class', fold(value))
    if field_name == 'keyword':
        return ('keyword', fold(str(value).rsplit('/', 1)[-1]))
    if field_name in ('person', 'person_any'):
        return ('person', fold(names.person.get(value, value)))
    if field_name == 'album':
        return ('album', fold(names.album.get(value, value)))
    if field_name == 'place':
        return ('place', value)
    return (field_name, json.dumps(value, sort_keys=True))


def rule_key(rule: Mapping[str, Any], names: Matcher) -> Key:
    """A rule as one unit: its match and the multiset of its leaves (groups flattened)."""
    leaves: list[Key] = []

    def walk(group: Mapping[str, Any]) -> None:
        for item in group['rules']:
            if 'group' in item:
                walk(item['group'])
            elif item['field'] == 'camera_model':
                leaves.append(('camera_model', tuple(sorted(fold(m) for m in item['value']))))
            else:
                values = item['value'] if isinstance(item['value'], list) else [item['value']]
                leaves.extend(_leaf_key(item['field'], v, names) for v in values)

    walk(rule)
    return ('rule', rule['match'], tuple(sorted(leaves, key=repr)))


def served_keys(understood: Mapping[str, Any], names: Matcher) -> list[Key]:
    """The chips an ``Understood`` answer shows, as comparable keys (``person_any`` chips become one key)."""
    keys: list[Key] = []
    members: list[str] = []
    for chip in understood['chips']:
        kind, f = chip['kind'], chip['filter']
        if kind == 'date':
            keys.append(
                ('date', f'{(f.get("taken_from") or "")[:10]}..{(f.get("taken_to") or "")[:10]}')
            )
        elif kind == 'person' and f.get('person_any'):
            # one chip holds every person of the "or" (its label joins their names): read them by id
            members.extend(fold(names.person.get(v, v)) for v in f['person_any'])
        elif kind == 'place':
            keys.append((kind, data.served_place_key(chip)))
        elif kind in ('person', 'album', 'meaning'):
            keys.append((kind, fold(chip['label'])))
        elif kind == 'keyword':
            keys.append(('keyword', fold(f['keyword'][0].rsplit('/', 1)[-1])))
        elif kind == 'class':
            keys.append(('class', fold(f['class_name'][0])))
        elif kind == 'camera' and chip['chip_id'].startswith('camera-make:'):
            keys.append(('camera_make', fold(chip['chip_id'].split(':', 1)[1])))
        elif kind == 'camera':
            keys.append(('camera_model', tuple(sorted(fold(m) for m in f['camera_model'] or []))))
        elif kind == 'rule':
            keys.append(rule_key(json.loads(f['rule']), names))
        elif kind == 'favourite':
            keys.append(('favourite', True))
        elif kind == 'text':
            keys.append(('text', fold(f['text'].strip('"'))))
        else:
            keys.append((kind, chip['chip_id']))
    if members:
        keys.append(('person_any', frozenset(members)))
    return keys


def expected_key(kind: str, value: Any, vocab: Mapping[str, Any]) -> Key:
    """One expected chip of RQ1's sets as a key (ids turned into names through the snapshot)."""
    people = {p['id']: p['name'] for p in vocab['people']}
    if kind == 'person':
        return ('person', fold(people[value]))
    if kind == 'person_any':
        return ('person_any', frozenset(fold(people[v]) for v in value))
    if kind == 'place':
        return ('place', value)
    if kind == 'album':
        return ('album', fold(next(a['title'] for a in vocab['albums'] if a['id'] == value)))
    if kind == 'meaning':
        return ('meaning', fold(next(m['label'] for m in vocab['meanings'] if m['name'] == value)))
    if kind == 'rule':
        parts = sorted((expected_key(k, v, vocab) for k, v in value['parts']), key=repr)
        return ('rule', value['match'], tuple(parts))
    if kind == 'favourite':
        return ('favourite', bool(value))
    return (kind, fold(value) if kind != 'date' else value)


def _key_equal(want: Key, got: Key, m: Matcher) -> bool:
    if want[0] == 'rule' and got[0] == 'rule':
        return want[1] == got[1] and _multiset_equal(list(want[2]), list(got[2]), m)
    if want[0] == 'camera_model' and got[0] == 'camera_model' and isinstance(got[1], tuple):
        return bool(got[1]) and all(
            data.camera_model_matches(want[1], m.make_of.get(model, ''), model) for model in got[1]
        )
    if want[0] == 'camera_make' and got[0] == 'camera_model' and isinstance(got[1], tuple):
        return bool(got[1]) and all(m.make_of.get(model) == want[1] for model in got[1])
    return want == got


def _multiset_equal(want: list[Key], got: list[Key], m: Matcher) -> bool:
    left = list(got)
    for w in want:
        index = next((i for i, g in enumerate(left) if _key_equal(w, g, m)), None)
        if index is None:
            return False
        left.pop(index)
    return not left


def consumed_words(expected: Sequence[Mapping[str, Any]]) -> set[str]:
    """The words the expected parse lets a chip consume: ``or`` (an any-of, a rule), ``not`` and ``without``."""
    kinds = Counter(c['kind'] for c in expected)
    out: set[str] = set()
    if (
        kinds['person_any']
        or kinds['rule']
        or kinds['place'] > 1
        or kinds['camera_make'] + kinds['camera_model'] > 1
    ):
        out.add('or')
    if any(c['kind'] == 'rule' and c['value']['match'] == 'none' for c in expected):
        out |= {'not', 'without'}
    return out


def same_parse(
    expected: Mapping[str, Any],
    understood: Mapping[str, Any],
    vocab: Mapping[str, Any],
    names: Matcher,
) -> bool:
    """Whether the answer shows the expected chips (any order) and the expected leftover words (any order).
    An expected parse with no ``words`` (RQ2's questions, whose truth lists chips only) compares the chips."""
    want = [expected_key(c['kind'], c['value'], vocab) for c in expected['chips']]
    if not _multiset_equal(want, served_keys(understood, names), names):
        return False
    if 'words' not in expected:
        return True
    return sorted(fold(' '.join(expected['words'])).split()) == sorted(
        fold(understood['words'] or '').split()
    )


def silent_drop(
    text: str, expected: Mapping[str, Any], understood: Mapping[str, Any], little: set[str]
) -> bool:
    """Whether a word of the sentence is in no chip and not in the words (little words and the words a chip
    consumes aside)."""
    covered = Counter(
        fold(
            ' '.join([*(c['typed'] for c in understood['chips']), understood['words'] or ''])
        ).split()
    )
    skip = little | consumed_words(expected['chips']) | {'s'}
    return any(covered[w] < n for w, n in Counter(fold(text).split()).items() if w not in skip)


def drop_failures(
    api: Api, text: str, understood: Mapping[str, Any], little: set[str]
) -> list[str]:
    """Chips whose removal does not give their words back: the chip is still there, or a word of it is lost."""
    failed = []
    for chip in understood['chips']:
        again = fetch_understood(api, text, drop=[chip['chip_id']])
        need = Counter(w for w in fold(chip['typed']).split() if w not in little and w != 's')
        have = Counter(fold(again['words'] or '').split())
        if any(c['chip_id'] == chip['chip_id'] for c in again['chips']) or any(
            have[w] < n for w, n in need.items()
        ):
            failed.append(chip['chip_id'])
    return failed


# ------------------------------------------------------------------ the routes


def _params(**terms: Any) -> dict[str, Any]:
    return {k: v for k, v in terms.items() if v not in (None, [], '')}


def fetch_understood(
    api: Api, text: str, drop: Sequence[str] = (), pick: Sequence[str] = ()
) -> dict[str, Any]:
    return dict(api.get(UNDERSTAND, **_params(q=text, drop=list(drop), pick=list(pick))))


def filter_terms(understood: Mapping[str, Any]) -> dict[str, Any]:
    """The served filter as query terms of the search and the timeline (default visibility left out)."""
    terms = _params(**understood['filter'])
    if terms.get('visibility') == 'default':
        del terms['visibility']
    return terms


def search_of(understood: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """The filter and the words the frontend searches an understood sentence with: the served ``filter`` of
    the applied chips and the served ``query`` (not ``words``, the parse's leftover)."""
    return filter_terms(understood), understood['query']


def set_questions(api: Any, value: str) -> None:
    current = api.get(SETTINGS)
    if current['questions'] != value:
        api.patch(SETTINGS, {'questions': value, 'expected_revision': current['revision']})
        time.sleep(SETTINGS_SETTLE_SECONDS)


def await_answer(api: Api, path: str, timeout: float = ASK_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Poll a typed answer until its state is not ``running``; a job that outlives ``timeout`` raises."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        answer = dict(api.get(path))
        if answer['state'] != 'running':
            return answer
        time.sleep(ASK_POLL_SECONDS)
    raise TimeoutError(f'{path} still running after {timeout:.0f} s')


def ask(api: Any, question: str) -> tuple[dict[str, Any], float]:
    """Ask a question; the typed answer and the seconds from the POST to a terminal state."""
    started = time.monotonic()
    ref = api.post(ASK, {'question': question})
    if 'state' in ref and ref['state'] != 'running':
        return dict(ref), time.monotonic() - started
    return await_answer(api, f'{ASK}/{ref["id"]}'), time.monotonic() - started


def questions_built(api: Any) -> bool:
    """False when the ask route answers 404: the questions feature is not built, so no question exists to send."""
    try:
        api.post(ASK, {'question': CONTROL_QUESTION})
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == HTTP_NOT_FOUND:
            return False
        raise
    return True


def lookup(api: Any, image_id: str) -> tuple[dict[str, Any], float]:
    path = LOOKUP.format(image_id=image_id)
    started = time.monotonic()
    ref = api.post(path, {})
    answer = await_answer(api, f'{path}/{ref["id"]}')
    return answer, time.monotonic() - started


def percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(share * len(ordered)), len(ordered) - 1)]


# ------------------------------------------------------------------ the run


@dataclass
class Ctx:
    api: Any
    project: str
    work: Path
    sets: data.Sets
    manifest: dict[str, Any]
    recording: Path | None = None
    questions_expected: Path | None = None
    lookup_verdicts: list[Path] = field(default_factory=list)
    lookup_settled: Path | None = None
    lookup_rate: tuple[float, int] | None = None
    captions: Path | None = None
    keep_out_truth: Path | None = None
    languages_captions: Path | None = None
    languages_sample: int = languages.DEFAULT_SAMPLE
    names: Matcher = field(default_factory=Matcher)
    day: dict[str, Any] = field(default_factory=dict)
    not_in_library: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    extra_held: dict[str, int] = field(default_factory=dict)

    @property
    def vocab(self) -> dict[str, Any]:
        return self.sets.vocabulary


def mismatch(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    raise SystemExit(EXIT_TOO_FEW)


def check_preconditions(ctx: Ctx) -> None:
    """What the library holds against what the sets need (a sentence needing an entry the library lacks is left
    out of the bar and listed, not refused), and the day of the stack."""
    held = data.live_held(ctx.api, ctx.vocab)
    ctx.not_in_library = data.rows_not_in_library(ctx.vocab, held, ctx.sets.sentences)
    ctx.extra_held = {
        k: len(v)
        for k, v in data.compare_vocabulary(ctx.vocab, held, ctx.sets)['extra_in_text'].items()
    }
    pin_day(ctx)
    ctx.names.make_of = {fold(c['model']): fold(c['make']) for c in ctx.vocab['cameras']}
    ctx.names.person = {
        p['person_id']: p['name'] for p in paged(ctx.api, '/library/people', 'people', named=True)
    }
    ctx.names.album = {
        a['album_id']: a['title'] for a in paged(ctx.api, '/library/albums', 'albums')
    }


def pin_day(ctx: Ctx) -> None:
    """Read the sentences' expected date spans at the day the stack serves (the product has no way to pin "now").
    The questions carry no expected chips here (their parses are L-Q2's own file), so they are left as they are."""
    day = day_pin.stack_day(fetch_understood(ctx.api, 'yesterday')['chips'])
    if day is None:
        mismatch("the stack served no date for 'yesterday': the day of the library cannot be read")
    sentences, moved = day_pin.rebase_rows(ctx.sets.sentences, ctx.vocab, day)
    ctx.sets = replace(ctx.sets, sentences=sentences)
    ctx.day = {
        'library_day': ctx.vocab['library_day'],
        'stack_day': day.isoformat(),
        **moved,
    }


def row_sentences(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    little = set(ctx.vocab['little_words'])
    right = silent = picked = 0
    back_failed = chips_tested = 0
    wrong: list[str] = []
    kept = [r for r in ctx.sets.sentences if r['id'] not in ctx.not_in_library]
    for row in kept:
        got = fetch_understood(ctx.api, row['text'])
        if same_parse(row, got, ctx.vocab, ctx.names):
            right += 1
        else:
            wrong.append(row['id'])
            picked += any(
                same_parse(
                    row,
                    fetch_understood(ctx.api, row['text'], pick=[a['chip_id']]),
                    ctx.vocab,
                    ctx.names,
                )
                for chip in got['chips']
                for a in chip['alternatives']
            )
        silent += silent_drop(row['text'], row, got, little)
        chips_tested += len(got['chips'])
        back_failed += len(drop_failures(ctx.api, row['text'], got, little))
    n = len(kept)
    low, high = wilson(right, n)
    info = {
        'sentences_in_the_sets': len(ctx.sets.sentences),
        'servable': n,
        'not_in_library': ctx.not_in_library,
        'servable_subset_rate': right / n if n else None,
        'fully_right_if_those_count_as_wrong': right / len(ctx.sets.sentences),
        'library_names_that_are_words_of_the_texts': ctx.extra_held,
        'right_after_one_pick': picked,
        'wrong': wrong[:30],
    }
    words_back = score(bars, 'sentences_drop_gives_words_back', back_failed, chips_tested)
    if n < SENTENCES_FLOOR:
        reason = f'not measurable: {n} of {SENTENCES_FLOOR} servable'
        return [
            {**not_measured(bars, 'sentences_fully_right', reason), **info},
            {**not_measured(bars, 'sentences_silent_drops', reason), 'silent_drops': silent},
            words_back,
        ]
    return [
        score(bars, 'sentences_fully_right', right, n, wilson95=[low, high], **info),
        score(bars, 'sentences_silent_drops', silent, n),
        words_back,
    ]


def row_grounding(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Every photo of the first page of the search is in the timeline of the same filter."""
    walked: dict[str, set[str]] = {}
    outside = checked = 0
    for row in (*ctx.sets.sentences, *ctx.sets.questions):
        got = fetch_understood(ctx.api, row['text'])
        terms, words = search_of(got)
        if not terms and not words:
            continue
        page = ctx.api.get(wire.SEARCH, **_params(**terms, q=words, limit=SEARCH_PAGE))['photos']
        key = json.dumps(terms, sort_keys=True)
        if key not in walked:
            walked[key] = set(wire.filtered_ids(ctx.api, terms))
        outside += sum(1 for p in page if p['image_id'] not in walked[key])
        checked += 1
    return [
        score(
            bars,
            'grounding_photos_outside_the_filter',
            outside,
            checked,
            filters_walked=len(walked),
        )
    ]


def ungrounded(answer: Mapping[str, Any], question: str, favourite_words: Sequence[str]) -> int:
    """Model chips whose text term is not in the question, or a favourite with no favourite word in it."""
    folded = f' {fold(question)} '
    bad = 0
    for chip in (answer.get('understood') or {}).get('chips', []):
        if chip['source'] != 'model':
            continue
        text = chip['filter'].get('text')
        if text and f' {fold(text)} ' not in folded:
            bad += 1
        if chip['filter'].get('favourite') and not any(
            f' {fold(w)} ' in folded for w in favourite_words
        ):
            bad += 1
    return bad


def question_truth_at_the_stack_day(ctx: Ctx, expected: Path) -> dict[str, dict[str, Any]]:
    """RQ2's expected parses with each date span read at the day the stack serves, as the sentences are (``pin_day``):
    a "last month" in a question names another span on another day."""
    texts = {q['id']: q['text'] for q in ctx.sets.questions}
    rows = [{**r, 'text': texts[r['id']]} for r in data.read_jsonl(expected) if r['id'] in texts]
    day = dt.date.fromisoformat(ctx.day['stack_day'])
    rebased, _ = day_pin.rebase_rows(rows, ctx.vocab, day)
    return {r['id']: r for r in rebased}


def row_questions(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    if ctx.questions_expected is None or not ctx.questions_expected.is_file():
        return [
            not_measured(
                bars,
                'questions_right',
                "truth missing: RQ2's questions_expected_heldout.jsonl (--questions-expected)",
            )
        ]
    truth = question_truth_at_the_stack_day(ctx, ctx.questions_expected)
    favourite = ['favourite', 'starred', 'loved']
    right = refused = failed = bad = 0
    seconds: list[float] = []
    set_questions(ctx.api, 'local')
    try:
        for row in ctx.sets.questions:
            answer, took = ask(ctx.api, row['text'])
            seconds.append(took)
            refused += answer['state'] == 'refused'
            failed += answer['state'] == 'failed'
            bad += ungrounded(answer, row['text'], favourite)
            if answer['state'] == 'done' and row['id'] in truth:
                right += same_parse(truth[row['id']], answer['understood'], ctx.vocab, ctx.names)
        recording = ctx.recording
        before = None if recording is None else len(fake.read_recording(recording))
        set_questions(ctx.api, 'off')
        off, _ = ask(ctx.api, ctx.sets.questions[0]['text'])
        calls = (
            None
            if recording is None or before is None
            else len(fake.read_recording(recording)) - before
        )
    finally:
        set_questions(ctx.api, 'off')
    n = len(ctx.sets.questions)
    off_bad = int(off['state'] != 'off') + int(bool(calls))
    return [
        score(
            bars,
            'questions_right',
            right,
            n,
            refused=refused,
            failed=failed,
            seconds_p50=statistics.median(seconds),
            seconds_p95=percentile(seconds, 0.95),
        ),
        score(bars, 'questions_ungrounded_filters', bad, n),
        score(
            bars,
            'questions_off_answers_off_and_calls_nothing',
            off_bad,
            1,
            calls_seen='not checked' if calls is None else calls,
        ),
    ]


def calendar_texts(work: Path) -> list[str]:
    ics = work / 'calendar.ics'
    if not ics.is_file():
        return []
    return [
        line.split(':', 1)[1].strip()
        for line in ics.read_text().splitlines()
        if line.startswith('SUMMARY:')
    ]


def plant_notes(api: Any, count: int) -> list[str]:
    """A canary note on the first events; the markers (chapter 8's canary pattern)."""
    markers = []
    for event in list(paged(api, EVENTS, 'events'))[:count]:
        detail = api.get(f'{EVENTS}/{event["event_id"]}')
        marker = f'canary{secrets.token_hex(7)}'
        api.patch(
            f'{EVENTS}/{event["event_id"]}',
            {'note': marker, 'expected_revision': detail['revision']},
        )
        markers.append(marker)
    return markers


def row_privacy(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Look-ups and questions through the recording endpoint (the project's active endpoint, locality compose):
    no name, place, album title, note or calendar text in any request; one picture in a look-up, none in a question.
    A recording that is missing or damaged, or one that holds no request, is "not measured", never a pass."""
    if ctx.recording is None:
        return [
            not_measured(
                bars,
                'privacy_private_text_in_requests',
                'no --recording: start the fake endpoint and activate it',
            )
        ]
    held = ctx.manifest['held']
    needles = {
        'person': [p['name'] for p in paged(ctx.api, '/library/people', 'people', named=True)],
        'place': [n for _, n in held['places']],
        'album': [a['title'] for a in ctx.manifest['albums']],
        'note': plant_notes(ctx.api, PRIVACY_NOTES),
        'calendar': calendar_texts(ctx.work),
    }
    try:
        slices, answers = _privacy_actions(ctx)
    except fake.RecordingError as exc:
        return [
            not_measured(
                bars, 'privacy_private_text_in_requests', f'recorder cannot be trusted: {exc}'
            )
        ]
    return [
        *score_privacy(bars, needles, slices, answers),
        *_privacy_translation(ctx, bars),
    ]


def score_privacy(
    bars: Mapping[str, Bar],
    needles: dict[str, list[str]],
    slices: Mapping[str, list[fake.Recorded]],
    answers: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Scan the recorded requests for the needles. An empty needle list proves nothing, and a part
    that recorded fewer requests than were sent means some never reached the endpoint: both are
    "not measured", never a pass. ``answers`` are the question answers: a question a model did not read
    (``model_label`` null) sends no request, so only the ones a model read are expected at the endpoint,
    and a question that did not finish is "not measured" (without ``answers`` every question is expected)."""
    empty = sorted(kind for kind, names in needles.items() if not names)
    if empty:
        return [
            not_measured(
                bars,
                'privacy_private_text_in_requests',
                f'no {", ".join(empty)} to look for in the requests: the library holds none',
            )
        ]
    asked = 'questions' in slices
    questions = slices['questions'] if asked else []
    # What the control request holds beyond the question typed in it is the fixed prompt: a needle
    # found there is a word of that prompt (a person called "Will"), not private text.
    typed = fold(CONTROL_QUESTION)
    control = (
        [fake.body_text(r.body).replace(typed, ' ') for r in slices['control']] if asked else []
    )
    unfinished = sum(1 for a in answers or () if a.get('state') != 'done')
    if asked and unfinished:
        return [
            not_measured(
                bars,
                'privacy_private_text_in_requests',
                f'{unfinished} of {len(answers or ())} questions did not finish',
            )
        ]
    sent = (
        PRIVACY_QUESTIONS
        if answers is None
        else sum(1 for a in answers if a.get('model_label') is not None)
    )
    innocent = {
        kind: {
            n for n in names if any(fold(n) and f' {fold(n)} ' in f' {text} ' for text in control)
        }
        for kind, names in needles.items()
    }
    needles = {k: [n for n in v if n not in innocent[k]] for k, v in needles.items()}
    bodies = [r.body for r in (*questions, *slices['lookups'])]
    leaks = sum(1 for b in bodies if fake.find_needles(b, needles))
    wrong_lookup = sum(
        1
        for r in slices['lookups']
        if len(fake.image_urls(r.body)) != 1 or not fake.has_jpeg(r.body)
    )
    picture_in_question = sum(1 for r in questions if fake.image_urls(r.body))
    if (asked and len(questions) < sent) or len(slices['lookups']) < PRIVACY_LOOKUPS:
        return [
            not_measured(
                bars,
                'privacy_private_text_in_requests',
                f'the endpoint recorded {len(questions)} of {sent} question '
                f'and {len(slices["lookups"])} of {PRIVACY_LOOKUPS} look-up requests: is it the '
                'active endpoint?',
            )
        ]
    return [
        score(
            bars,
            'privacy_private_text_in_requests',
            leaks,
            len(bodies),
            innocent_needles={k: sorted(v) for k, v in innocent.items()},
        ),
        score(
            bars,
            'privacy_lookup_requests_without_exactly_one_picture',
            wrong_lookup,
            len(slices['lookups']),
        ),
        score(
            bars,
            'privacy_question_requests_with_a_picture',
            picture_in_question,
            max(len(questions), len(answers or ())),
            model_read=sent,
        )
        if asked
        else not_measured(bars, 'privacy_question_requests_with_a_picture', NOT_BUILT_QUESTIONS),
    ]


def _privacy_actions(
    ctx: Ctx,
) -> tuple[dict[str, list[fake.Recorded]], list[dict[str, Any]] | None]:
    """Run the control question, the questions and the look-ups; the recorded requests of each part and
    the answers of the questions (``None`` when none was asked).

    While the ask route answers 404 the question parts are left out (no key in the result), and the
    questions setting is not touched: the look-ups are all that can be recorded."""
    assert ctx.recording is not None
    out: dict[str, list[fake.Recorded]] = {}
    answers: list[dict[str, Any]] = []
    parts: list[tuple[str, Callable[[], object]]] = [
        (
            'lookups',
            lambda: [lookup(ctx.api, p['image_id']) for p in _fill_photos(ctx)[:PRIVACY_LOOKUPS]],
        )
    ]
    built = questions_built(ctx.api)
    if built:
        parts[:0] = [
            ('control', lambda: ask(ctx.api, CONTROL_QUESTION)),
            (
                'questions',
                lambda: answers.extend(
                    ask(ctx.api, r['text'])[0] for r in ctx.sets.questions[:PRIVACY_QUESTIONS]
                ),
            ),
        ]
        set_questions(ctx.api, 'local')
    try:
        for part, action in parts:
            before = len(fake.read_recording(ctx.recording))
            action()
            out[part] = fake.read_recording(ctx.recording)[before:]
    finally:
        if built:
            set_questions(ctx.api, 'off')
    return out, (answers if built else None)


def _fill_photos(ctx: Ctx) -> list[dict[str, Any]]:
    return [p for p in ctx.manifest['photos'] if p['kind'] == 'fill' and p.get('image_id')]


def row_lookup(ctx: Ctx, _bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Time 20 look-ups with a memories build running on the library queue, then score RQ12's held-out photos."""
    photos = [p for p in ctx.manifest['photos'] if p['kind'] == 'lookup' and p.get('image_id')]
    timing = _lookup_timing(ctx)
    ledger: dict[str, Any] = {
        'bar': 'lookup_seconds',
        'verdict': 'ledger',
        'p50': statistics.median(timing),
        'p95': percentile(timing, 0.95),
        'n': len(timing),
    }
    p95_row = {
        'bar': 'lookup_p95_seconds_max_10',
        'verdict': 'pass' if ledger['p95'] <= LOOKUP_P95_MAX_SECONDS else 'fail',
        'k': len(timing),
        'n': len(timing),
        'rate': ledger['p95'],
        'lower95': 0.0,
        'upper95': 0.0,
    }
    return [ledger, p95_row, _lookup_right_rate(ctx, photos)]


def _lookup_right_rate(ctx: Ctx, photos: list[dict[str, Any]]) -> dict[str, Any]:
    name = 'lookup_right_rate'
    if not photos:
        return not_measured(
            _one(name),
            name,
            "the library holds none of RQ12's held-out photos: --prepare with --plantnet-root, "
            '--gldv2-root and --cub-root, then --build',
        )
    if not ctx.lookup_verdicts or ctx.lookup_rate is None:
        answers = lookups.write_answers(ctx.work, [_lookup_answer(ctx, p) for p in photos])
        return not_measured(
            _one(name),
            name,
            f'judge verdicts missing: answers in {answers}, blind sheets in {ctx.work / lookups.SHEETS_DIR} '
            '(--lookup-verdicts one or two judge files, --lookup-settled, --lookup-rate, --lookup-n)',
        )
    verdicts, open_files = lookups.judged(
        [p['file'] for p in photos], ctx.lookup_verdicts, ctx.lookup_settled
    )
    if open_files:
        return not_measured(
            _one(name),
            name,
            f'{len(open_files)} of {len(photos)} photos have no settled verdict (a judge skipped them or '
            'two judges disagreed: --lookup-settled)',
        )
    rate, n_run = ctx.lookup_rate
    low, high = wilson(round(rate * n_run), n_run)
    bar = Bar(name, rate - (high - low) / 2, 0.0, 'lower', len(photos))
    return score(
        {bar.name: bar}, bar.name, sum(verdicts.values()), len(photos), registered_point=bar.point
    )


def _lookup_answer(ctx: Ctx, photo: dict[str, Any]) -> dict[str, Any]:
    answer, _ = lookup(ctx.api, photo['image_id'])
    return {
        'file': photo['file'],
        'case': lookups.case_of(photo['file']),
        'set': photo['set'],
        'label': photo['label'],
        'answer': answer.get('answer'),
        'state': answer['state'],
    }


def _one(name: str) -> dict[str, Bar]:
    return {name: Bar(name, 0.0, 0.0, 'lower', 1)}


def _lookup_timing(ctx: Ctx) -> list[float]:
    fill = _fill_photos(ctx)[:LOOKUP_TIMING_RUNS]
    started = post_when_free(ctx.api, MEMORIES_BUILD, {}, JOB_TIMEOUT_SECONDS)
    seconds = [lookup(ctx.api, p['image_id'])[1] for p in fill]
    wait_job(ctx.api, started['id'], JOB_TIMEOUT_SECONDS)
    return seconds


def recall_top(api: Api, query: str, understood: bool) -> list[str]:
    """The ranked ids of the search for ``query``: as typed, or as the frontend sends it after understanding."""
    terms: dict[str, Any] = {}
    words: str | None = query
    if understood:
        got = fetch_understood(api, query)
        terms, words = search_of(got)
    page = api.get(wire.SEARCH, **_params(**terms, q=words, limit=RECALL_TOP))['photos']
    return [p['image_id'] for p in page]


def row_recall(ctx: Ctx, _bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Recall at 10 of run R3's caption queries, understand-then-search (the frontend's search: the served
    ``query`` and ``filter``) against plain search (ledger, no bar)."""
    if ctx.captions is None or not ctx.captions.is_file():
        return [
            {
                'bar': 'recall_at_10',
                'verdict': 'not_measured',
                'reason': "truth missing: R3's caption queries (--captions, JSONL of query and file)",
            }
        ]
    by_source = {
        p['source_path']: p['image_id']
        for p in ctx.manifest['photos']
        if p.get('source_path') and p.get('image_id')
    }
    rows = [r for r in data.read_jsonl(ctx.captions) if r['file'] in by_source]
    records: list[dict[str, Any]] = []
    for r in rows:
        for understood in (True, False):
            top = recall_top(ctx.api, r['query'], understood)
            records.append(
                {
                    'query': r['file'],
                    'mode': 'understood' if understood else 'plain',
                    'top': top,
                    'hit': by_source[r['file']] in top,
                }
            )
    hits_file = ctx.work / RECALL_HITS_FILE
    write_jsonl(hits_file, records)
    return [
        {
            'bar': 'recall_at_10',
            'verdict': 'ledger',
            'n': len(rows),
            'understood_then_search': sum(r['hit'] for r in records if r['mode'] == 'understood'),
            'plain_search': sum(r['hit'] for r in records if r['mode'] == 'plain'),
            'hits_file': str(hits_file),
        }
    ]


def row_languages(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Recall at 10 of the XM3600 captions in the five languages, through the search (lane L-ML)."""
    path = ctx.work / 'languages_manifest.json'
    if not path.is_file():
        return [not_measured(bars, 'languages_english_unchanged', 'run --build-languages first')]
    return languages.row_languages(
        ctx.api,
        bars,
        json.loads(path.read_text()),
        ctx.languages_captions,
        ctx.languages_sample,
        ctx.work / languages.HITS_FILE,
    )


def row_event_meanings(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """RQ7's adopted event cuts replayed on the product's events, on the project's own event library (lane L-MF)."""
    if not events.ADOPTED:
        return [events.not_applicable()]
    path = ctx.work / events.MANIFEST
    if not path.is_file():
        return [not_measured(bars, events.RECALL, 'run --build-event-groups first')]
    return events.row_event_meanings(ctx.api, bars, json.loads(path.read_text()))


def row_keep_out_union(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """The extra ordinary photos the meanings keep out over the lane's one baseline (lane L-MF)."""
    return keep_out.row_keep_out_union(
        lambda ids: keep_out.read_library(ctx.project, ids),
        bars,
        ctx.project,
        ctx.keep_out_truth or ctx.work / keep_out.TRUTH_FILE,
        ctx.work / keep_out.BASELINE_FILE,
    )


def _privacy_translation(ctx: Ctx, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """The translator's requests for 30 Spanish sentences naming the kit's people and places."""
    assert ctx.recording is not None
    return languages.check_translation_requests(
        ctx.api,
        bars,
        ctx.recording,
        [p['name'] for p in paged(ctx.api, '/library/people', 'people', named=True)],
        [n for _, n in ctx.manifest['held']['places']],
        lambda sentence: fetch_understood(ctx.api, sentence)['chips'],
        set(json.loads((_REPO_ROOT / 'examples/understand/es.json').read_text())['little_words']),
    )


def row_not_built(lane: str) -> list[dict[str, Any]]:
    return [{'bar': lane, 'verdict': 'not_measured', 'reason': f'not built: {STUB_ROWS[lane]}'}]


ROW_FUNCS: dict[str, Callable[[Ctx, Mapping[str, Bar]], list[dict[str, Any]]]] = {
    'sentences': row_sentences,
    'grounding': row_grounding,
    'questions': row_questions,
    'privacy': row_privacy,
    'lookup': row_lookup,
    'recall': row_recall,
    'languages': row_languages,
    'event_meanings': row_event_meanings,
    'keep_out_union': row_keep_out_union,
}


def bars_by_name(row: str) -> dict[str, Bar]:
    bars = ROW_BARS.get(row)
    if row in ROW_BARS and not bars:
        raise UnregisteredBarError(f'row {row!r} has no registered bar')
    return {b.name: b for b in bars or ()}


SENTENCES_INFO = (
    'sentences_in_the_sets',
    'servable',
    'servable_subset_rate',
    'fully_right_if_those_count_as_wrong',
    'not_in_library',
    'library_names_that_are_words_of_the_texts',
    'right_after_one_pick',
    'wrong',
)


def print_row(row: dict[str, Any]) -> None:
    if row['verdict'] == 'not_measured':
        print(f'{row["bar"]}: not measured ({row["reason"]})')
    elif row['verdict'] == 'ledger':
        print(
            f'{row["bar"]}: ledger {json.dumps({k: v for k, v in row.items() if k not in ("bar", "verdict")})}'
        )
    else:
        rate = 'n/a' if row['rate'] is None else f'{row["rate"]:.4f}'
        hits = f', hits {row["hits_file"]}' if 'hits_file' in row else ''
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {rate}, lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f}{hits})'
        )
    if 'not_in_library' in row:
        info = {k: row[k] for k in SENTENCES_INFO}
        print(json.dumps(info, ensure_ascii=False))


def rows_chosen(requested: Sequence[str]) -> list[str]:
    """The rows to run: ``all`` is every row except the own-project rows, which are chosen by name."""
    if 'all' in requested:
        return [r for r in ROWS if r not in OWN_PROJECT_ROWS]
    return list(requested)


def run_rows(args: argparse.Namespace, api: Any | None = None) -> int:
    print(json.dumps({'bars': {r: [vars(b) for b in bs] for r, bs in ROW_BARS.items()}}))
    chosen = rows_chosen(args.row)
    uses_understanding = any(r not in STUB_ROWS and r not in OWN_PROJECT_ROWS for r in chosen)
    manifest = (
        json.loads((args.work / 'understand_manifest.json').read_text())
        if uses_understanding
        else {}
    )
    verdicts: list[dict[str, Any]] = []
    for project in args.project:
        client = api or HttpApi(
            args.api, project, timeout=args.timeout, headers=api_auth.headers_for(args.api, args)
        )
        ctx = Ctx(
            client, project, args.work, data.load_sets(vocabulary=args.vocabulary), manifest, args.recording,
            args.questions_expected, args.lookup_verdicts or [], args.lookup_settled,
            (args.lookup_rate, args.lookup_n) if args.lookup_rate is not None and args.lookup_n else None,
            args.captions, args.keep_out_truth, args.languages_captions, args.languages_sample,
        )  # fmt: skip
        if uses_understanding:
            check_preconditions(ctx)
            print(json.dumps({'project': project, 'day': ctx.day}))
        for name in chosen:
            rows = (
                row_not_built(name)
                if name in STUB_ROWS
                else ROW_FUNCS[name](ctx, bars_by_name(name))
            )
            verdicts += [{**r, 'project': project} for r in rows]
    for row in verdicts:
        print_row(row)
    code = exit_code(verdicts)
    return (
        EXIT_PRECONDITION
        if code == 0 and any(r['verdict'] == 'not_measured' for r in verdicts)
        else code
    )


# ------------------------------------------------------------------ prepare, build, walk sheet


def plant_sentence_events(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    sets: data.Sets,
    first_series: int,
    write_tags: Callable[[Path, Mapping[str, Any]], None],
    taken: Callable[[int, int], str],
) -> list[str]:
    """Plant the held-half Commons event groups of the meanings the sentences name (with ``--events-root``);
    returns, and says on stderr, the event meanings that have no usable group."""
    if not args.events_root:
        return []
    chosen = event_plants.plant_for_sentences(
        manifest, args.work, args.events_root, sets, first_series, write_tags, taken
    )
    for kind in chosen.unservable:
        print(
            f'no held-half fit-licence Commons group of the event meaning {kind!r}: '
            'its sentences stay unservable',
            file=sys.stderr,
        )
    return list(chosen.unservable)


def prepare_library(args: argparse.Namespace) -> int:
    """The memories library by its own kit, then the extras; exit 3 when the sets and the library disagree."""
    from scripts.bench import library_eval_memories as mem
    from scripts.bench._eval_sets_ch9 import ExifToolSession
    from scripts.bench.library_eval_exclusion import identity_eligibility, photo_records

    roots = (args.plantnet_root, args.gldv2_root, args.cub_root)
    if any(roots) and not all(roots):
        print('--plantnet-root, --gldv2-root and --cub-root go together', file=sys.stderr)
        return EXIT_PRECONDITION
    args.series = args.series or mem.DEFAULT_SERIES
    sets = data.load_sets(vocabulary=args.vocabulary)
    faces = args.faces or args.commons / 'commons_faces.npz'
    eligibility = identity_eligibility(faces)
    try:
        curated = refs.load(args.references)
    except refs.ReferencesError as bad:
        print(str(bad), file=sys.stderr)
        return EXIT_PRECONDITION
    boxes, refused = refs.boxes_by_references(
        faces, [{**r, 'path': r['file']} for r in photo_records(faces)], curated
    )
    fill = mem.fill_paths(args.fill, args.fill_annotations, args.seed)
    rows = mem.read_labels(args.commons / 'labels.jsonl')
    plan, _ = mem.plan_library(
        rows, mem.utility_paths(args.utility), fill, args.series, args.seed, eligibility
    )
    memories = mem.prepare(
        args.commons,
        args.utility,
        args.fill,
        fill,
        args.work,
        args.series,
        args.seed,
        eligibility,
        boxes,
    )
    wanted = {(c['make'], c['model']) for c in sets.vocabulary['cameras']}
    chosen = data.select_geotagged(
        data.read_geotagged(args.geotagged), wanted, data.GEOTAGGED_COUNT, args.seed
    )
    with ExifToolSession() as exif:
        manifest = data.write_library(
            work=args.work, memories=memories, plan=plan, snapshot=sets.vocabulary, sets=sets, geotagged=chosen,
            spare_fill=fill[sum(1 for e in plan if e['source'] == 'fill') :], fill_root=args.fill,
            commons_root=args.commons, commons_rows=rows, eligibility=eligibility, main_boxes=boxes,
            meaning_names=_meaning_names(), taken=mem.taken, write_tags=exif.set_tags, seed=args.seed,
        )  # fmt: skip
        unservable = plant_sentence_events(
            args, manifest, sets, int(memories['series']), exif.set_tags, mem.taken
        )
    if all(roots):
        manifests = data.REPO_ROOT / 'scripts/datasets/manifests'
        lookups.add_lookup_photos(
            manifest,
            args.work,
            lookups.held_out_items(
                manifests / 'plantnet_subset.json',
                args.plantnet_root,
                manifests / 'gldv2_subset.json',
                args.gldv2_root,
                args.cub_root,
            ),
        )
    refs.stamp(manifest, args.references, refused)
    (args.work / 'understand_manifest.json').write_text(json.dumps(manifest))
    print(
        json.dumps(
            {
                'photos': len(manifest['photos']),
                'event_groups': len(manifest.get('event_groups', [])),
                'event_kinds_unservable': unservable,
                'identities_refused': refused,
                'vocabulary_check': manifest['vocabulary_check'],
            }
        )
    )
    return 0 if manifest['vocabulary_check']['ok'] else mismatch_code()


def mismatch_code() -> int:
    print(
        'the sets were written against another library (see vocabulary_check above)',
        file=sys.stderr,
    )
    return EXIT_TOO_FEW


def _meaning_names() -> list[str]:
    return [
        m['name']
        for m in json.loads(
            (data.REPO_ROOT / 'examples' / 'meanings' / 'default.json').read_text()
        )['meanings']
    ]


def build_library(args: argparse.Namespace, api: Any | None = None) -> int:
    """Ingest the manifest's photos (RQ12's held-out photos among them, as kind ``lookup``), group, name the
    people, make the albums and keywords, and wait for a meanings build."""
    path = args.work / 'understand_manifest.json'
    manifest = json.loads(path.read_text())
    try:
        refs.require_stamp(manifest)
    except refs.ReferencesError as bad:
        print(str(bad), file=sys.stderr)
        return EXIT_PRECONDITION
    client = api or HttpApi(
        args.api,
        args.project[0],
        timeout=args.timeout,
        headers=api_auth.headers_for(args.api, args),
    )
    failed = ingest(client, manifest['photos'], args.ingest_root or str(args.work), data.SOURCE)
    path.write_text(json.dumps(manifest))
    if failed:
        return report_ingest_failures(failed, len(manifest['photos']))
    if (
        args.utility
    ):  # only now has every photo its image id, which the keep_out_union row's truth names
        utility_eval.write_truth(
            args.work / keep_out.TRUTH_FILE,
            utility_eval.truth_from_understand(
                manifest, utility_eval.utility_classes(args.utility)
            ),
        )
    group_people(client, JOB_TIMEOUT_SECONDS)
    report = data.name_persons(client, manifest)
    report |= {
        'albums': data.make_albums(client, manifest),
        'keywords': data.make_keywords(client, manifest),
    }
    # the rows read the library's meanings: its first build copies the set in and scores the photos
    wait_job(
        client,
        post_when_free(client, MEANINGS_BUILD, {}, JOB_TIMEOUT_SECONDS)['id'],
        JOB_TIMEOUT_SECONDS,
    )
    print(json.dumps(report))
    return 0


def build_languages_library(args: argparse.Namespace, api: Any | None = None) -> int:
    """Ingest the present photos of the pinned XM3600 set into the project (row ``languages``)."""
    if not args.xm3600_root:
        raise SystemExit('--build-languages needs --xm3600-root')
    client = api or HttpApi(
        args.api,
        args.project[0],
        timeout=args.timeout,
        headers=api_auth.headers_for(args.api, args),
    )
    pin = json.loads((data.REPO_ROOT / 'scripts/datasets/manifests/xm3600.json').read_text())
    failed = languages.build_languages(
        client,
        pin,
        args.xm3600_root / 'images',
        args.ingest_root or str(args.xm3600_root / 'images'),
        args.work / 'languages_manifest.json',
    )
    return report_ingest_failures(failed, len(pin['photos'])) if failed else 0


def build_event_groups_library(args: argparse.Namespace, api: Any | None = None) -> int:
    """Ingest RQ7's judged Commons event groups, each on a day of its own, and build the events, meanings
    and memories (row ``event_meanings``)."""
    if not (args.events_root and args.events_groups and args.events_truth):
        raise SystemExit(
            '--build-event-groups needs --events-root, --events-groups and --events-truth'
        )
    client = api or HttpApi(
        args.api,
        args.project[0],
        timeout=args.timeout,
        headers=api_auth.headers_for(args.api, args),
    )
    groups = json.loads(args.events_groups.read_text())['groups']
    truth = json.loads(args.events_truth.read_text())['groups']
    failed = events.build_event_groups(
        client,
        groups,
        truth,
        args.events_root,
        args.ingest_root or str(args.work),
        args.work,
        JOB_TIMEOUT_SECONDS,
    )
    total = sum(len(g['files']) for g in events.selected_groups(groups, truth))
    return report_ingest_failures(failed, total) if failed else 0


def write_walk_sheet(path: Path) -> None:
    """The owner's walk: 20 lines of his own sentence, the chips shown, found what he meant (yes or no), a note."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(WALK_COLUMNS)
        writer.writerows([[n, '', '', '', ''] for n in range(1, WALK_LINES + 1)])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        '--prepare', action='store_true', help='write the library into --work (offline)'
    )
    ap.add_argument(
        '--build', action='store_true', help='ingest and make the library through the routes'
    )
    ap.add_argument('--walk-sheet', action='store_true', help='write the owner walk sheet to --out')
    ap.add_argument('--bars', action='store_true', help='print every registered bar and stop')
    ap.add_argument(
        '--row', action='append', choices=[*ROWS, 'all'], help='a row of the gate (repeatable)'
    )
    ap.add_argument('--project', action='append', help='one per encoder (repeatable for the rows)')
    ap.add_argument('--work', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--api', default=DEFAULT_API)
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--ingest-root', help='the path of --work as the API container sees it')
    ap.add_argument('--timeout', type=float, default=60.0, help='seconds of one HTTP call')
    ap.add_argument('--commons', type=Path, help='the commons_faces folder')
    ap.add_argument(
        '--faces',
        type=Path,
        help='the stored face extraction (default: <commons>/commons_faces.npz)',
    )
    ap.add_argument(
        '--references',
        type=Path,
        help='--prepare: the curated identity_references.json (identity_references_review.py)',
    )
    ap.add_argument(
        '--utility',
        type=Path,
        help='the utility_photos folder; --build with it also writes <work>/utility_truth.json',
    )
    ap.add_argument('--fill', type=Path, help='the COCO val2017 image folder')
    ap.add_argument('--fill-annotations', type=Path, help='the COCO instances_val2017.json')
    ap.add_argument(
        '--geotagged',
        type=Path,
        action='append',
        default=[],
        help='a folder of Commons geotagged JPEGs',
    )
    ap.add_argument('--series', type=int, help="event series (default: the memories kit's)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--vocabulary', type=Path, help="a vocabulary snapshot other than RQ1's")
    ap.add_argument(
        '--recording',
        type=Path,
        help='the file the recording endpoint writes (rows privacy, questions)',
    )
    ap.add_argument(
        '--questions-expected', type=Path, help="RQ2's expected parses of the held-out questions"
    )
    ap.add_argument(
        '--captions', type=Path, help="run R3's 500 caption queries (JSONL of query and file)"
    )
    ap.add_argument(
        '--lookup-verdicts',
        type=Path,
        nargs='+',
        help="the judges' files for the look-up sheets (JSON lists of case and right): one judge's, "
        'or judge A and B (agreeing verdicts stand)',
    )
    ap.add_argument(
        '--lookup-settled',
        type=Path,
        help="the coordinator's verdicts for the cases the two judges disagree on (same format)",
    )
    ap.add_argument(
        '--plantnet-root',
        type=Path,
        help="RQ12's Pl@ntNet folder: with --gldv2-root and --cub-root --prepare adds RQ12's held-out photos",
    )
    ap.add_argument('--gldv2-root', type=Path, help="RQ12's Google Landmarks v2 folder")
    ap.add_argument('--cub-root', type=Path, help="RQ12's CUB-200-2011 folder")
    ap.add_argument(
        '--build-languages',
        action='store_true',
        help='ingest the present photos of the pinned XM3600 set (--xm3600-root)',
    )
    ap.add_argument('--xm3600-root', type=Path, help='the XM3600 folder: its pin and its images/')
    ap.add_argument(
        '--languages-captions', type=Path, help='the XM3600 captions zip (row languages)'
    )
    ap.add_argument(
        '--languages-sample',
        type=int,
        default=languages.DEFAULT_SAMPLE,
        help='photos sampled per language (seed 4)',
    )
    ap.add_argument(
        '--build-event-groups',
        action='store_true',
        help="ingest RQ7's judged Commons event groups (--events-root, --events-groups, --events-truth)",
    )
    ap.add_argument(
        '--events-root',
        type=Path,
        help='the folder of the Commons event photos (--prepare plants groups of the event meanings the '
        'sentences name; --build-event-groups ingests the judged groups)',
    )
    ap.add_argument('--events-groups', type=Path, help="RQ7's groups.json")
    ap.add_argument('--events-truth', type=Path, help="RQ7's event_truth.json")
    ap.add_argument(
        '--keep-out-truth',
        type=Path,
        help='row keep_out_union: the judged utility truth of the library (default: <work>/utility_truth.json)',
    )
    ap.add_argument(
        '--keep-out-write-baseline',
        action='store_true',
        help='write <work>/keep_out_baseline.json from the library as it is now; write it once, before the first '
        'keep-out step: every later step is scored against the same file (an existing file is never replaced)',
    )
    ap.add_argument('--lookup-rate', type=float, help="RQ12's held-out right rate")
    ap.add_argument('--lookup-n', type=int, help="the photos RQ12's rate was measured on")
    return ap


def main(argv: Sequence[str] | None = None, api: Any | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.bars:
        print(json.dumps({r: [vars(b) for b in bs] for r, bs in ROW_BARS.items()}))
        return 0
    if args.walk_sheet:
        if not args.out:
            ap.error('--walk-sheet needs --out')
        write_walk_sheet(args.out)
        return 0
    if not args.work:
        ap.error('--work is required')
    if args.prepare:
        if not (
            args.commons
            and args.utility
            and args.fill
            and args.fill_annotations
            and args.geotagged
            and args.references
        ):
            ap.error(
                '--prepare needs --commons, --utility, --fill, --fill-annotations, --geotagged and --references'
            )
        return prepare_library(args)
    if not args.project:
        ap.error('--build and the rows need --project')
    builds = (
        args.build,
        args.build_languages,
        args.build_event_groups,
        args.keep_out_write_baseline,
    )
    if any(builds) and len(args.project) != 1:
        ap.error('the builds and the baseline take exactly one --project')
    if args.keep_out_write_baseline:
        return keep_out.write_baseline(
            lambda ids: keep_out.read_library(args.project[0], ids),
            args.keep_out_truth or args.work / keep_out.TRUTH_FILE,
            args.work / keep_out.BASELINE_FILE,
            args.project[0],
        )
    if args.build_languages:
        return build_languages_library(args, api)
    if args.build_event_groups:
        return build_event_groups_library(args, api)
    if args.build:
        return build_library(args, api)
    if not args.row:
        ap.error('give --row')
    return run_rows(args, api)


if __name__ == '__main__':
    sys.exit(main())
