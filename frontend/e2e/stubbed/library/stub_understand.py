"""Stub data for the understood sentence and the question (lane F10a): `GET {L}/search/understand`,
`POST {L}/search/ask` and `GET {L}/search/ask/{job_id}`, shaped like the wire models' examples
(`Understood`, `QueryChip`, `ChipAlternative`, `AskAnswer`, `JobRefWire`), and the library settings
that carry `questions`.

A sentence is answered from `SENTENCES` by its folded text: chips, the words left over, the note.
`drop` takes a chip out and gives its typed words back to the words; `pick` swaps a chip for the
alternative it names; `apply` turns an offered chip (a keyword, an object, a rule of those) into a
filter. As the route does, only the applied chips are in `filter` and out of `query`. A sentence the table does not hold is a plain search of its words: no chips,
no note. The route is rules and reads only, so it answers at once; a question is a job that
answers `running` for `running_polls` reads and then its answer.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures.wire import library_model
from harness.stub import UNDERSTOOD_NOTHING_NOTE as UNSURE_NOTE
from stub_places_search import NO_FILTER


OFFERED_KINDS = frozenset({'keyword', 'class', 'rule', 'meaning'})
MODEL_LABEL = 'Qwen3-VL 4B'
ASK_NOTE = 'The question was understood with the help of the model.'
REFUSED_NOTE = (
    'The model on another machine is not used for questions. Questions stay on this host.'
)
FAILED_NOTE = 'The model is not running.'
OFF_NOTE = 'Questions are turned off in the settings.'
FAILURE = {'detail': 'The sentence could not be read. Try again in a moment.'}
ASK_FAILURE = {'detail': 'The model did not answer. Try again in a moment.'}

RULE_JSON = json.dumps(
    {
        'match': 'none',
        'rules': [{'field': 'class_name', 'op': 'contains_none', 'value': ['beach']}],
    },
    separators=(',', ':'),
)


def chip(
    chip_id: str,
    kind: str,
    label: str,
    typed: str,
    source: str = 'parser',
    alternatives: list[dict[str, str]] | None = None,
    **terms: Any,
) -> dict[str, Any]:
    """One `QueryChip`; `terms` are the chip's own filter terms. A keyword, an object or a rule is
    offered (`applied` false) until `apply` names it, like the route's."""
    return library_model(
        'QueryChip',
        chip_id=chip_id,
        kind=kind,
        label=label,
        typed=typed,
        source=source,
        applied=kind not in OFFERED_KINDS,
        alternatives=alternatives or [],
        filter={**NO_FILTER, 'rule': None, **terms},
    )


ITALY = chip('place:country:IT', 'place', 'Italy', 'in Italy', place=['country:IT'])
Y2019 = chip(
    'date:2019-01-01..2019-12-31',
    'date',
    '2019',
    '2019',
    taken_from='2019-01-01',
    taken_to='2019-12-31',
)
PARIS_CITY = chip(
    'place:locality:2988507',
    'place',
    'Paris, the city',
    'Paris',
    alternatives=[{'chip_id': 'person:paris-1', 'label': 'Paris, the person'}],
    place=['locality:2988507'],
)
PARIS_PERSON = chip(
    'person:paris-1',
    'person',
    'Paris, the person',
    'Paris',
    alternatives=[{'chip_id': 'place:locality:2988507', 'label': 'Paris, the city'}],
    person=['paris-1'],
)
NOT_BEACH = chip(
    'rule:d7c152451df0',
    'rule',
    'Advanced rule: not Objects: beach',
    'not at the beach',
    rule=RULE_JSON,
)
CAMERA = chip(
    'camera-make:FUJIFILM', 'camera', 'FUJIFILM', 'my Fuji', camera_model=['X-T4', 'X100V']
)
CAT = chip('class:cat', 'class', 'Cat', 'cats', class_name=['cat'])
PIZZA_MODEL = chip('keyword:pizza', 'keyword', 'pizza', 'pizza', source='model', keyword=['pizza'])

# folded sentence -> (chips, words, unsure, note); the alternatives of a chip are in `ALTERNATIVES`.
SENTENCES: dict[str, tuple[list[dict[str, Any]], str | None, bool, str | None]] = {
    'pizza in italy 2019': ([ITALY, Y2019], 'pizza', False, None),
    'my fuji photos in italy': ([CAMERA, ITALY], None, False, None),
    'paris': ([PARIS_CITY], None, False, None),
    'cats in italy': ([CAT, ITALY], None, False, None),
    'not at the beach': ([NOT_BEACH], None, False, None),
    'xyzzy': ([], 'xyzzy', True, UNSURE_NOTE),
}
ALTERNATIVES = {PARIS_CITY['chip_id']: PARIS_PERSON, PARIS_PERSON['chip_id']: PARIS_CITY}
# folded question -> (state, chips, words, note)
QUESTIONS: dict[str, tuple[str, list[dict[str, Any]], str | None, str]] = {
    'what did we eat in italy 2019': ('done', [ITALY, Y2019, PIZZA_MODEL], None, ASK_NOTE),
    'refuse me': ('refused', [], None, REFUSED_NOTE),
    'fail me': ('failed', [], None, FAILED_NOTE),
    'turned off': ('off', [], None, OFF_NOTE),
}


def _merged(chips: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {**NO_FILTER, 'rule': None}
    for c in (c for c in chips if c['applied']):
        for key, value in c['filter'].items():
            if isinstance(value, list):
                out[key] = [*(out.get(key) or []), *value]
            elif value not in (None, 'default'):
                out[key] = value
    return out


LITTLE_WORDS = frozenset({'in', 'at', 'on', 'with', 'from', 'my', 'the', 'photos', 'of'})


def _typed_words(typed: str) -> str:
    """The words a removed chip gives back: the route leaves the little words out."""
    return ' '.join(w for w in typed.split() if w.lower() not in LITTLE_WORDS)


def _query_of(sentence: str, chips: list[dict[str, Any]]) -> str | None:
    """The sentence without the typed words of the applied chips; null when nothing is left."""
    left = sentence.strip()
    for c in (c for c in chips if c['applied']):
        left = re.sub(re.escape(c['typed']), ' ', left, count=1, flags=re.IGNORECASE)
    return ' '.join(left.split()) or None


def understood(
    q: str, drop: list[str], pick: list[str], apply: list[str] | None = None
) -> dict[str, Any]:
    """The `Understood` of a sentence with the chips taken out in `drop`, the readings in `pick` and
    the offered chips turned on in `apply`."""
    chips, words, unsure, note = SENTENCES.get(
        q.strip().lower(), ([], q.strip(), True, UNSURE_NOTE)
    )
    kept = []
    for read in chips:
        alt = ALTERNATIVES.get(read['chip_id'])
        c = alt if alt and alt['chip_id'] in pick else read
        if c['chip_id'] in drop:
            words = ' '.join(w for w in (words, _typed_words(c['typed'])) if w)
        else:
            kept.append(
                {**c, 'applied': True} if c['chip_id'] in (apply or []) and c['filter'] else c
            )
    if drop:  # taking a chip out is the person's choice: nothing is "unsure" any more
        unsure, note = False, None
    return library_model(
        'Understood',
        sentence=q,
        chips=kept,
        words=words,
        query=_query_of(q, kept),
        filter=_merged(kept),
        unsure=unsure,
        note=note,
    )


def serve_understand(
    stub: Any,
    *,
    questions: str = 'off',
    running_polls: int = 2,
    fail: bool = False,
    ask_fail: bool = False,
) -> dict[str, list]:
    """The three routes and the settings with `questions` at the given value. Returns every request
    made, by route: `understand` (the parsed query), `ask` (the bodies), `ask_reads` (job ids)."""
    seen: dict[str, list] = {'understand': [], 'ask': [], 'ask_reads': []}
    jobs: dict[str, tuple[str, int]] = {}

    def understand(request: Any, _m: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        seen['understand'].append(query)
        if fail:
            return (500, FAILURE)
        return understood(
            query['q'][0], query.get('drop', []), query.get('pick', []), query.get('apply', [])
        )

    def ask(request: Any, _m: Any) -> Any:
        body = json.loads(request.post_data)
        seen['ask'].append(body)
        if ask_fail:
            return (503, ASK_FAILURE)
        job_id = f'job-ask-{len(seen["ask"])}'
        jobs[job_id] = (body['question'].strip().lower(), 0)
        return {
            'kind': 'library_search_ask',
            'kind_label': 'Question',
            'id': job_id,
            'label': 'Reading a question',
            'started_at': None,
        }

    def ask_read(_request: Any, m: Any) -> dict[str, Any]:
        job_id = m.group(1)
        seen['ask_reads'].append(job_id)
        question, reads = jobs[job_id]
        jobs[job_id] = (question, reads + 1)
        if reads < running_polls:
            return library_model(
                'AskAnswer', state='running', understood=None, note='', model_label=None
            )
        state, chips, words, note = QUESTIONS[question]
        found = (
            library_model(
                'Understood',
                sentence=question,
                chips=chips,
                words=words,
                query=_query_of(question, chips),
                filter=_merged(chips),
                unsure=False,
                note=None,
            )
            if chips
            else None
        )
        return library_model(
            'AskAnswer',
            state=state,
            understood=found,
            note=note,
            model_label=MODEL_LABEL if state == 'done' else None,
        )

    stub.on('GET', r'/library/search/understand$', understand)
    stub.on('POST', r'/library/search/ask$', ask)
    stub.on('GET', r'/library/search/ask/([^/]+)$', ask_read)
    stub.on('GET', r'/library/settings$', library_model('LibrarySettings', questions=questions))
    return seen
