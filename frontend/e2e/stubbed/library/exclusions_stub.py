"""Stub data for the exclusion screens: rules of every kind, what a rule would do, coverage with
photos still waiting, candidates with their evidence, the writes (create, change, remove, decide,
reset, with their undo), the library settings and the lists the rule form's pickers read. Shaped
like the wire models' examples (`contracts/ts/libraryWire.ts`, `src/schemas/curation/library_curate.py`).

`serve_exclusions(stub)` serves the library shell and the people (`people_stub.serve_people`, so
a person's page and the person picker work) and the exclusion routes; it returns the
`ExclusionData` a test reads to know what is on screen and what was written. A test overrides a
route with a later `stub.on(...)`.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.contract import job
from people_stub import PeopleData, serve_people
from stub_data import LIBRARY_PREFIX, tile
from viewer_stub import Viewer, picture, serve_viewer


UPDATED_AT = '2026-11-24T08:00:00Z'
LAST_SWEEP_AT = '2026-11-23T21:30:00Z'
MONTH_KEY = '2019-06'
MONTH_LABEL = 'June 2019'
WAITING_SENTENCE = 'Photos still being processed'

SURFACES = {
    'hide': ('albums', 'map', 'memories', 'places', 'projects', 'search', 'timeline'),
    'block': ('memories', 'projects'),
    'show_less': ('memories',),
}

CLASSES = (('bicycle', 340), ('dog', 210), ('boat', 55), ('bench', 12))
COUNTRIES = (('PT', 'Portugal', 900), ('ES', 'Spain', 187), ('FR', 'France', 42))
HOLIDAYS = (
    ('2026-04-25', 'Freedom Day'),
    ('2026-05-01', 'Labour Day'),
    ('2026-12-25', 'Christmas Day'),
)
ALBUMS = (('a-portugal', 'Summer in Portugal', 120), ('a-family', 'Family', 540))

# the words `GET {L}/exclusions` serves in `options` (src/services/library/exclusion_words.py)
OPTIONS = {
    'levels': [
        {
            'value': 'show_less',
            'label': 'Show less',
            'help': 'Photos stay everywhere. They are chosen less often as the cover or key photo '
            'of a memory.',
        },
        {
            'value': 'block',
            'label': 'Block',
            'help': 'Photos stay in your views, but never appear in memories, featured photos, '
            'slideshows or renders, and are left out of Send to project.',
        },
        {
            'value': 'hide',
            'label': 'Hide',
            'help': 'Photos are removed from every view, from memories, and from Send to project. '
            'Your files are never touched.',
        },
    ],
    'subject_kinds': [
        {'value': 'person', 'label': 'Person', 'help': 'Photos of one person.'},
        {'value': 'class', 'label': 'Object', 'help': 'Photos where one kind of object was found.'},
        {
            'value': 'text',
            'label': 'Text',
            'help': 'Photos where this text was read in the picture.',
        },
        {'value': 'date_range', 'label': 'Dates', 'help': 'Photos taken between two dates.'},
        {
            'value': 'annual_date',
            'label': 'Every year',
            'help': 'Photos taken on a date or holiday of any year.',
        },
        {'value': 'place', 'label': 'Place', 'help': 'Photos taken in a country.'},
        {'value': 'album', 'label': 'Album', 'help': 'Photos in one album.'},
    ],
    'evidence': [
        {'value': 'face', 'label': 'A face matches', 'help': 'How alike the faces are.'},
        {
            'value': 'context',
            'label': 'A face nearly matches, close in time to a confirmed one',
            'help': 'Taken within minutes of a photo you confirmed.',
        },
        {
            'value': 'body',
            'label': 'The body matches a confirmed one nearby',
            'help': 'No face is seen.',
        },
    ],
    'sweep_states': [
        {'value': 'done', 'label': 'Finished'},
        {'value': 'failed', 'label': 'Failed'},
    ],
}


def rule(
    rule_id: str,
    kind: str,
    subject: dict[str, Any],
    label: str,
    level: str = 'hide',
    **over: Any,
) -> dict[str, Any]:
    return {
        'rule_id': rule_id,
        'subject_kind': kind,
        'subject': subject,
        'subject_label': label,
        'cover_url': None,
        'level': level,
        'enabled': True,
        'note': None,
        'n_excluded': 120,
        'n_candidates': 0,
        'n_waiting': 0,
        'revision': 1,
        'updated_at': UPDATED_AT,
        **over,
    }


def default_rules() -> list[dict[str, Any]]:
    return [
        rule(
            'rule-001',
            'person',
            {'person_id': 'person-000'},
            'Ana',
            cover_url=f'{LIBRARY_PREFIX}/library/faces/face-0-0/thumbnail',
            n_excluded=412,
            n_candidates=3,
            revision=3,
            note='Asked to keep her out of the shared albums',
        ),
        rule('rule-002', 'class', {'class_name': 'bicycle'}, 'bicycle', 'block', n_excluded=340),
        rule(
            'rule-003',
            'date_range',
            {'from': '2019-06-01', 'to': '2019-06-30'},
            'June 1, 2019 to June 30, 2019',
            n_excluded=87,
        ),
        rule(
            'rule-004',
            'annual_date',
            {'month': None, 'day': None, 'span_days': 0, 'holiday': 'Freedom Day'},
            'Freedom Day',
            'show_less',
            enabled=False,
            n_excluded=0,
            n_waiting=4,
        ),
    ]


def candidate(i: int, kinds: tuple[str, ...] = ('face',)) -> dict[str, Any]:
    return {
        **tile(MONTH_KEY, i, MONTH_LABEL),
        'evidence': [
            {
                'kind': kind,
                'score': round(0.62 - 0.05 * i - 0.03 * n, 2),
                'face_id': f'face-0-{i}' if kind == 'face' else None,
                'face_url': f'{LIBRARY_PREFIX}/library/faces/face-0-{i}/thumbnail'
                if kind == 'face'
                else None,
            }
            for n, kind in enumerate(kinds)
        ],
    }


def audit_row(day: int, **over: Any) -> dict[str, Any]:
    return {
        'run_at': f'2026-11-{day:02d}T21:30:00Z',
        'n_photos_excluded': 380 + day,
        'n_candidates': 5,
        'n_reviewed': 2,
        'n_pending_faces': 0,
        'thresholds': {'t_exclude': 0.42},
        'face_model': 'arcface_r100@1',
        'sweep_state': 'done',
        **over,
    }


@dataclass
class ExclusionData:
    """What `serve_exclusions` serves and what the screens changed."""

    rules: list[dict[str, Any]]
    candidates: dict[str, list[dict[str, Any]]]
    people: PeopleData
    settings: dict[str, Any]
    holiday_country: str | None = 'PT'
    coverage_waiting: dict[str, int] = field(default_factory=dict)
    previews: list[dict[str, Any]] = field(default_factory=list)
    created: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    sweeps: list[str] = field(default_factory=list)
    resets: list[dict[str, Any]] = field(default_factory=list)
    ops: dict[str, tuple[str, Any]] = field(default_factory=dict)
    next_rule: int = 10
    next_op: int = 1

    def rule(self, rule_id: str) -> dict[str, Any]:
        return next(r for r in self.rules if r['rule_id'] == rule_id)

    def op(self, kind: str, payload: Any) -> str:
        op_id = f'op-excl-{self.next_op}'
        self.next_op += 1
        self.ops[op_id] = (kind, payload)
        return op_id


def default_settings() -> dict[str, Any]:
    return {
        'language': 'en',
        'language_options': ['en'],
        'home_place': None,
        'home_inferred': None,
        'home_inferred_since': None,
        'holiday_country': 'PT',
        'holiday_subdivision': None,
        'memories_enabled': True,
        'vlm_titles': 'off',
        'questions': 'off',
        'search_languages': ['es', 'fr', 'de', 'pt', 'zh'],
        'search_language_options': ['de', 'es', 'fr', 'pt', 'zh'],
        'search_translation': 'local',
        'lookup_available': False,
        'calendar_store_descriptions': False,
        'hide_low_quality': False,
        'body_link': False,
        'revision': 3,
    }


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def _counted(items: list[Any], key: str, query: dict[str, list[str]]) -> dict[str, Any]:
    start = int(query.get('cursor', ['0'])[0])
    limit = int(query.get('limit', ['100'])[0])
    end = min(len(items), start + limit)
    return {
        'next_cursor': str(end) if end < len(items) else None,
        'total': len(items),
        'total_capped': False,
        'total_unknown': False,
        key: items[start:end],
    }


def op_response(n_photos: int, op_id: str | None) -> dict[str, Any]:
    return {'dry_run': False, 'n_photos': n_photos, 'changes': {}, 'op_id': op_id, 'job_id': None}


def label_of(kind: str, subject: dict[str, Any], data: ExclusionData) -> str:
    if kind == 'person':
        person = data.people.people.get(subject['person_id'])
        return (person.name if person else None) or 'Unnamed person'
    if kind == 'class':
        return str(subject['class_name'])
    if kind == 'text':
        return f'Text "{subject["text"]}"'
    if kind == 'date_range':
        return f'{subject["from"]} to {subject["to"]}'
    if kind == 'annual_date':
        return subject['holiday'] or f'{subject["month"]}/{subject["day"]} every year'
    if kind == 'place':
        return next((n for c, n, _ in COUNTRIES if c == subject['country_code']), 'A place')
    return next((t for a, t, _ in ALBUMS if a == subject['album_id']), 'An album')


def serve_exclusions(
    stub: Any,
    rules: list[dict[str, Any]] | None = None,
    candidates: int = 6,
    holiday_country: str | None = 'PT',
) -> ExclusionData:
    """Serve a library with people and the exclusion routes. `rules=[]` serves none."""
    people = serve_people(stub)
    data = ExclusionData(
        rules=copy.deepcopy(default_rules() if rules is None else rules),
        candidates={
            'rule-001': [candidate(i, ('face', 'context')[: 1 + i % 2]) for i in range(candidates)]
        },
        people=people,
        settings=default_settings(),
        holiday_country=holiday_country,
    )

    def thumbnail(_request: Any, match: Any) -> Any:
        return (200, picture(match.group(1), 360, 240), 'image/svg+xml')

    stub.on('GET', r'/library/photos/([^/]+)/thumbnail$', thumbnail)

    def listing(_request: Any, _match: Any) -> Any:
        return {'rules': data.rules, 'options': OPTIONS}

    stub.on('GET', r'/library/exclusions$', listing)

    def preview_of(body: dict[str, Any]) -> dict[str, Any]:
        base = 100 + 7 * len(str(body['subject']))
        return {
            'by_surface': dict.fromkeys(SURFACES[body['level']], base),
            'n_candidates': 9,
            'n_waiting': 2 if body['subject_kind'] == 'person' else 0,
        }

    def preview(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        data.previews.append(body)
        return preview_of(body)

    stub.on('POST', r'/library/exclusions/preview$', preview)

    def create(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        data.created.append(body)
        rule_id = f'rule-{data.next_rule:03d}'
        data.next_rule += 1
        made = rule(
            rule_id,
            body['subject_kind'],
            body['subject'],
            label_of(body['subject_kind'], body['subject'], data),
            body['level'],
            note=body.get('note'),
            n_excluded=max(preview_of(body)['by_surface'].values(), default=0),
        )
        data.rules.append(made)
        job = f'job-sweep-{rule_id}' if body['subject_kind'] == 'person' else None
        return {'rule': made, 'sweep_job_id': job, 'identity_note': None}

    stub.on('POST', r'/library/exclusions$', create)

    def one(_request: Any, match: Any) -> Any:
        found = [r for r in data.rules if r['rule_id'] == match.group(1)]
        if not found:
            return (404, {'detail': 'This rule was not found. It may have been removed.'})
        return found[0]

    stub.on('GET', r'/library/exclusions/(rule-[0-9]+)$', one)

    def patch(request: Any, match: Any) -> Any:
        r = data.rule(match.group(1))
        body = request.post_data_json
        if body['expected_revision'] != r['revision']:
            return (
                409,
                {'detail': f'The rule for {r["subject_label"]} was changed since you opened it.'},
            )
        for key in ('level', 'enabled'):
            if body.get(key) is not None:
                r[key] = body[key]
        if 'note' in body:
            r['note'] = body['note']
        r['revision'] += 1
        return r

    stub.on('PATCH', r'/library/exclusions/(rule-[0-9]+)$', patch)

    def remove(_request: Any, match: Any) -> Any:
        r = data.rule(match.group(1))
        data.rules.remove(r)
        return op_response(r['n_excluded'], data.op('delete', r))

    stub.on('DELETE', r'/library/exclusions/(rule-[0-9]+)$', remove)

    def coverage(_request: Any, match: Any) -> Any:
        r = data.rule(match.group(1))
        waiting = data.coverage_waiting.get(r['rule_id'], r['n_waiting'])
        return {
            'n_excluded': r['n_excluded'],
            'n_candidates': r['n_candidates'],
            'n_reviewed': 2,
            'n_waiting_faces': waiting,
            'waiting_note': None,
            'identity_note': None,
            'last_sweep_at': LAST_SWEEP_AT if r['subject_kind'] == 'person' else None,
            'last_sweep_state': 'done' if r['subject_kind'] == 'person' else None,
            'thresholds': {'t_exclude': 0.42, 't_review': 0.5}
            if r['subject_kind'] == 'person'
            else {},
            'audit': [audit_row(22), audit_row(23, sweep_state='failed')]
            if r['subject_kind'] == 'person'
            else [],
        }

    stub.on('GET', r'/library/exclusions/(rule-[0-9]+)/coverage$', coverage)

    def sweep(_request: Any, match: Any) -> Any:
        data.sweeps.append(match.group(1))
        return {
            'kind': 'library_exclusion_sweep',
            'kind_label': 'Search for more photos',
            'id': f'job-sweep-{len(data.sweeps)}',
            'label': 'Search again',
            'started_at': None,
        }

    stub.on('POST', r'/library/exclusions/(rule-[0-9]+)/sweep$', sweep)
    stub.on(
        'GET',
        r'/jobs/(job-sweep-\d+)$',
        lambda _r, m: job(m.group(1), 'completed', kind='library_exclusion_sweep'),
    )

    def candidate_page(request: Any, match: Any) -> Any:
        return _counted(data.candidates.get(match.group(1), []), 'photos', _query(request))

    stub.on('GET', r'/library/exclusions/(rule-[0-9]+)/candidates$', candidate_page)

    def decide(request: Any, match: Any) -> Any:
        body = request.post_data_json
        rule_id = match.group(1)
        data.decisions.append({'rule_id': rule_id, **body})
        left = data.candidates.get(rule_id, [])
        gone = [c for c in left if c['image_id'] in body['image_ids']]
        data.candidates[rule_id] = [c for c in left if c not in gone]
        data.rule(rule_id)['n_candidates'] = len(data.candidates[rule_id])
        return op_response(len(gone), data.op('decide', (rule_id, gone)))

    stub.on('POST', r'/library/exclusions/(rule-[0-9]+)/candidates/decide$', decide)

    def reset(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        data.resets.append(body)
        if body['dry_run']:
            return {'dry_run': True, 'n_rules_deleted': len(data.rules)}
        if body['confirm_count'] != len(data.rules):
            return (
                409,
                {'detail': f'Confirm the count: {len(data.rules)} rules would be removed.'},
            )
        n = len(data.rules)
        data.rules.clear()
        return {'dry_run': False, 'n_rules_deleted': n}

    stub.on('POST', r'/library/exclusions/reset$', reset)

    def undo(_request: Any, match: Any) -> Any:
        kind, payload = data.ops[match.group(1)]
        if kind == 'delete':
            data.rules.append(payload)
        else:
            rule_id, gone = payload
            data.candidates[rule_id] = [*gone, *data.candidates.get(rule_id, [])]
            data.rule(rule_id)['n_candidates'] = len(data.candidates[rule_id])
        return {'dry_run': False, 'n_media': 0, 'samples': [], 'op_id': None, 'job_id': None}

    stub.on('POST', r'/library/operations/(op-excl-[0-9]+)/undo$', undo)
    serve_pickers(stub, data)
    return data


def serve_pickers(stub: Any, data: ExclusionData) -> None:
    """The lists of the rule form's pickers, the library settings and the holidays."""

    def facets(_request: Any, _match: Any) -> Any:
        values = [{'value': c, 'label': c, 'count': n} for c, n in CLASSES]
        return {'fields': {'class_name': values}}

    stub.on('GET', r'/library/facets$', facets)

    def places(request: Any, _match: Any) -> Any:
        rows = [
            {'key': f'country:{c}', 'name': n, 'photo_count': k, 'cover_url': None}
            for c, n, k in COUNTRIES
        ]
        return {**_counted(rows, 'places', _query(request)), 'level': 'country'}

    stub.on('GET', r'/library/places$', places)

    def albums(request: Any, _match: Any) -> Any:
        rows = [
            {
                'album_id': a,
                'kind': 'manual',
                'title': t,
                'description': None,
                'cover_url': None,
                'sort': 'position',
                'member_count': n,
                'revision': 1,
            }
            for a, t, n in ALBUMS
        ]
        return _counted(rows, 'albums', _query(request))

    stub.on('GET', r'/library/albums$', albums)

    def holidays(_request: Any, _match: Any) -> Any:
        country = data.holiday_country
        return {
            'country': country,
            'subdivision': None,
            'holidays': [{'date': d, 'name': n} for d, n in HOLIDAYS] if country else [],
        }

    stub.on('GET', r'/library/holidays$', holidays)

    def settings(_request: Any, _match: Any) -> Any:
        return data.settings

    stub.on('GET', r'/library/settings$', settings)

    def patch_settings(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        if body['expected_revision'] != data.settings['revision']:
            return (409, {'detail': 'The library settings were changed since you opened them.'})
        data.settings.update({k: v for k, v in body.items() if k != 'expected_revision'})
        data.settings['revision'] += 1
        return data.settings

    stub.on('PATCH', r'/library/settings$', patch_settings)


def serve_excluded_viewer(stub: Any, excluded_by: list[dict[str, Any]]) -> Viewer:
    """The photo viewer's reads, with every photo covered by `excluded_by` rules."""
    viewer = serve_viewer(stub)

    def detail(_request: Any, match: Any) -> Any:
        return {**viewer.detail(match.group(1)), 'excluded_by': excluded_by}

    stub.on('GET', r'/library/photos/([^/]+)$', detail)
    # the notice and the info section read the served words once, away from the rules list
    stub.on(
        'GET', r'/library/exclusions$', lambda _request, _match: {'rules': [], 'options': OPTIONS}
    )
    return viewer
