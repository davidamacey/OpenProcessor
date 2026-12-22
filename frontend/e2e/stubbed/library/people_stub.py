"""Stub data for the people screens: fictional people, their faces drawn as small cartoon
pictures (no real face is ever used), and the people routes of `contracts/ts/libraryWire.ts`
(`src/schemas/curation/library_people.py`) with the state they change.

`serve_people(stub)` serves the library shell (`stub_data.serve_library`) and the people routes;
it returns the `PeopleData` a test reads to know what is on screen and what was written. A
test overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The shared library stub sits beside this file; the audit loads this module as `library.people_stub`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.contract import job
from fixtures.wire import library_model
from stub_data import (
    LIBRARY_PREFIX,
    Library,
    buckets,
    months,
    photos_page,
    serve_library,
    serve_writes,
)


NAMES = (
    'Ana',
    'Bruno',
    None,
    'Carla',
    'Diego',
    None,
    'Elena',
    'Farid',
    'Grace',
    None,
    'Hugo',
    'Ines',
)
BACKGROUNDS = ('#dbe7f3', '#f3e3d3', '#e1efdc', '#efdcec', '#f1ecd0', '#d9ecee')
SKINS = ('#f1c9a5', '#d9a67a', '#a8714a', '#7a4e2d', '#f6d9bf', '#c68b5e')
HAIRS = ('#2b2118', '#5a3a1e', '#a9742c', '#c9c2b8', '#1a1a1f', '#8a3b22')
KEPT_SENTENCE = '5 photos stay as training data of the models of cars and vans.'


def face_svg(person_index: int, face_index: int) -> str:
    """A drawn face: the person's skin and hair stay the same across their faces, the
    background and the tilt of the head change from face to face."""
    skin = SKINS[person_index % len(SKINS)]
    hair = HAIRS[(person_index * 5 + 1) % len(HAIRS)]
    bg = BACKGROUNDS[(person_index + face_index) % len(BACKGROUNDS)]
    tilt = ((face_index * 7) % 13) - 6
    eye = 36 + (person_index % 3)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="320" height="320">'
        f'<rect width="100" height="100" fill="{bg}"/>'
        f'<ellipse cx="50" cy="104" rx="38" ry="26" fill="#5b6b85"/>'
        f'<g transform="rotate({tilt} 50 52)">'
        f'<ellipse cx="50" cy="50" rx="24" ry="29" fill="{skin}"/>'
        f'<path d="M26 46 C24 18 76 14 74 46 C66 30 36 30 26 46 Z" fill="{hair}"/>'
        f'<circle cx="{eye + 1}" cy="52" r="2.6" fill="#2a2a2a"/>'
        f'<circle cx="{100 - eye - 1}" cy="52" r="2.6" fill="#2a2a2a"/>'
        '<path d="M41 66 Q50 73 59 66" stroke="#7a3b3b" stroke-width="2.4" fill="none" '
        'stroke-linecap="round"/>'
        '</g></svg>'
    )


@dataclass
class Face:
    id: str
    person_index: int
    image_id: str
    state: str  # confirmed | assigned | suggested | unassigned
    score: float


@dataclass
class Person:
    id: str
    index: int
    name: str | None
    photo_count: int
    faces: list[Face]
    hidden: bool = False
    revision: int = 1
    cover_face_id: str | None = None
    birth: dict[str, int | None] | None = None
    # What the knowledge graph serves of the person: `PersonRelationFact` and `GroupFact` rows.
    often_with: list[dict[str, Any]] = field(default_factory=list)
    groups: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PeopleData:
    """What `serve_people` serves and what the screens changed."""

    people: dict[str, Person]
    forgotten: list[str] = field(default_factory=list)
    ops: dict[str, tuple[str, str, list[tuple[str, str]]]] = field(default_factory=dict)
    grouping_runs: int = 0
    kept_photos: int = 0
    next_op: int = 1
    bulk_writes: list[tuple[str, str, int, dict[str, Any]]] = field(default_factory=list)
    moves: dict[str, tuple[str, list[Face]]] = field(default_factory=dict)
    undone: list[str] = field(default_factory=list)
    next_person: int = 100

    def person(self, name: str) -> Person:
        return next(p for p in self.people.values() if p.name == name)

    def faces_of(self, person_id: str, states: tuple[str, ...]) -> list[Face]:
        return [f for f in self.people[person_id].faces if f.state in states]


def person_id(index: int) -> str:
    return f'person-{index:03d}'


def make_people(n_people: int, faces_per: int, suggested: int) -> dict[str, Person]:
    out: dict[str, Person] = {}
    for i in range(n_people):
        pid = person_id(i)
        name = NAMES[i] if i < len(NAMES) else (None if i % 3 == 2 else f'Guest {i}')
        faces = []
        for j in range(faces_per + suggested):
            state = (
                'suggested' if j >= faces_per else 'confirmed' if j < faces_per // 2 else 'assigned'
            )
            faces.append(Face(f'face-{i}-{j}', i, f'p202406-{j:05d}', state, 0.97 - j * 0.004))
        out[pid] = Person(pid, i, name, max(3, 420 - i * 23), faces)
    return out


def relation(other: Person, n_days: int, last_date: str | None = '2026-06-14') -> dict[str, Any]:
    """One served `PersonRelationFact`: `other` is often with the person of the page."""
    return {
        'person_id': other.id,
        'name': other.name,
        'n_days': n_days,
        'last_date': last_date,
    }


def group_of(members: list[Person], n_days: int) -> dict[str, Any]:
    """One served `GroupFact`; the graph serves every member, the person of the page too."""
    return {
        'group_id': 'grp-' + '-'.join(m.id for m in members),
        'members': [{'person_id': m.id, 'name': m.name} for m in members],
        'n_days': n_days,
    }


def face_url(face_id: str) -> str:
    return f'{LIBRARY_PREFIX}/library/faces/{face_id}/thumbnail'


def card(p: Person) -> dict[str, Any]:
    cover = p.cover_face_id or (p.faces[0].id if p.faces else None)
    return {
        'person_id': p.id,
        'name': p.name,
        'hidden': p.hidden,
        'photo_count': p.photo_count,
        'cover_url': face_url(cover) if cover else None,
    }


STUB_YEAR = 2026
SENTENCE_NO_SUCH_DAY = 'That month has no such day. Check the day and the month.'
SENTENCE_FUTURE_BIRTH = 'A birth date cannot be in the future.'
DAYS_IN_MONTH = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def age_of(birth: dict[str, int | None] | None) -> int | None:
    """The age the server would serve: whole years, none without a year."""
    if not birth or birth.get('year') is None:
        return None
    return STUB_YEAR - int(birth['year'])  # type: ignore[arg-type]


def birth_refusal(birth: dict[str, int | None]) -> str | None:
    """The sentence the server answers a bad date with (422), or None when it is fine."""
    month, day, year = birth['month'], birth['day'], birth['year']
    if not 1 <= month <= 12 or not 1 <= day <= DAYS_IN_MONTH[month - 1]:
        return SENTENCE_NO_SUCH_DAY
    if year is not None and year > STUB_YEAR:
        return SENTENCE_FUTURE_BIRTH
    return None


def full(p: Person) -> dict[str, Any]:
    return {
        **card(p),
        'face_count': sum(1 for f in p.faces if f.state in ('confirmed', 'assigned')),
        'suggested_count': sum(1 for f in p.faces if f.state == 'suggested'),
        'state': 'named' if p.name else 'unnamed',
        'revision': p.revision,
        'birth_date': p.birth,
        'age_years': age_of(p.birth),
        'often_with': p.often_with,
        'groups': p.groups,
    }


def face_card(f: Face) -> dict[str, Any]:
    return {
        'face_id': f.id,
        'image_id': f.image_id,
        'thumbnail_url': face_url(f.id),
        'score': round(f.score, 3),
        'state': f.state,
        'quality': 0.9,
    }


def page(items: list[dict[str, Any]], query: dict[str, list[str]], key: str) -> dict[str, Any]:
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


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def _order(people: list[Person], sort: str) -> list[Person]:
    if sort == 'name':
        return sorted(people, key=lambda p: (p.name is None, (p.name or '').lower()))
    if sort == 'recent':
        return sorted(people, key=lambda p: -p.index)
    return sorted(people, key=lambda p: -p.photo_count)


def serve_people(
    stub: Any,
    n_people: int = 14,
    faces_per: int = 24,
    suggested: int = 7,
    kept_photos: int = 0,
) -> PeopleData:
    """Serve a library with people: the shell and the Photos timeline, the people list, a
    person and their faces and suggestions, every write, the grouping status, and the face
    pictures."""
    serve_library(stub, total=1204, n_months=24)
    data = PeopleData(make_people(n_people, faces_per, suggested), kept_photos=kept_photos)
    serve_writes(stub, Library(months(1204, 24)))

    def thumbnail(_request: Any, match: Any) -> Any:
        indexes = match.group(1).split('-')
        return (200, face_svg(int(indexes[1]), int(indexes[2])), 'image/svg+xml')

    stub.on('GET', r'/library/faces/(face-[0-9]+-[0-9]+)/thumbnail$', thumbnail)

    def listing(request: Any, _match: Any) -> Any:
        q = _query(request)
        shown = list(data.people.values())
        if q.get('include_hidden', ['false'])[0] != 'true':
            shown = [p for p in shown if not p.hidden]
        named = q.get('named', [None])[0]
        if named is not None:
            shown = [p for p in shown if bool(p.name) == (named == 'true')]
        ordered = _order(shown, q.get('sort', ['photos'])[0])
        return page([card(p) for p in ordered], q, 'people')

    stub.on('GET', r'/library/people(\?|$)', listing)

    def one(_request: Any, match: Any) -> Any:
        pid = match.group(1)
        if pid not in data.people:
            return (
                404,
                {'detail': 'This person was not found. They may have been merged or forgotten.'},
            )
        return full(data.people[pid])

    stub.on('GET', r'/library/people/(person-[0-9]+)$', one)

    def patch(request: Any, match: Any) -> Any:
        p = data.people[match.group(1)]
        body = request.post_data_json
        if body['expected_revision'] != p.revision:
            return (
                409,
                {'detail': f'{p.name or "This person"} was changed since you opened this page.'},
            )
        if body.get('name') is not None:
            p.name = body['name']
        if body.get('hidden') is not None:
            p.hidden = body['hidden']
        if body.get('cover_face_id') is not None:
            p.cover_face_id = body['cover_face_id']
        if 'birth_date' in body:
            if body['birth_date'] is not None:
                refusal = birth_refusal(body['birth_date'])
                if refusal:
                    return (422, {'detail': refusal})
            p.birth = body['birth_date']
        p.revision += 1
        return full(p)

    stub.on('PATCH', r'/library/people/(person-[0-9]+)$', patch)

    def faces(request: Any, match: Any) -> Any:
        q = _query(request)
        want = q.get('state', [None])[0]
        states = (want,) if want else ('confirmed', 'assigned')
        items = [face_card(f) for f in data.faces_of(match.group(1), states)]
        return page(items, q, 'faces')

    stub.on('GET', r'/library/people/(person-[0-9]+)/faces$', faces)

    def suggestions(request: Any, match: Any) -> Any:
        items = [face_card(f) for f in data.faces_of(match.group(1), ('suggested',))]
        return page(items, _query(request), 'faces')

    stub.on('GET', r'/library/people/(person-[0-9]+)/suggestions$', suggestions)

    def chosen(person: Person, body: dict[str, Any]) -> list[Face]:
        """The faces a bulk act names: its ids, or the list read now less the faces turned off."""
        if body.get('face_ids') is not None:
            return [f for f in person.faces if f.id in body['face_ids']]
        select = body['select']
        states = (
            ('suggested',)
            if select['source'] == 'suggestions'
            else (select['state'],)
            if select.get('state')
            else ('confirmed', 'assigned')
        )
        off = set(select.get('except_face_ids') or [])
        return [f for f in person.faces if f.state in states and f.id not in off]

    def judge(request: Any, match: Any) -> Any:
        pid, verdict = match.group(1), match.group(2)
        body = request.post_data_json
        person = data.people[pid]
        faces_named = chosen(person, body)
        written = [f for f in faces_named if not (verdict == 'confirm' and f.state == 'confirmed')]
        answer = {
            'n_faces': len(written),
            'n_photos': len(written),
            'n_skipped': len(faces_named) - len(written),
            'dry_run': body.get('dry_run', False),
            'person_id': pid,
            'op_id': None,
        }
        if body.get('dry_run') or not written:
            return answer
        if body.get('select') is not None and body.get('expected_count') != len(faces_named):
            return (409, {'detail': 'The list changed since you looked.'})
        data.bulk_writes.append((verdict, pid, len(written), body))
        before = [(f.id, f.state) for f in written]
        for f in written:
            f.state = 'confirmed' if verdict == 'confirm' else 'unassigned'
        op = f'op-people-{data.next_op}'
        data.next_op += 1
        data.ops[op] = (verdict, pid, before)
        return {**answer, 'op_id': op}

    stub.on('POST', r'/library/people/(person-[0-9]+)/faces/(confirm|reject)$', judge)

    def move(request: Any, match: Any) -> Any:
        pid = match.group(1)
        body = request.post_data_json
        person, target = data.people[pid], data.people[body['into_person_id']]
        named = chosen(person, body)
        answer = {
            'n_faces': len(named),
            'n_photos': len(named),
            'n_skipped': 0,
            'dry_run': body.get('dry_run', False),
            'person_id': target.id,
            'op_id': None,
        }
        if body.get('dry_run') or not named:
            return answer
        if body.get('select') is not None and body.get('expected_count') != len(named):
            return (409, {'detail': 'The list changed since you looked.'})
        data.bulk_writes.append(('move', pid, len(named), body))
        before = [(f.id, f.state) for f in named]
        for f in named:
            person.faces.remove(f)
            f.state = 'confirmed'
            target.faces.append(f)
        op = f'op-people-{data.next_op}'
        data.next_op += 1
        data.ops[op] = ('move', pid, before)
        data.moves[op] = (target.id, list(named))
        return {**answer, 'op_id': op}

    stub.on('POST', r'/library/people/(person-[0-9]+)/faces/move$', move)

    def undo(_request: Any, match: Any) -> Any:
        verdict, pid, before = data.ops[match.group(1)]
        if verdict == 'move':
            target_id, moved = data.moves[match.group(1)]
            data.people[target_id].faces = [
                f for f in data.people[target_id].faces if f not in moved
            ]
            data.people[pid].faces.extend(moved)
        states = dict(before)
        for f in data.people[pid].faces:
            if f.id in states:
                f.state = states[f.id]
        data.undone.append(match.group(1))
        return {'dry_run': False, 'n_media': 0, 'samples': [], 'op_id': None, 'job_id': None}

    stub.on('POST', r'/library/operations/(op-people-[0-9]+)/undo$', undo)

    def merge(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        into = data.people[body['into_person_id']]
        for pid in body['person_ids']:
            other = data.people.pop(pid)
            into.faces.extend(other.faces)
            into.photo_count += other.photo_count
        into.revision += 1
        return full(into)

    stub.on('POST', r'/library/people/merge$', merge)

    def split(request: Any, match: Any) -> Any:
        body = request.post_data_json
        old = data.people[match.group(1)]
        moved = [f for f in old.faces if f.id in body['face_ids']]
        old.faces = [f for f in old.faces if f.id not in body['face_ids']]
        index = data.next_person
        data.next_person += 1
        fresh = Person(
            person_id(index), index, body.get('new_name'), max(1, len(moved) // 2), moved
        )
        data.people[fresh.id] = fresh
        old.revision += 1
        return {'person': full(old), 'new_person': full(fresh)}

    stub.on('POST', r'/library/people/(person-[0-9]+)/split$', split)

    def forget(request: Any, match: Any) -> Any:
        body = request.post_data_json
        p = data.people[match.group(1)]
        n_faces = len(p.faces)
        kept = {
            'n_photos': data.kept_photos,
            'projects': [{'project': 'cars', 'n_photos': data.kept_photos}]
            if data.kept_photos
            else [],
            'sentence': KEPT_SENTENCE if data.kept_photos else '',
        }
        counts = {
            'dry_run': body['dry_run'],
            'n_faces': n_faces,
            'n_photos': p.photo_count,
            'n_rules': 1,
            'n_memories': 3,
            'kept_for_models': kept,
            'job_id': None if body['dry_run'] else 'job-forget-1',
        }
        if body['dry_run']:
            return counts
        if body.get('confirm_count') != n_faces:
            return (409, {'detail': f'Confirm the count: {n_faces} faces would be erased.'})
        del data.people[p.id]
        data.forgotten.append(p.id)
        return counts

    stub.on('POST', r'/library/people/(person-[0-9]+)/forget$', forget)

    def status(_request: Any, _match: Any) -> Any:
        total = sum(len(p.faces) for p in data.people.values())
        return {
            'last_run_at': '2026-11-20T09:00:00Z',
            'faces_total': total,
            'faces_total_capped': False,
            'faces_unassigned': 140,
            'faces_unassigned_capped': False,
            'faces_unassigned_unknown': False,
            'thresholds': {'assign': 0.62, 'suggest': 0.5},
            'model': 'arcface',
        }

    stub.on('GET', r'/library/people/grouping/status$', status)

    # Nothing waits: no banner. The chapter 9 stub (`viewer9_stub`) serves counts that wait.
    stub.on(
        'GET',
        r'/library/people/review_counts$',
        library_model(
            'ReviewCounts',
            unnamed_people=0,
            unnamed_people_capped=False,
            unnamed_people_unknown=False,
            review_faces=0,
            review_faces_capped=False,
            review_faces_unknown=False,
            review_person_id=None,
            unassigned_faces=0,
            unassigned_faces_capped=False,
            unassigned_faces_unknown=False,
        ),
    )

    def run(_request: Any, _match: Any) -> Any:
        data.grouping_runs += 1
        return {
            'kind': 'library_people_group',
            'kind_label': 'Face grouping',
            'id': f'job-group-{data.grouping_runs}',
            'label': 'Group new faces',
            'started_at': None,
        }

    stub.on('POST', r'/library/people/grouping/runs$', run)
    stub.on(
        'GET',
        r'/jobs/(job-group-\d+)$',
        lambda _r, m: job(m.group(1), 'completed', kind='library_people_group'),
    )

    # A person's photos are the timeline narrowed by the `person` filter.
    def person_library(query: dict[str, list[str]]) -> Library | None:
        ids = query.get('person')
        if not ids:
            return None
        p = data.people.get(ids[0])
        return Library(
            months(p.photo_count, min(3, max(1, p.photo_count))) if p and p.photo_count else []
        )

    def timeline_buckets(request: Any, _match: Any) -> Any:
        lib = person_library(_query(request))
        if lib is None:
            return buckets(Library(months(1204, 24)))
        return buckets(lib)

    def timeline_photos(request: Any, _match: Any) -> Any:
        q = _query(request)
        lib = person_library(q) or Library(months(1204, 24))
        return photos_page(lib, q)

    stub.on('GET', r'/library/timeline/buckets$', timeline_buckets)
    stub.on('GET', r'/library/timeline/photos$', timeline_photos)
    return data
