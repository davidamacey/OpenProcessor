"""Stub data for the people, text and viewer screens of chapter 9: pinned people and the served
review counts, the lines of text of a photo with their boxes, the face a person draws and names,
the 360 flag and the motion note of a photo and the people settings. Shaped like the wire models of
`contracts/ts/libraryWire.ts`; the sentences are the stub's stand-ins for what the server serves.

`serve_viewer9(stub)` serves the viewer (`viewer_stub.serve_viewer`), the people routes
(`people_stub.serve_people`) and this module's routes on top of them, and returns the `Viewer9`
a test reads and changes. A test overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The UX audit loads this module as `library.viewer9_stub`; its siblings are imported by plain
# name, as pytest does for the tests of this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model
from people_stub import (
    Face,
    PeopleData,
    Person,
    birth_refusal,
    card as people_card,
    face_card,
    full as people_full,
    page as people_page,
    person_id,
    serve_people,
)
from stub_data import photo_id
from viewer_stub import Viewer, serve_viewer


SENTENCE_PIN_LIMIT = 'At most 2 people can be pinned. Unpin one first.'
SENTENCE_NO_VECTOR = 'Saved. This face has no match data, so it is not used to find more of {name}.'
SENTENCE_FACES_OFF_LIBRARY = 'Face recognition is off for this library.'
SENTENCE_FACES_OFF_SERVER = 'Face recognition is off for this server.'
SENTENCE_PURGE_WHILE_ON = (
    'Turn face recognition off for this library first, then remove the faces it found.'
)
SENTENCE_BOX_OUTSIDE = 'The box must lie inside the photo.'


def text_line(seq: int, text: str, box: list[float]) -> dict[str, Any]:
    x1, y1, x2, y2 = box
    return {
        'seq': seq,
        'text': text,
        'box': box,
        'polygon': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        'score': 0.97,
    }


# What a photo with text on it serves: a sign over two lines and a phone number.
SIGN_LINES = [
    text_line(0, 'Rua Augusta 24', [0.12, 0.2, 0.52, 0.29]),
    text_line(1, 'Lisboa, Portugal', [0.12, 0.31, 0.58, 0.4]),
    text_line(2, 'Tel +351 21 000 0000', [0.3, 0.62, 0.78, 0.72]),
]


@dataclass
class Viewer9:
    """What `serve_viewer9` serves and what the screens changed."""

    viewer: Viewer
    people: PeopleData
    # Pinned people in the order they were pinned; the list serves them first.
    pinned: list[str] = field(default_factory=list)
    max_pinned: int = 50
    review: dict[str, Any] = field(
        default_factory=lambda: {
            'unnamed_people': 18,
            'unnamed_people_capped': False,
            'unnamed_people_unknown': False,
            'review_faces': 25,
            'review_faces_capped': False,
            'review_faces_unknown': False,
            'review_person_id': None,
            'unassigned_faces': 140,
            'unassigned_faces_capped': False,
            'unassigned_faces_unknown': False,
        }
    )
    text: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    panorama: set[str] = field(default_factory=set)
    # The served refusal (`code` and `note`) of a photo whose motion clip was refused, by image id.
    motion: dict[str, dict[str, str]] = field(default_factory=dict)
    # The served HDR words (`hdr_kind`, `hdr_label`) and the phone's hints of a photo, by image id.
    hdr: dict[str, tuple[str, str]] = field(default_factory=dict)
    hints: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # What the engine finds inside a drawn box: False serves "no match data".
    engine_finds_face: bool = True
    drawn: list[dict[str, Any]] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=lambda: library_model('LibrarySettings'))
    next_face: int = 1
    next_op: int = 1
    # The sentence of the 409 `faces_off` every people route answers with while recognition is off.
    faces_off: str | None = None
    purges: list[dict[str, Any]] = field(default_factory=list)

    def turn_faces_off(self, *, server: bool = False) -> None:
        """Face recognition off for the library (the switch), or for the whole server."""
        if server:
            self.settings['faces_available'] = False
            self.faces_off = SENTENCE_FACES_OFF_SERVER
        else:
            self.settings['faces_enabled'] = False
            self.faces_off = SENTENCE_FACES_OFF_LIBRARY

    def refusal(self) -> tuple[int, dict[str, Any]] | None:
        """The served refusal of a people route while recognition is off, else None."""
        if self.faces_off is None:
            return None
        return (409, {'detail': {'error': 'faces_off', 'message': self.faces_off}})


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def _serve_people(stub: Any, v: Viewer9) -> None:
    data = v.people

    def card(p: Person) -> dict[str, Any]:
        return {**people_card(p), 'pinned': p.id in v.pinned}

    def listing(request: Any, _match: Any) -> Any:
        if refused := v.refusal():
            return refused
        q = _query(request)
        shown = list(data.people.values())
        if q.get('include_hidden', ['false'])[0] != 'true':
            shown = [p for p in shown if not p.hidden]
        named = q.get('named', [None])[0]
        if named is not None:
            shown = [p for p in shown if bool(p.name) == (named == 'true')]
        by_photos = sorted(shown, key=lambda p: -p.photo_count)
        if q.get('sort', ['photos'])[0] == 'name':
            by_photos = sorted(shown, key=lambda p: (p.name is None, (p.name or '').lower()))
        pinned = [data.people[i] for i in v.pinned if data.people[i] in shown]
        rest = [p for p in by_photos if p.id not in v.pinned]
        return people_page([card(p) for p in [*pinned, *rest]], q, 'people')

    def one(_request: Any, match: Any) -> Any:
        if refused := v.refusal():
            return refused
        pid = match.group(1)
        if pid not in data.people:
            return (404, {'detail': 'This person was not found. They may have been merged.'})
        return {**people_full(data.people[pid]), 'pinned': pid in v.pinned}

    def patch(request: Any, match: Any) -> Any:
        p = data.people[match.group(1)]
        body = request.post_data_json
        if body['expected_revision'] != p.revision:
            return (
                409,
                {'detail': f'{p.name or "This person"} was changed since you opened this.'},
            )
        if body.get('pinned') is not None:
            if body['pinned'] and p.id not in v.pinned:
                if len(v.pinned) >= v.max_pinned:
                    return (409, {'detail': SENTENCE_PIN_LIMIT})
                v.pinned.append(p.id)
            if not body['pinned'] and p.id in v.pinned:
                v.pinned.remove(p.id)
        if body.get('name') is not None:
            p.name = body['name']
        if body.get('hidden') is not None:
            p.hidden = body['hidden']
        if body.get('birth_date') is not None and birth_refusal(body['birth_date']):
            return (422, {'detail': birth_refusal(body['birth_date'])})
        p.revision += 1
        return one(request, match)

    stub.on('GET', r'/library/people(\?|$)', listing)
    stub.on('GET', r'/library/people/(person-[0-9]+)$', one)
    stub.on('PATCH', r'/library/people/(person-[0-9]+)$', patch)

    def review_counts(_request: Any, _match: Any) -> Any:
        return v.refusal() or v.review

    def suggestions(request: Any, match: Any) -> Any:
        if refused := v.refusal():
            return refused
        items = [face_card(f) for f in data.faces_of(match.group(1), ('suggested',))]
        return people_page(items, _query(request), 'faces')

    def purge(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        if v.faces_off is None:
            return (409, {'detail': {'error': 'faces_on', 'message': SENTENCE_PURGE_WHILE_ON}})
        n_faces = sum(len(p.faces) for p in data.people.values())
        n_photos = sum(p.photo_count for p in data.people.values())
        if not body['dry_run'] and body.get('confirm_count') != n_faces:
            return (
                409,
                {
                    'detail': {
                        'error': 'confirm_mismatch',
                        'message': f'There are now {n_faces} faces, not {body.get("confirm_count")}.',
                    }
                },
            )
        if not body['dry_run']:
            v.purges.append(body)
            data.people.clear()
        return {
            'dry_run': body['dry_run'],
            'n_faces': n_faces,
            'n_photos': n_photos,
            'n_rules': 0,
            'n_memories': 0,
            'kept_for_models': {'n_photos': 0, 'projects': [], 'sentence': ''},
            'job_id': None if body['dry_run'] else 'job-purge-1',
        }

    stub.on('GET', r'/library/people/review_counts$', review_counts)
    stub.on('GET', r'/library/people/(person-[0-9]+)/suggestions$', suggestions)
    stub.on('POST', r'/library/people/purge$', purge)


def _serve_text(stub: Any, v: Viewer9) -> None:
    def lines(_request: Any, match: Any) -> Any:
        image_id = match.group(1)
        return {'image_id': image_id, 'lines': v.text.get(image_id, [])}

    stub.on('GET', r'/library/photos/([^/]+)/text$', lines)


def _serve_photo(stub: Any, v: Viewer9) -> None:
    def detail(_request: Any, match: Any) -> Any:
        image_id = match.group(1)
        base = v.viewer.detail(image_id)
        return {
            **base,
            'has_text_lines': bool(v.text.get(image_id)),
            'panorama': 'equirectangular' if image_id in v.panorama else None,
            'motion': v.motion.get(image_id),
            'hdr_kind': v.hdr[image_id][0] if image_id in v.hdr else None,
            'hdr_label': v.hdr[image_id][1] if image_id in v.hdr else None,
            'phone_hints': v.hints.get(image_id, []),
        }

    stub.on('GET', r'/library/photos/([^/]+)$', detail)


def _serve_draw(stub: Any, v: Viewer9) -> None:
    def draw(request: Any, match: Any) -> Any:
        image_id = match.group(1)
        body = request.post_data_json
        x1, y1, x2, y2 = body['box']
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            return (422, {'detail': SENTENCE_BOX_OUTSIDE})
        if body.get('person_id'):
            person = v.people.people[body['person_id']]
        else:
            index = v.people.next_person
            v.people.next_person += 1
            person = Person(person_id(index), index, body['name'], 1, [])
            v.people.people[person.id] = person
        face_id = f'face-drawn-{v.next_face}'
        v.next_face += 1
        wire = {'face_id': face_id, 'box': body['box'], 'person_id': person.id, 'name': person.name}
        v.viewer.faces.setdefault(image_id, []).append(wire)
        person.faces.append(Face(face_id, person.index, image_id, 'confirmed', 1.0))
        op_id = f'op-draw-{v.next_op}'
        v.next_op += 1
        v.drawn.append({'image_id': image_id, 'face_id': face_id, 'op_id': op_id, **body})
        found = v.engine_finds_face
        return (
            200,
            {
                'face': wire,
                'person': {**people_card(person), 'pinned': person.id in v.pinned},
                'has_vector': found,
                'sentence': (
                    f'Face added to {person.name}.'
                    if found
                    else SENTENCE_NO_VECTOR.format(name=person.name)
                ),
                'op_id': op_id,
            },
        )

    def undo(_request: Any, match: Any) -> Any:
        op_id = match.group(1)
        gone = next(d for d in v.drawn if d['op_id'] == op_id)
        v.viewer.faces[gone['image_id']] = [
            f for f in v.viewer.faces[gone['image_id']] if f['face_id'] != gone['face_id']
        ]
        v.drawn.remove(gone)
        return {
            'dry_run': False,
            'n_media': 0,
            'samples': [],
            'op_id': None,
            'job_id': None,
            'sentence': 'Face removed.',
        }

    stub.on('POST', r'/library/photos/([^/]+)/faces$', draw)
    stub.on('POST', r'/library/operations/(op-draw-[0-9]+)/undo$', undo)


def _serve_settings(stub: Any, v: Viewer9) -> None:
    def read(_request: Any, _match: Any) -> Any:
        return v.settings

    def patch(request: Any, _match: Any) -> Any:
        body = dict(request.post_data_json)
        if body.pop('expected_revision') != v.settings['revision']:
            return (409, {'detail': 'The settings changed since you opened them. Reload.'})
        v.settings.update({k: val for k, val in body.items() if val is not None})
        v.settings['revision'] += 1
        return v.settings

    stub.on('GET', r'/library/settings$', read)
    stub.on('PATCH', r'/library/settings$', patch)


def serve_viewer9(stub: Any) -> Viewer9:
    """Serve the people and the viewer with chapter 9's reads and writes on top."""
    people = serve_people(stub)
    viewer = serve_viewer(stub)
    v = Viewer9(viewer, people)
    first = viewer.lib.months[0].key
    v.text[photo_id(first, 3)] = list(SIGN_LINES)
    _serve_people(stub, v)
    _serve_photo(stub, v)
    _serve_text(stub, v)
    _serve_draw(stub, v)
    _serve_settings(stub, v)
    return v
