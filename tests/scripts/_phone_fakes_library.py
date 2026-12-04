"""The library routes the exclusion and compare rows call, added to the feed stand-in (lane EK16).

A person has photos; a free face sits on some other photos. ``confirm`` gives a free face to the person, a hide rule
withholds the person's photos (a delete line, a 410 on the phone media routes), annotations hide photos and trash
withholds the trashed ones. ``leak_media`` and ``skip_delete_lines`` are the two bugs the rows must catch.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from tests.scripts._phone_fakes import FakePhoneServer


PERSON = 'person-1'
RULE = 'rule-1'


class FakeLibrary(FakePhoneServer):
    def __init__(self, n_photos: int = 60, person_photos: int = 6, free_faces: int = 8) -> None:
        super().__init__()
        for i in range(n_photos):
            self.add_photo(f'img{i:03d}')
        self.person_photos = {f'img{i:03d}' for i in range(person_photos)}
        self.free_faces = {
            f'img{i:03d}': f'face-{i:03d}' for i in range(person_photos, person_photos + free_faces)
        }
        self.rule: set[str] | None = None
        self.trashed: set[str] = set()
        self.by_hand: set[str] = set()
        self.leak_media = False
        self.skip_delete_lines = False
        self.has_people = True
        self.prune_sets_floor = True  # stands in for the operator's prune command
        self.erased: set[str] = set()
        self.restore_lag = 0  # feed reads that pass before a deleted rule's photos come back
        self.restoring: list[str] = []
        self.lag_left = 0
        self.confirms: dict[
            str, dict[str, str]
        ] = {}  # op_id -> {image_id: face_id} of a live confirm

    def set_hidden(self, image_id: str, hidden: bool) -> None:
        if not hidden:
            self.unhide(image_id)
        elif self.skip_delete_lines:
            self.hidden.add(image_id)  # the library hides it; the feed says nothing
        else:
            self.hide(image_id)

    def restore(self) -> None:
        for image_id in self.restoring:
            self.set_hidden(image_id, False)
        self.restoring = []

    def stream(self, body: dict[str, Any]) -> httpx.Response:
        if self.restoring:
            if self.lag_left <= 0:
                self.restore()
            self.lag_left -= 1
        return super().stream(body)

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix('/curation/projects/p/library')
        body = json.loads(request.content) if request.content else {}
        for route in (self.people, self.photos_route, self.rules, self.trash, self.media):
            answer = route(path, request.method, body)
            if answer is not None:
                return answer
        if request.url.path.endswith('/jobs/job-1'):
            return httpx.Response(200, json={'status': 'completed'})
        return super().handler(request)

    def people(self, path: str, method: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == '/people':
            return httpx.Response(
                200, json={'people': [{'person_id': PERSON}] if self.has_people else []}
            )
        if re.fullmatch(r'/people/(.+)/photos', path):
            tiles = [self.photos[i] for i in sorted(self.person_photos) if i not in self.hidden]
            return httpx.Response(200, json={'photos': tiles, 'next_cursor': None})
        if re.fullmatch(r'/people/(.+)/faces/confirm', path):
            by_face = {f: i for i, f in self.free_faces.items()}
            given: dict[str, str] = {}
            for face in body['face_ids']:
                self.person_photos.add(by_face[face])
                given[by_face[face]] = face
                self.free_faces.pop(by_face[face])
            op_id = f'op-confirm-{len(self.confirms)}'
            self.confirms[op_id] = given
            return httpx.Response(200, json={'n_faces': len(body['face_ids']), 'op_id': op_id})
        if (m := re.fullmatch(r'/operations/(op-confirm-\d+)/undo', path)) and method == 'POST':
            for image_id, face in self.confirms.pop(m.group(1)).items():
                self.person_photos.discard(image_id)
                self.free_faces[image_id] = face
            return httpx.Response(200, json={'n_faces': 1})
        return None

    def photos_route(self, path: str, method: str, body: dict[str, Any]) -> httpx.Response | None:
        if method == 'GET' and (m := re.fullmatch(r'/photos/(img\d+)', path)):
            face = self.free_faces.get(m.group(1))
            return httpx.Response(
                200, json={'faces': [{'face_id': face, 'person_id': None}] if face else []}
            )
        if path == '/photos/annotations':
            for image_id in body['selection']['image_ids']:
                self.by_hand.add(image_id)
                self.set_hidden(image_id, bool(body['set'].get('hidden')))
            return httpx.Response(200, json={'n_photos': len(body['selection']['image_ids'])})
        if path == '/photos/trash':
            for image_id in body['selection']['image_ids']:
                self.trashed.add(image_id)
                self.set_hidden(image_id, True)
            return httpx.Response(200, json={'n_photos': len(body['selection']['image_ids'])})
        return None

    def rules(self, path: str, method: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == '/exclusions' and method == 'POST':
            self.rule = set(self.person_photos)
            for image_id in self.rule:
                self.set_hidden(image_id, True)
            return httpx.Response(201, json={'rule': {'rule_id': RULE}, 'sweep_job_id': None})
        if path == f'/exclusions/{RULE}' and method == 'DELETE':
            self.restoring = [
                i for i in self.rule or () if i not in self.trashed and i not in self.by_hand
            ]
            self.lag_left = self.restore_lag
            self.rule = None
            if not self.restore_lag:
                self.restore()
            return httpx.Response(200, json={'op_id': 'op'})
        return None

    def trash(self, path: str, method: str, body: dict[str, Any]) -> httpx.Response | None:
        if path != '/trash/empty':
            return None
        counts = {'n_photos': len(self.trashed), 'n_videos': 0, 'n_tracks': 0}
        if body['dry_run']:
            return httpx.Response(200, json={**counts, 'dry_run': True, 'job_id': None})
        self.erased |= self.trashed
        self.trashed = set()
        if self.prune_sets_floor:
            self.floor = self.xid + 1
        return httpx.Response(202, json={**counts, 'dry_run': False, 'job_id': 'job-1'})

    def media(self, path: str, method: str, body: dict[str, Any]) -> httpx.Response | None:
        if m := re.fullmatch(r'/phone/photos/(img\d+)/(thumbnail|preview|original)', path):
            if m.group(1) in self.hidden and not self.leak_media:
                return self.refuse(410, 'photo_withheld')
            return httpx.Response(200, content=b'bytes')
        return None
