"""The accounts, libraries and shares the rows run against, and ``--prepare`` that makes them (lane EK15).

Everything goes through the routes of chapter 13 (``/curation/admin/users``, ``/curation/auth/...``) and of this
chapter (INTERFACE section 11); the kit reads no database. The world is written to ``<work>/world.json`` (a
private scratch folder: it holds the generated passwords and the link addresses, never printed or logged).
"""

from __future__ import annotations

import json
import secrets
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _share_planted as planted, _share_wire as w
from scripts.bench._eval_api import refuse
from scripts.bench._test_password import generic_password
from src.utils.http_download import parse_retry_after


if TYPE_CHECKING:
    from collections.abc import Callable

    from scripts.bench._share_http import Answer, Caller

AUTH: Final = w.API + '/auth'
ADMIN: Final = w.API + '/admin'
PROJECTS: Final = w.API + '/projects'
BATCH: Final = 50
ACTIVE_WAIT_S: Final = 300.0
JOB_WAIT_S: Final = 1800.0
PROCESSED_WAIT_S: Final = 3600.0
POLL_S: Final = 3.0
PERSON_RULE_LEVELS: Final = {'person_block': 'block', 'person_hide': 'hide'}
NOT_PHOTOS_IN_LIBRARY: Final = ('video', 'dedupe_erased')
VIDEO_SUFFIXES: Final = frozenset({'.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi'})
REDEEM_TRIES: Final = 5
RETRY_DEFAULT_S: Final = 30.0
RETRY_MAX_S: Final = 120.0
BUSY_RETRIES: Final = 5
PEOPLE: Final = (  # account name -> role; the first three are the gate's accounts, the rest fill the matrix
    ('partner', 'user'), ('family', 'user'), ('viewer', 'user'), ('contributor', 'user'), ('editor', 'user'),
    ('member', 'user'), ('stranger', 'user'), ('admin2', 'admin'), ('other', 'user'), ('disabled', 'user'),
    ('doomed', 'user'),
)  # fmt: skip
PROJECT_SLUGS: Final = {
    'main': 'ek15-main', 'faces_a': 'ek15-faces-a', 'faces_b': 'ek15-faces-b', 'doomed': 'ek15-doomed',
    'other': 'ek15-other',
}  # fmt: skip
# The sentence of a set of shares: what the row says it needs.
NEEDS_PREPARE: Final = 'run --prepare first: no world.json in --work'


@dataclass
class World:
    accounts: dict[str, dict[str, str]] = field(
        default_factory=dict
    )  # name -> email, password, user_id
    projects: dict[str, str] = field(default_factory=dict)  # role -> slug
    ids: dict[str, Any] = field(default_factory=dict)
    links: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )  # option set -> link_id, address, password
    public_url: str = ''

    def save(self, work: Path) -> None:
        path = work / 'world.json'
        path.write_text(json.dumps(asdict(self), indent=1))
        path.chmod(0o600)

    @classmethod
    def load(cls, work: Path) -> World:
        path = work / 'world.json'
        if not path.exists():
            refuse(NEEDS_PREPARE)
        return cls(**json.loads(path.read_text()))

    def lib(self, role: str = 'main') -> str:
        return f'{w.API}/projects/{self.projects[role]}/library'


class StepError(RuntimeError):
    """A route the kit needs answered something else: the status, the code and the route, never a body."""


def need(a: Answer, what: str, ok: tuple[int, ...] = (200, 201, 202, 204)) -> Answer:
    if a.status not in ok:
        raise StepError(f'{what} answered {a.status} {a.code or ""}')
    return a


def sign_in(front: Caller, name: str, email: str, password: str) -> Caller:
    c = front.clone(name)
    need(
        c.send('POST', f'{AUTH}/login', json={'email': email, 'password': password}),
        f'sign-in of {name}',
    )
    return c


def step_up(c: Caller, password: str) -> None:
    need(c.send('POST', f'{AUTH}/reauth', json={'password': password}), 'step-up')


def retry_after_s(a: Answer) -> float:
    """The wait a 429 asks for (``Retry-After`` in seconds), within the bounds of one retry."""
    asked = parse_retry_after(a.headers.get('retry-after', ''), http_date=False)
    return min(RETRY_DEFAULT_S if asked is None else asked, RETRY_MAX_S)


def redeem(
    front: Caller,
    name: str,
    link: str,
    password: str,
    sleep: Callable[[float], None] = time.sleep,
) -> Caller:
    """Set the password of a setup link. The limiter throttles redemptions: a 429 waits as long as its
    ``Retry-After`` says (bounded) and tries again, at most :data:`REDEEM_TRIES` times."""
    token = link.rstrip('/').rsplit('/', 1)[-1].split('#')[-1].split('?')[0]
    c = front.clone(name)
    path = f'{AUTH}/setup/{token}/password'
    a = c.send('POST', path, json={'password': password})
    for _ in range(REDEEM_TRIES - 1):
        if a.status != w.HTTP_TOO_MANY:
            break
        sleep(retry_after_s(a))
        a = c.send('POST', path, json={'password': password})
    need(a, f'setup of {name}')
    return c


def new_password() -> str:
    return secrets.token_urlsafe(24)


def add_person(
    world: World, front: Caller, admin: Caller, owner_password: str, name: str, role: str
) -> Caller:
    """A person made through the admin route (the owner steps up first), set up with a password of the kit's own."""
    step_up(admin, owner_password)
    email = f'{name}-{uuid.uuid4().hex[:6]}@example.test'
    made = need(
        admin.send('POST', f'{ADMIN}/users', json={'email': email, 'display_name': name, 'role': role}),
        f'creating {name}',
    )  # fmt: skip
    password = generic_password()
    c = redeem(front, name, str(made.pick('setup_link')), password)
    me = need(c.send('GET', f'{AUTH}/session'), f'session of {name}')
    world.accounts[name] = {
        'email': email,
        'password': password,
        'user_id': str((me.json() or {})['user']['user_id']),
    }
    return c


def make_project(owner: Caller, slug: str) -> bool:
    """Create library ``slug`` and wait until it is active; False when it already exists (a kept library is reused)."""
    listed = need(
        owner.send('GET', f'{PROJECTS}?limit=200&include_archived=true'), 'project list'
    ).json()['projects']
    if any(p['slug'] == slug for p in listed):
        return False
    need(owner.send('POST', PROJECTS, json={'slug': slug, 'display_name': slug, 'kind': 'library'},
                    headers={'Idempotency-Key': str(uuid.uuid4())}), f'creating {slug}')  # fmt: skip
    deadline = time.monotonic() + ACTIVE_WAIT_S
    while time.monotonic() < deadline:
        rows = need(owner.send('GET', f'{PROJECTS}?limit=200'), 'project list').json()['projects']
        status = next((p['status'] for p in rows if p['slug'] == slug), None)
        if status == 'active':
            return True
        if status not in (None, 'building'):
            raise StepError(f'project {slug} is {status}')
        time.sleep(POLL_S)
    raise StepError(f'project {slug} did not become active in {ACTIVE_WAIT_S:.0f} s')


def upload(owner: Caller, slug: str, folder: Path, names: list[str]) -> dict[str, str]:
    """``{file name: image_id}`` of the files sent through the front's upload route, 50 at a time; a duplicate names
    the photo the library holds. A file the library refuses is left out (the caller counts what is missing)."""
    ids: dict[str, str] = {}
    for i in range(0, len(names), BATCH):
        files = [
            ('images', (n, (folder / n).read_bytes(), 'application/octet-stream'))
            for n in names[i : i + BATCH]
        ]
        a = need(
            owner.send('POST', f'{PROJECTS}/{slug}/ingest/upload', files=files, timeout=900),
            f'upload to {slug}',
        )
        for r in (a.json() or {}).get('results', []):
            if r.get('image_id') and r.get('status') in ('success', 'duplicate'):
                ids[str(r.get('source_identifier'))] = r['image_id']
    return ids


def photo_count(uploaded: dict[str, str]) -> int:
    """The distinct photos among the uploaded files (a duplicate names the photo the library holds; a video is no photo)."""
    return len({i for f, i in uploaded.items() if Path(f).suffix.lower() not in VIDEO_SUFFIXES})


def planted_photo_count(m: planted.Manifest) -> int:
    """The planted photos still in the library: the videos are no photos and the erased pair is gone."""
    return len({i.image_id for i in m.items if i.image_id and i.kind not in NOT_PHOTOS_IN_LIBRARY})


def coverage_short(owner: Caller, library: str, photos: int) -> dict[str, int]:
    """Per signal, how many of ``photos`` have no result yet. A video has no face work and the library's
    ``pending`` count can still hold one, so the kit counts photos: ``done + failed`` against its own upload."""
    summary = need(owner.send('GET', library), 'library summary').json()
    left = {k: photos - int(c['done']) - int(c['failed']) for k, c in summary['coverage'].items()}
    return {k: n for k, n in left.items() if n > 0}


def wait_processed(
    owner: Caller, library: str, photos: int, timeout: float = PROCESSED_WAIT_S
) -> None:
    """Wait, bounded, until each coverage signal has a result (done or failed) for all ``photos`` photos."""
    deadline = time.monotonic() + timeout
    short: dict[str, int] = {}
    while time.monotonic() < deadline:
        short = coverage_short(owner, library, photos)
        if not short:
            return
        time.sleep(POLL_S)
    raise StepError(
        f'the library did not finish processing {photos} photos in {timeout:.0f} s; photos still without a result: {short}'
    )


def act(
    owner: Caller, library: str, path: str, image_ids: list[str], body: dict[str, Any] | None = None
) -> None:
    sel = {'selection': {'image_ids': image_ids}, **(body or {})}
    need(owner.send('POST', f'{library}/{path}', json=sel), path)


def empty_trash(owner: Caller, library: str) -> None:
    """Erase everything in the trash for good: the dry run counts, the real call confirms that count."""
    dry = need(
        owner.send('POST', f'{library}/trash/empty', json={'dry_run': True}), 'trash dry run'
    ).json()
    count = int(dry['n_photos']) + int(dry['n_videos'])  # what the real call must confirm
    done = need(
        owner.send(
            'POST', f'{library}/trash/empty', json={'dry_run': False, 'confirm_count': count}
        ),
        'trash',
    )
    if done.pick('job_id'):
        wait_job(owner, str(done.pick('job_id')), library=library)


def wait_job(
    owner: Caller, job_id: str, timeout: float = JOB_WAIT_S, *, library: str | None = None
) -> str:
    """Poll a job to its end. ``library`` (``.../projects/<p>/library``) reads the project's own job route: the
    global ``/jobs/{id}`` answers 404 for a job that belongs to a project."""
    base = f'{library.removesuffix("/library")}/jobs' if library else f'{w.API}/jobs'
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = str(need(owner.send('GET', f'{base}/{job_id}'), 'job').json()['status'])
        if status in ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'):
            return status
        time.sleep(POLL_S)
    raise StepError(f'job did not finish in {timeout:.0f} s')


def apply_planted(owner: Caller, world: World, m: planted.Manifest) -> None:
    """Hide, archive and trash the planted photos and make the rules, in the order the manifest module fixes."""
    lib = world.lib('main')
    ids = {k: [i.image_id for i in m.of_kind(k) if i.image_id] for k in planted.COUNTS}
    group_people(owner, lib)
    if ids['dedupe_erased']:
        act(owner, lib, 'photos/trash', ids['dedupe_erased'])
        empty_trash(owner, lib)
    act(
        owner,
        lib,
        'photos/annotations',
        ids['hidden'] + ids['dedupe_hidden'],
        {'set': {'hidden': True}},
    )
    act(owner, lib, 'photos/annotations', ids['archived'], {'set': {'archived': True}})
    act(owner, lib, 'photos/trash', ids['trashed'] + ids['dedupe_trashed'])
    persons = {k: person_of_identity(owner, lib, m, k) for k in PERSON_RULE_LEVELS}
    world.ids['confirmed_faces'] = {
        k: confirm_planted_faces(owner, lib, m, k, persons[k]) for k in PERSON_RULE_LEVELS
    }
    rules = [
        ('place', {'country_code': m.place_iso}, 'block'),
        ('annual_date', dict(m.date_rule), 'block'),
        *(('person', {'person_id': persons[k]}, level) for k, level in PERSON_RULE_LEVELS.items()),
    ]
    for subject_kind, subject, level in rules:
        a = need(owner.send('POST', f'{lib}/exclusions', json={'subject_kind': subject_kind, 'subject': subject, 'level': level}),
                 f'{subject_kind} rule')  # fmt: skip
        if a.pick('sweep_job_id'):
            wait_job(owner, str(a.pick('sweep_job_id')), library=lib)


def face_area(face: dict[str, Any]) -> float:
    x1, y1, x2, y2 = face['box']
    return float((x2 - x1) * (y2 - y1))


def planted_face_ids(owner: Caller, library: str, m: planted.Manifest, kind: str) -> list[str]:
    """The face id of each planted photo of ``kind``: its largest detected face (a planted photo holds one face
    of its identity; a photo with none cannot be covered by any rule)."""
    out = []
    for i in m.of_kind(kind):
        faces = (
            need(owner.send('GET', f'{library}/photos/{i.image_id}'), 'photo').json() or {}
        ).get('faces', [])
        if not faces:
            refuse(f'the planted {kind} photo {i.file} has no detected face: no rule can cover it')
        out.append(str(max(faces, key=face_area)['face_id']))
    return out


def confirm_planted_faces(
    owner: Caller, library: str, m: planted.Manifest, kind: str, person_id: str
) -> dict[str, Any]:
    """Confirm the face of every planted ``kind`` photo to ``person_id`` (``POST {L}/people/{person_id}/faces/confirm``,
    ``FaceActRequest.face_ids``), the owner's own act: a face the model cannot recognise (behind a microphone, hands)
    is still the person's, so the person's rule covers the photo. The photos are read back before any rule exists;
    a face that is not the person's afterwards stops ``--prepare``. Returns what the row shows as evidence."""
    ids = planted_face_ids(owner, library, m, kind)
    done = (
        need(
            owner.send(
                'POST', f'{library}/people/{person_id}/faces/confirm', json={'face_ids': ids}
            ),
            f'confirming the faces of {kind}',
        ).json()
        or {}
    )
    faces = int(done.get('n_faces', 0)) + int(done.get('n_skipped', 0))
    for i, face_id in zip(m.of_kind(kind), ids, strict=True):
        shown = (
            need(owner.send('GET', f'{library}/photos/{i.image_id}'), 'photo').json() or {}
        ).get('faces', [])
        if not any(f['face_id'] == face_id and f.get('person_id') == person_id for f in shown):
            refuse(
                f"the face of the planted {kind} photo {i.file} is not the person's after the confirm"
            )
    return {'person_id': person_id, 'photos': len(ids), 'faces': faces}


def person_of_identity(
    owner: Caller, library: str, m: planted.Manifest, kind: str, minimum: int = 3
) -> str:
    """The person most photos of the planted identity are linked to, counting only photos with exactly one
    assigned person (the face route of each photo): a photo with extra, unassigned faces still votes, one
    that shows two people does not."""
    votes: dict[str, int] = {}
    for i in m.of_kind(kind)[: 2 * minimum + 2]:
        faces = (
            need(owner.send('GET', f'{library}/photos/{i.image_id}'), 'photo').json() or {}
        ).get('faces', [])
        assigned = {f['person_id'] for f in faces if f.get('person_id')}
        if len(assigned) == 1:
            (person,) = assigned
            votes[person] = votes.get(person, 0) + 1
    best = max(votes.items(), key=lambda kv: kv[1], default=None)
    if best is None or best[1] < minimum:
        refuse(
            f'the planted identity of {kind} has no person with {minimum} photos: run the people grouping first'
        )
    return best[0]


def group_people(owner: Caller, library: str) -> None:
    """A full people-grouping run, waited for (the product groups one-by-one uploads only later)."""
    path = f'{library}/people/grouping/runs'
    for _ in range(BUSY_RETRIES):
        started = owner.send('POST', path, json={'mode': 'full'})
        busy = started.status == 409 and started.code == 'job_busy'
        if not busy:
            break
        active = started.pick(
            'active_job_id'
        )  # a grouping the processing started: let it end, then ask for ours
        if active:
            wait_job(owner, str(active), library=library)
    ref = need(started, 'people grouping').json()
    if wait_job(owner, str(ref['id']), library=library) != 'completed':
        refuse('the full people-grouping run did not complete: no planted person can be ruled')
