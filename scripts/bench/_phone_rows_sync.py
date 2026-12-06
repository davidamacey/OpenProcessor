"""Rows ``feed`` and ``exclusion`` of the chapter 16 gate: a scripted phone against the feed (lane EK16).

Chapter file section 5, rows "Feed conformance" and "Nothing hidden reaches a phone". Every verdict is scored
against a bar registered in ``phone_eval.ROW_BARS``; a precondition the library lacks is ``not_measured``.
"""

from __future__ import annotations

import shlex
import subprocess  # nosec B404  the prune command is the operator's own flag
import time
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._eval_api import paged
from scripts.bench._phone_api import (
    PAGE_LINES,
    FeedError,
    PhoneHttp,
    compare_store,
    error_code,
    sync_once,
)
from scripts.bench._phone_kit import (
    SCRIPTED_PHONE_NAME,
    Kit,
    new_phone,
    not_measured,
    psql,
    recorded,
    score,
    timed,
)
from scripts.bench._phone_store import KINDS, PhoneStore


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Bar
    from scripts.bench._phone_api import Comparison

CUTS = 25
AHEAD_XID = (
    2**62
)  # past any counter: the server's test is "at or past the next id to assign", and the horizon it acked lags that
FLOOR_TRASHED = 3
ASSIGNED_PHOTOS = 5
HIDDEN_PHOTOS = 10
TRASHED_PHOTOS = 10
MEDIA_ROUTES = ('thumbnail', 'preview', 'original')
WITHHELD = 410
WITHHELD_CODE = 'photo_withheld'
PERSON_PHOTO_PAGE = 200
RETURN_WAIT_S = 300.0  # the longest the row waits for a deleted rule's photos to come back (a loaded host takes minutes)
RETURN_POLL_S = 2.0
DETAIL_SCAN_LIMIT = 400  # photo details read while looking for photos that hold an unassigned face
UNKNOWN_KIND = 'photo.v99'
PRUNE_TIMEOUT_SECONDS = 600
NAMED_DIFFERENCES = 10


def same_store(a: PhoneStore, b: PhoneStore) -> bool:
    return a.photos() == b.photos() and a.albums() == b.albums() and a.members() == b.members()


# ------------------------------------------------------------------ feed


def row_feed(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """A full sync equals the view; 25 cuts lose and repeat nothing; a double ack changes nothing; an ahead and a
    pruned checkpoint reset once; an unknown type version is refused."""
    http = kit.http
    reference, device = new_phone(http)
    page = int(kit.option('page_lines') or PAGE_LINES)
    run, seconds = timed(lambda: sync_once(http, reference, device, page_lines=page))
    comparison = compare_store(http, reference)
    out = [
        score(
            bars, 'feed_store_differences', comparison.differences, comparison.compared,
            photos=comparison.photos.differences, albums=comparison.albums.differences, members=comparison.members.differences,
            **named_differences(comparison),
        ),
    ]  # fmt: skip
    if kit.timing:
        lines = run.lines_read
        out.append(
            recorded(
                'feed_throughput',
                lines=lines,
                seconds=seconds,
                lines_per_second=lines / max(seconds, 1e-9),
            )
        )
    out += feed_cuts(kit, bars, reference, run.lines_read)
    out.append(feed_double_ack(bars, http, reference, device))
    out.append(feed_ahead(bars, http))
    out.append(feed_floor(kit, bars))
    out.append(feed_unknown_kind(bars, http))
    return out


def named_differences(comparison: Comparison) -> dict[str, Any]:
    """Which rows differ, so a red names its cause: for each kind, the first few keys the phone lacks, holds extra
    or holds with another value (the columns)."""
    named: dict[str, Any] = {}
    for kind, diff in (
        ('photos', comparison.photos),
        ('albums', comparison.albums),
        ('members', comparison.members),
    ):
        if diff.differences:
            named[f'{kind}_missing'] = diff.missing[:NAMED_DIFFERENCES]
            named[f'{kind}_extra'] = diff.extra[:NAMED_DIFFERENCES]
            named[f'{kind}_changed'] = dict(list(diff.changed.items())[:NAMED_DIFFERENCES])
    return named


def feed_cuts(
    kit: Kit, bars: Mapping[str, Bar], reference: PhoneStore, total: int
) -> list[dict[str, Any]]:
    """Cut the stream at random lines, read again from the last ack: the store must equal the uncut one."""
    n = min(CUTS, max(total - 1, 0))
    points = sorted(kit.rng.sample(range(1, total), n)) if n else []
    lost = repeated = 0
    page = int(kit.option('page_lines') or PAGE_LINES)
    for cut in points:
        store, device = new_phone(kit.http)
        sync_once(kit.http, store, device, page_lines=page, cut_after=cut)
        again = sync_once(kit.http, store, device, page_lines=page)
        lost += not (again.complete and same_store(store, reference))
        repeated += again.repeats_after_ack > 0
    return [
        score(bars, 'feed_cut_runs_losing_rows', lost, len(points), cuts=points),
        score(bars, 'feed_cut_runs_repeating_after_ack', repeated, len(points)),
    ]


def feed_double_ack(
    bars: Mapping[str, Bar], http: PhoneHttp, store: PhoneStore, device: str
) -> dict[str, Any]:
    """The same acks posted twice: the next stream is only the completion line, not a reset."""
    acks = [a.text() for a in store.book.seen.values()]
    for _ in range(2):
        http.post_acks(device, acks).raise_for_status()
    after = sync_once(http, store, device)
    extra = after.lines_read - 1 + after.resets
    return score(bars, 'feed_double_ack_changes', extra, len(acks))


def feed_ahead(bars: Mapping[str, Bar], http: PhoneHttp) -> dict[str, Any]:
    """A checkpoint far above the cluster's horizon (what a restore leaves; the ``restore`` row makes a real one)
    gets ``sync.reset.v1`` once, the re-sync equals the view and the next stream is not a reset."""
    store, device = new_phone(http)
    sync_once(http, store, device)
    http.post_acks(device, [f'{KINDS[0]}:{AHEAD_XID}:0:0']).raise_for_status()
    first = sync_once(http, store, device)
    next_ = sync_once(http, store, device)
    ok = (
        first.first_type == 'sync.reset.v1'
        and first.resets == 1
        and first.complete
        and compare_store(http, store).differences == 0
        and next_.first_type != 'sync.reset.v1'
    )
    return score(bars, 'feed_ahead_checkpoint_reset_once', int(ok), 1)


AGED_DAYS = 3650


def age_scripted_checkpoints(psql_cmd: str | None) -> int | None:
    """Make the checkpoints of the kit's own phones older than any retention; how many, or ``None`` without a psql.

    The prune cuts at the lowest ack of every checkpoint that moved within ``OP_PHONE_TOMBSTONE_DAYS``
    (``S8_CUTOFF``), so a phone that acked a moment ago keeps every later tombstone above its ack and the floor never
    rises past it. A phone away longer than the retention is the case the floor exists for; this makes the
    scripted ones that phone.
    """
    if not psql_cmd:
        return None
    rows = psql(
        psql_cmd,
        'WITH aged AS (UPDATE phone_sync_checkpoints c '  # nosec B608  constants only
        f"SET updated_at = now() - interval '{AGED_DAYS} days' FROM phone_devices d "
        f"WHERE d.device_key = c.device_key AND d.name = '{SCRIPTED_PHONE_NAME}' RETURNING 1) "
        'SELECT count(*) FROM aged',
    )
    return int(rows[0][0])


def feed_floor(kit: Kit, bars: Mapping[str, Bar]) -> dict[str, Any]:
    """A checkpoint below the prune floor is reset: erase photos (tombstones), age the scripted phones when a
    ``--psql-cmd`` is given, run the operator's prune, read."""
    command = kit.option('prune_cmd')
    if not command:
        return not_measured(
            bars,
            'feed_pruned_checkpoint_reset_once',
            'needs --prune-cmd (runs op.periodic.phone_sync_prune) and --psql-cmd (ages the scripted phones)',
        )
    http = kit.http
    store, device = new_phone(http)
    sync_once(http, store, device)
    victims = [i for i in store.photos() if i][-FLOOR_TRASHED:]
    if len(victims) < FLOOR_TRASHED:
        return not_measured(
            bars, 'feed_pruned_checkpoint_reset_once', 'the library holds too few photos to erase'
        )
    http.send(
        'POST', '/photos/trash', json={'selection': {'image_ids': victims}}
    ).raise_for_status()
    empty = http.send('POST', '/trash/empty', json={'dry_run': True})
    empty.raise_for_status()
    body = empty.json()
    count = body['n_photos'] + body.get('n_videos', 0) + body.get('n_tracks', 0)
    job = http.send('POST', '/trash/empty', json={'dry_run': False, 'confirm_count': count})
    job.raise_for_status()
    if kit.wait(job.json()['job_id']) != 'completed':
        return not_measured(
            bars, 'feed_pruned_checkpoint_reset_once', 'the empty-trash job did not complete'
        )
    aged = age_scripted_checkpoints(kit.option('psql_cmd'))
    subprocess.run(shlex.split(command), check=True, timeout=PRUNE_TIMEOUT_SECONDS)  # nosec B603  the operator's own command, argv list, no shell
    first = sync_once(http, store, device)
    nxt = sync_once(http, store, device)
    ok = (
        first.resets == 1
        and first.complete
        and compare_store(http, store).differences == 0
        and nxt.first_type != 'sync.reset.v1'
    )
    return score(bars, 'feed_pruned_checkpoint_reset_once', int(ok), 1, aged_checkpoints=aged)


def feed_unknown_kind(bars: Mapping[str, Bar], http: PhoneHttp) -> dict[str, Any]:
    """An unknown type version answers 422 ``sync_type_unknown`` and nothing is streamed."""
    _, device = new_phone(http)
    refused = False
    try:
        for _ in http.lines({'device_id': device, 'kinds': [UNKNOWN_KIND], 'reset': False}):
            break
    except FeedError as exc:
        refused = str(exc) == f'{httpx.codes.UNPROCESSABLE_ENTITY} sync_type_unknown'
    return score(bars, 'feed_unknown_type_refused', int(refused), 1)


# ------------------------------------------------------------------ exclusion


def person_photos(http: PhoneHttp, person_id: str) -> list[str]:
    return [
        t['image_id']
        for t in paged(http, f'/people/{person_id}/photos', 'photos', limit=PERSON_PHOTO_PAGE)
    ]


def pick_person(http: PhoneHttp) -> str | None:
    people = http.get('/people', limit=1, sort='photos')['people']
    return str(people[0]['person_id']) if people else None


def unassigned_face_photos(
    http: PhoneHttp, store: PhoneStore, skip: set[str], want: int
) -> dict[str, str]:
    """Photos (not in ``skip``) whose first face belongs to nobody: image id to face id, at most ``want``."""
    found: dict[str, str] = {}
    for image_id in list(store.photos())[:DETAIL_SCAN_LIMIT]:
        if image_id in skip:
            continue
        faces = http.get(f'/photos/{image_id}').get('faces', [])
        free = [f for f in faces if not f.get('person_id')]
        if free:
            found[image_id] = free[0]['face_id']
        if len(found) == want:
            break
    return found


def row_exclusion(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Make a hide rule for a person, assign the person's face on 5 photos, hide 10 and trash 10: all of them
    arrive as delete lines and answer 410 on every phone media route; deleting the rule brings back only what
    only the rule held. The confirm of the 5 faces is undone at the end."""
    http = kit.http
    store, device = new_phone(http)
    sync_once(http, store, device)
    person = pick_person(http)
    if person is None:
        return [
            not_measured(
                bars,
                'exclusion_held_after_rule',
                'the library has no person (ingest with faces and group first)',
            )
        ]
    before = store.photos()
    ruled = set(person_photos(http, person))
    faces = unassigned_face_photos(http, store, ruled, ASSIGNED_PHOTOS)
    if len(faces) < ASSIGNED_PHOTOS:
        return [
            not_measured(
                bars,
                'exclusion_held_after_rule',
                f'only {len(faces)} photos with a free face were found',
            )
        ]
    confirmed = http.send(
        'POST', f'/people/{person}/faces/confirm', json={'face_ids': list(faces.values())}
    )
    confirmed.raise_for_status()
    try:
        return _exclusion_bars(kit, bars, store, device, person, ruled, faces, before)
    finally:
        # The faces are strangers to the person: left confirmed they would put other people into a real person of
        # the shared library (P15-8), so the row takes its own confirm back.
        http.send('POST', f'/operations/{confirmed.json()["op_id"]}/undo').raise_for_status()


def _exclusion_bars(
    kit: Kit,
    bars: Mapping[str, Bar],
    store: PhoneStore,
    device: str,
    person: str,
    ruled: set[str],
    faces: Mapping[str, str],
    before: Mapping[str, Any],
) -> list[dict[str, Any]]:
    http = kit.http
    spare = [i for i in before if i not in ruled and i not in faces]
    hidden, trashed = spare[:HIDDEN_PHOTOS], spare[HIDDEN_PHOTOS : HIDDEN_PHOTOS + TRASHED_PHOTOS]
    http.send(
        'POST',
        '/photos/annotations',
        json={'selection': {'image_ids': hidden}, 'set': {'hidden': True}},
    ).raise_for_status()
    http.send(
        'POST', '/photos/trash', json={'selection': {'image_ids': trashed}}
    ).raise_for_status()
    created = http.send(
        'POST',
        '/exclusions',
        json={'subject_kind': 'person', 'subject': {'person_id': person}, 'level': 'hide'},
    )
    created.raise_for_status()
    rule = created.json()
    if rule.get('sweep_job_id'):
        kit.wait(rule['sweep_job_id'])
    targets = (ruled | set(faces) | set(hidden) | set(trashed)) & set(before)
    run = sync_once(http, store, device)
    view = compare_store(http, store)
    out = [
        score(bars, 'exclusion_held_after_rule', len(targets & set(store.photos())), len(targets)),
        score(bars, 'exclusion_delete_lines_missing', len(targets - run.deleted), len(targets)),
        score(
            bars,
            'exclusion_view_differences',
            view.differences,
            view.compared,
            **named_differences(view),
        ),
        score(bars, 'exclusion_media_not_withheld', *withheld_misses(http, sorted(targets))),
    ]
    http.send('DELETE', f'/exclusions/{rule["rule"]["rule_id"]}').raise_for_status()
    back = (ruled | set(faces)) - set(hidden) - set(trashed)
    # a rule sweeps more photos than the person's own list, and every one returns through the same marking job
    after = read_until_back(http, store, device, set(before) - set(hidden) - set(trashed))
    others = [i for i in before if i not in targets]
    changes = changed_columns(before, after, others)
    out += [
        score(bars, 'exclusion_not_returned', len(back - set(after)), len(back)),
        score(
            bars,
            'exclusion_others_changed',
            len(changes),
            len(others),
            changed=dict(list(changes.items())[:NAMED_DIFFERENCES]),
        ),
        score(
            bars,
            'exclusion_stayed_out',
            len((set(hidden) | set(trashed)) & set(after)),
            len(hidden) + len(trashed),
        ),
    ]
    return out


def changed_columns(
    before: Mapping[str, Mapping[str, Any]],
    after: Mapping[str, Mapping[str, Any]],
    image_ids: Sequence[str],
) -> dict[str, list[str]]:
    """The photos of ``image_ids`` the phone holds differently after than before, each with the columns that differ
    (``['<gone>']`` for one the phone no longer holds), so a red names its cause."""
    changes: dict[str, list[str]] = {}
    for image_id in image_ids:
        held = after.get(image_id)
        if held == before[image_id]:
            continue
        if held is None:
            changes[image_id] = ['<gone>']
            continue
        columns = before[image_id].keys() | held.keys()
        changes[image_id] = sorted(c for c in columns if before[image_id].get(c) != held.get(c))
    return changes


def read_until_back(
    http: PhoneHttp,
    store: PhoneStore,
    device: str,
    back: set[str],
    *,
    bound_s: float = RETURN_WAIT_S,
) -> dict[str, dict[str, Any]]:
    """Read the feed until every photo of ``back`` is held again or ``bound_s`` ran out. Deleting a rule
    answers at once and tells the phones through the marking job (``marks_job.start_rule_marks``), which
    the delete's answer carries no id of: the return is eventual by design, so one read is too early."""
    deadline = time.monotonic() + bound_s
    while True:
        sync_once(http, store, device)
        held = store.photos()
        if back <= set(held) or time.monotonic() >= deadline:
            return held
        time.sleep(RETURN_POLL_S)


def withheld_misses(http: PhoneHttp, image_ids: Sequence[str]) -> tuple[int, int]:
    """Phone media routes that did not answer 410 ``photo_withheld`` with no byte: (misses, requests)."""
    misses = 0
    for image_id in image_ids:
        for route in MEDIA_ROUTES:
            answer = http.send('GET', f'/phone/photos/{image_id}/{route}')
            gone = answer.status_code == WITHHELD and error_code(answer) == WITHHELD_CODE
            misses += not gone
    return misses, len(image_ids) * len(MEDIA_ROUTES)
