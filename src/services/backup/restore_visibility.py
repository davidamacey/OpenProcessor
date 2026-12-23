"""What a share that stays live shows across a restore and its undo: never more than just before.

The share read path (``src/services/sharing/views.py``) decides from the photos' hidden, archived, trashed and
locked marks, the library's keep-out rules with their decisions and candidates, the photos of the shared album, and
the library's location and privacy policies. A restored copy is of another day, so each takes what the database
being replaced holds now; where that database has no row, the copy's stays:

- A mark that differs is written with the claim that makes it, so a later fold of the photo keeps it, and the
  month and people counts move with it.
- A photo erased since comes back trashed, hidden and archived (its library is still there, and it was not added
  after the dump: the restore records, as runs of photo keys, the photos the copy does not hold), so no share
  serves it. The undo treats a photo of those runs the same way when it was added to the restored library again and
  erased there: the mark its delete left for the phones says so.
- A photo moved since takes the position it has now; the copy's own claims of another position are withdrawn, and
  its place words go until the place job computes them again.
- A release the copy holds and the current database does not (undone since) is dropped, with its claim.
- A keep-out rule is made or written over, naming the copy's own person or album. A person rule also takes, as
  candidates, the photos that hold the person's faces now; an album rule takes the photos that joined the album since as covered.
  A rule about a class, a text, a date or a place reads the copy's own older labels, texts and positions, so each
  photo it covers now and would not cover in the copy is written as forced under it.
- A photo taken out of a shared album stays out. The undo keeps the ones put in between the dump and the restore
  (the restore's record).
"""

from __future__ import annotations

import datetime as dt
import uuid
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import (
    backup_rules as rules_repo,
    backup_visibility as repo,
    gallery_state,
    photo_state,
)
from src.db.repos.claim_rows import draft_row
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_builders_entity import member_removed
from src.domain.claim_builders_library_advanced import exclusion_forced, exclusion_released
from src.domain.claim_builders_library_meta import place_corrected, time_corrected
from src.domain.claim_builders_library_photo import (
    archived_set,
    hidden_set,
    locked_set,
    trashed,
    untrashed,
)
from src.domain.claim_payloads import CaptureCorrected
from src.domain.claims import ClaimKind
from src.domain.fold_photo import READ_LOCATION_SOURCE
from src.domain.library_visibility import CREATED_LEVELS, PERSON_RULE
from src.domain.tallies import timeline_deltas, timeline_key
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.orm import Session

    from src.domain.claims import ClaimDraft
    from src.domain.tallies import Delta, TimelineKey

ALBUM_MEMBERS: Final = 'shared_album_members'
"""The key of ``[album id, image id]`` pairs in the restore's ``since_the_dump`` record."""
PHOTOS_ADDED: Final = 'photos_added_since'
"""The key of that record's ``[first, last]`` runs of photo keys: the photos the copy does not hold, added after
the dump or while it ran. Runs, because the record sits in the restore's own row, which every list of backup runs
reads."""
LAST_PHOTO: Final = 'last_photo_key'
"""The key of that record's one number, the highest photo key the copy had given out: a photo erased from the copy
with a higher key was added to it after the restore."""
_ALBUM_RULE: Final = 'album'
_RULE_COLUMNS: Final = (
    'project_id',
    'rule_id',
    'subject_kind',
    'level',
    'enabled',
    'note',
    'revision',
    'created_at',
    'updated_at',
)


@dataclass
class Carried:
    """What :func:`carry_visibility` leaves for the restore's row."""

    record: dict[str, list[Any]] = field(default_factory=dict)
    """Added to ``since_the_dump``."""
    kept_in_trash: int = 0
    """The photos erased since the copy was taken, which came back into the trash."""


def _claim(project: uuid.UUID, draft: ClaimDraft, at: dt.datetime | None = None) -> dict[str, Any]:
    return {**draft_row(project, draft), 'at': at or dt.datetime.now(dt.UTC)}


# --- the marks on a photo -----------------------------------------------------------------------------------


def _position_claims(
    was: Mapping[str, Any], now: Mapping[str, Any], placed: Sequence[Mapping[str, Any]]
) -> list[ClaimDraft]:
    """``placed``: the copy's live ``capture_corrected`` claims of the photo, oldest first. Every one that says a
    position is withdrawn, or the next fold of the photo brings it back; a time only such a claim holds is said
    again; a position a person gave is written."""
    key = was['photo_key']
    said = [(c['claim_id'], CaptureCorrected.model_validate(c['payload'])) for c in placed]
    gone = {claim_id for claim_id, payload in said if payload.lat is not None}
    out = [withdraw_claim(claim_id, op_id=None) for claim_id in sorted(gone)]
    timed = [(i, p.taken_local, p.offset_minutes) for i, p in said if p.taken_local is not None]
    if timed and timed[-1][0] in gone:
        _claim_id, taken, offset = timed[-1]
        out.append(time_corrected(key, taken_local=taken, offset_minutes=offset, op_id=None))
    if now['lat'] is not None and now['location_source'] != READ_LOCATION_SOURCE:
        source = now['location_source']
        out.append(place_corrected(key, lat=now['lat'], lon=now['lon'], source=source, op_id=None))
    return out


def flag_claims(
    was: Mapping[str, Any], now: Mapping[str, Any], placed: Sequence[Mapping[str, Any]] = ()
) -> list[tuple[ClaimDraft, dt.datetime | None]]:
    """The claims that turn the marks and position ``was`` into ``now``, each with the time it keeps (``None``: the
    moment it is written). A locked photo is hidden whatever its hidden claim says, so unlocking restates that
    claim. For ``placed`` see :func:`_position_claims`."""
    key = was['photo_key']
    out: list[tuple[ClaimDraft, dt.datetime | None]] = []
    if now['locked'] != was['locked']:
        out.append((locked_set(key, value=now['locked'], op_id=None), now['locked_at']))
    if not now['locked'] and (now['hidden'] != was['hidden'] or was['locked']):
        out.append((hidden_set(key, value=now['hidden'], op_id=None), None))
    if now['archived'] != was['archived']:
        out.append((archived_set(key, value=now['archived'], op_id=None), None))
    if (now['trashed_at'] is None) != (was['trashed_at'] is None):
        make = untrashed if now['trashed_at'] is None else trashed
        out.append((make(key, op_id=None), now['trashed_at']))
    if (now['lat'], now['lon']) != (was['lat'], was['lon']):
        out += [(draft, None) for draft in _position_claims(was, now, placed)]
    return out


def _counted_as(state: Mapping[str, Any]) -> TimelineKey:
    """The month and visibility the photo counts under in the library's timeline."""
    return timeline_key(
        state['taken_local'],
        state['trashed_at'],
        state['hidden'],
        state['archived'],
        state['locked'],
    )


def _seen(state: Mapping[str, Any]) -> bool:
    """Whether a person sees the photo in their library (the people counts follow this)."""
    return not (state['locked'] or state['hidden'] or state['trashed_at'] is not None)


def _by_name(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[uuid.UUID, uuid.UUID], Any]:
    return {(r['project_id'], r['image_id']): r for r in rows}


def _named_in(session: Session, page: Sequence[Mapping[str, Any]]) -> dict[Any, Any]:
    """The photos of ``session`` the page names."""
    projects = {r['project_id'] for r in page}
    return _by_name(repo.photos_named(session, projects, {r['image_id'] for r in page}))


def _erased(was: Mapping[str, Any], at: dt.datetime) -> dict[str, Any]:
    """The marks of a photo that was erased: out of every list but the trash, and out of every share."""
    return {**was, 'hidden': True, 'archived': True, 'trashed_at': was['trashed_at'] or at}


def _in_runs(key: int, runs: Sequence[Sequence[int]]) -> bool:
    """Whether one of the ascending ``[first, last]`` runs holds ``key``."""
    at = bisect_right(runs, key, key=lambda run: run[0]) - 1
    return at >= 0 and key <= runs[at][1]


def _targets(
    live: Session,
    page: Sequence[Mapping[str, Any]],
    libraries: set[uuid.UUID],
    added: Sequence[Sequence[int]],
    erased_again: set[tuple[uuid.UUID, uuid.UUID]],
) -> tuple[list[tuple[Mapping[str, Any], Mapping[str, Any]]], int]:
    """``(the copy's photo, the marks it takes)`` of the page's photos that differ, and how many were erased."""
    current = _named_in(live, page)
    at = dt.datetime.now(dt.UTC)
    out: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    erased = 0
    for was in page:
        project, image = was['project_id'], was['image_id']
        now = current.get((project, image))
        if now is None:
            if project not in libraries:
                continue
            if _in_runs(was['photo_key'], added) and (project, image) not in erased_again:
                continue
            now = _erased(was, at)
            erased += 1
        if any(now[name] != was[name] for name in repo.CARRIED):
            out.append((was, now))
    return out, erased


def _placed(restored: Session, keys: Sequence[int]) -> defaultdict[int, list[Mapping[str, Any]]]:
    out: defaultdict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for claim in repo.unwithdrawn_claims(restored, keys, ClaimKind.CAPTURE_CORRECTED.value):
        out[claim['photo_key']].append(claim)
    return out


def _erased_again(
    live: Session, libraries: set[uuid.UUID], last_key: Sequence[int]
) -> set[tuple[uuid.UUID, uuid.UUID]]:
    """The photos added to ``live`` since the restore (``last_key``: its record) and erased from it."""
    return {
        (project, row['wire1'])
        for above in last_key
        for project in libraries
        for page in repo.erased_photo_pages(live, project, above)
        for row in page
    }


def _carry_photos(
    live: Session,
    restored: Session,
    libraries: set[uuid.UUID],
    since: Mapping[str, Sequence[Any]],
) -> int:
    """The marks and positions of ``live`` onto the copy's photos; how many erased photos were kept back."""
    kept_back = 0
    added = since.get(PHOTOS_ADDED, ())
    erased_again = _erased_again(live, libraries, since.get(LAST_PHOTO, ()))
    for page in repo.photo_pages(restored):
        changes, erased = _targets(live, page, libraries, added, erased_again)
        kept_back += erased
        moved = [
            w['photo_key'] for w, now in changes if (now['lat'], now['lon']) != (w['lat'], w['lon'])
        ]
        placed = _placed(restored, moved)
        claims: list[dict[str, Any]] = []
        updates: list[dict[str, Any]] = []
        deltas: defaultdict[uuid.UUID, list[Delta]] = defaultdict(list)
        recount: list[int] = []
        for was, now in changes:
            key, project = was['photo_key'], was['project_id']
            carried = {name: now[name] for name in repo.CARRIED}
            drafts = flag_claims(was, now, placed.get(key, ()))
            claims += [_claim(project, draft, at) for draft, at in drafts]
            updates.append({'b_key': key, **carried})
            after = {**was, **carried}
            deltas[project] += timeline_deltas(_counted_as(was), _counted_as(after))
            if _seen(was) != _seen(after):
                recount.append(key)
        repo.append_claims(restored, claims)
        repo.set_state(restored, updates)
        for project, changed in deltas.items():
            photo_state.insert_timeline_sync(restored, project, changed)
        gallery_state.recount_persons_of_photos_sync(restored, recount)
        repo.forget_places(restored, moved)
    return kept_back


def _photos_added(live: Session, restored: Session) -> list[list[int]]:
    """The photos ``live`` holds and the copy does not, as ``[first, last]`` runs of ``live``'s photo keys in key
    order. Few: photos added after the dump have the highest keys, and one added while it ran stands alone. A run
    is of ``live``'s own photos in order, so it never takes in one the copy holds."""
    runs: list[list[int]] = []
    joined = False
    for page in repo.photo_pages(live):
        held = _named_in(restored, page)
        for row in page:
            if (row['project_id'], row['image_id']) in held:
                joined = False
            elif joined:
                runs[-1][1] = row['photo_key']
            else:
                runs.append([row['photo_key'], row['photo_key']])
                joined = True
    return runs


# --- the policies -------------------------------------------------------------------------------------------


def _carry_policies(
    live: Session, restored: Session, projects: set[uuid.UUID], key_map: Mapping[int, int]
) -> None:
    repo.put_policies(
        restored,
        [
            {**row, 'updated_by_user_key': key_map.get(row['updated_by_user_key'])}
            for row in repo.policy_rows(live)
            if row['project_id'] in projects
        ],
    )
    repo.put_locations(
        restored,
        [
            {**row, 'updated_by': 'restore'}
            for row in repo.location_rows(live)
            if row['project_id'] in projects
        ],
    )


# --- keep-out rules -----------------------------------------------------------------------------------------


def _carry_rules(
    live: Session, restored: Session, projects: set[uuid.UUID]
) -> list[dict[str, Any]]:
    """Write the live rules onto the copy, each naming the copy's person or album. Where the copy does not know
    it, the copy's own rule keeps what it names, and a rule the copy lacks names nobody (``0``): it covers by its
    candidates and decisions alone. The live rules that were written."""
    rules = [r for r in repo.rule_rows(live) if r['project_id'] in projects]
    held = repo.entity_keys(
        restored, projects, {r['entity_id'] for r in rules if r['entity_id'] is not None}
    )
    own = {(r['project_id'], r['rule_id']): r['subject'] for r in repo.rule_rows(restored)}
    rows = []
    for rule in rules:
        subject = rule['subject']
        if 'entity_key' in subject:
            key = held.get((rule['project_id'], rule['entity_id']))
            if key is None:
                key = own.get((rule['project_id'], rule['rule_id']), {}).get('entity_key', 0)
            subject = {**subject, 'entity_key': key}
        rows.append({**{c: rule[c] for c in _RULE_COLUMNS}, 'subject': subject})
    repo.put_rules(restored, rows)
    return rules


def _in_force(rule: Mapping[str, Any]) -> bool:
    return rule['enabled'] and rule['level'] in CREATED_LEVELS


def _keeping_out(rules: Iterable[Mapping[str, Any]], kind: str) -> list[Mapping[str, Any]]:
    return [
        r
        for r in rules
        if r['subject_kind'] == kind and _in_force(r) and r['entity_id'] is not None
    ]


def _under_rules(
    restored: Session, page: Sequence[Mapping[str, Any]], keys: Mapping[Any, int]
) -> list[tuple[Mapping[str, Any], int, int]]:
    """``(row, the copy's photo key, the copy's rule key)`` of the live rows whose photo and rule the copy has."""
    photos = _named_in(restored, page)
    out = []
    for row in page:
        photo = photos.get((row['project_id'], row['image_id']))
        rule = keys.get((row['project_id'], row['rule_id']))
        if photo is not None and rule is not None:
            out.append((row, photo['photo_key'], rule))
    return out


def _put_decisions(
    restored: Session, page: Sequence[Mapping[str, Any]], keys: Mapping[Any, int]
) -> None:
    wanted = _under_rules(restored, page, keys)
    held = repo.decisions_of(restored, {photo for _row, photo, _rule in wanted})
    rows: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    for row, photo, rule in wanted:
        if held.get((photo, rule)) == row['decision']:
            continue
        rows.append(
            {
                'photo_key': photo,
                'rule_key': rule,
                'project_id': row['project_id'],
                'decision': row['decision'],
            }
        )
        draft = exclusion_forced if row['decision'] == 'forced' else exclusion_released
        claims.append(_claim(row['project_id'], draft(photo, rule_id=row['rule_id'], op_id=None)))
    repo.put_decisions(restored, rows)
    repo.append_claims(restored, claims)


def _put_candidates(
    restored: Session, page: Sequence[Mapping[str, Any]], keys: Mapping[Any, int]
) -> None:
    wanted = _under_rules(restored, page, keys)
    held = repo.candidates_held(
        restored, {rule for _r, _p, rule in wanted}, {photo for _r, photo, _k in wanted}
    )
    new = {
        (rule, photo): {
            'project_id': row['project_id'],
            'rule_key': rule,
            'photo_key': photo,
            'evidence': row['evidence'],
            'score': row['score'],
        }
        for row, photo, rule in wanted
        if (rule, photo) not in held
    }
    repo.add_candidates(restored, list(new.values()))


def _person_chain(person: int, merged: Mapping[int, int]) -> list[int]:
    chain = [person]
    while (into := merged.get(chain[-1])) is not None and into not in chain:
        chain.append(into)
    return chain


def _carry_coverage(live: Session, restored: Session, rules: Sequence[Mapping[str, Any]]) -> None:
    """What the rules cover now, onto the copy: the albums' photos, the person's decisions, the persons' photos
    and the sweep's candidates. The decisions come after the albums', so a release still wins."""
    keys = repo.rule_keys(restored)
    for rule in _keeping_out(rules, _ALBUM_RULE):
        for page in repo.album_photo_pages(live, rule['project_id'], rule['entity_id']):
            images = {row['image_id'] for row in page}
            own = repo.members_held(restored, [rule['project_id']], [rule['entity_id']], images)
            joined = images - {image for _album, image in own}
            covered = [
                {
                    'project_id': rule['project_id'],
                    'image_id': image,
                    'rule_id': rule['rule_id'],
                    'decision': 'forced',
                }
                for image in joined
            ]
            _put_decisions(restored, covered, keys)
    for page in repo.decision_pages(live):
        _put_decisions(restored, page, keys)
    persons = _keeping_out(rules, PERSON_RULE)
    merged = repo.merged_persons(live) if persons else {}
    for rule in persons:
        for person in _person_chain(rule['subject']['entity_key'], merged):
            for page in repo.person_photo_pages(live, person):
                faces = [
                    {
                        'project_id': rule['project_id'],
                        'image_id': row['image_id'],
                        'rule_id': rule['rule_id'],
                        'evidence': 'face',
                        'score': 1.0,
                    }
                    for row in page
                ]
                _put_candidates(restored, faces, keys)
    for page in repo.candidate_pages(live):
        _put_candidates(restored, page, keys)


def _carry_covered(live: Session, restored: Session, rules: Sequence[Mapping[str, Any]]) -> None:
    """The photos the rules that read a photo's own data cover now, forced under the copy's rule where that does not
    cover them itself. Call it when the copy has its decisions, positions and policies."""
    by_library: defaultdict[uuid.UUID, list[Mapping[str, Any]]] = defaultdict(list)
    for rule in rules:
        if _in_force(rule) and rule['subject_kind'] not in {PERSON_RULE, _ALBUM_RULE}:
            by_library[rule['project_id']].append(rule)
    own = {(r['project_id'], r['rule_id']): r for r in repo.rule_rows(restored)}
    keys = {name: r['rule_key'] for name, r in own.items()}
    for project, of_library in by_library.items():
        classes = [
            r['subject']['class_name']
            for r in of_library
            if r['subject_kind'] == 'class' and 'class_name' in r['subject']
        ]
        now = rules_repo.bind_library(live, project, classes)
        then = rules_repo.bind_library(restored, project, classes)
        for rule in of_library:
            copy_rule = own[project, rule['rule_id']]
            for page in rules_repo.covered_photo_pages(live, now, rule):
                held = {p['photo_key']: p for p in _named_in(restored, page).values()}
                shown = rules_repo.not_covered(restored, then, copy_rule, list(held))
                forced = [
                    {**held[key], 'rule_id': rule['rule_id'], 'decision': 'forced'}
                    for key in sorted(shown)
                ]
                _put_decisions(restored, forced, keys)


def _drop_releases(live: Session, restored: Session) -> None:
    """A release only the copy holds, of a photo and rule ``live`` has, was undone since: it goes, with its claim."""
    rules = repo.rule_keys(live)
    for page in repo.decision_pages(restored):
        released = [r for r in page if r['decision'] == 'released']
        photos = _named_in(live, released)
        held = repo.decisions_of(live, {p['photo_key'] for p in photos.values()})
        undone = []
        for row in released:
            photo = photos.get((row['project_id'], row['image_id']))
            rule = rules.get((row['project_id'], row['rule_id']))
            if photo is not None and rule is not None and (photo['photo_key'], rule) not in held:
                undone.append(row)
        if not undone:
            continue
        repo.drop_releases(
            restored, [{'b_photo': r['photo_key'], 'b_rule': r['rule_key']} for r in undone]
        )
        named = {(r['photo_key'], str(r['rule_id'])) for r in undone}
        kind = ClaimKind.EXCLUSION_RELEASED.value
        claims = repo.unwithdrawn_claims(restored, [r['photo_key'] for r in undone], kind)
        repo.append_claims(
            restored,
            [
                _claim(c['project_id'], withdraw_claim(c['claim_id'], op_id=None))
                for c in claims
                if (c['photo_key'], c['payload']['rule_id']) in named
            ],
        )


# --- the photos of a shared album ---------------------------------------------------------------------------


def _member_reads(
    session: Session, page: Sequence[Mapping[str, Any]]
) -> set[tuple[uuid.UUID, uuid.UUID]]:
    return repo.members_held(
        session,
        {r['project_id'] for r in page},
        {r['album_id'] for r in page},
        {r['image_id'] for r in page},
    )


def _narrow_members(live: Session, restored: Session, kept: set[tuple[str, str]]) -> None:
    """Take out of the copy's shared albums what ``live`` has taken out; ``kept`` pairs stay."""
    for page in repo.shared_member_pages(restored):
        held = _member_reads(live, page)
        present = _named_in(live, page)
        gone = [
            r
            for r in page
            if (r['project_id'], r['image_id']) in present
            and (r['album_id'], r['image_id']) not in held
            and (str(r['album_id']), str(r['image_id'])) not in kept
        ]
        repo.remove_members(
            restored, [{'b_entity': r['entity_key'], 'b_photo': r['photo_key']} for r in gone]
        )
        repo.append_claims(
            restored,
            [
                _claim(
                    r['project_id'],
                    member_removed(
                        r['entity_key'],
                        photo_key=r['photo_key'],
                        photo_id=to_wire(r['image_id']),
                        op_id=None,
                    ),
                )
                for r in gone
            ],
        )


def _members_left_out(live: Session, restored: Session) -> list[list[str]]:
    missing: list[list[str]] = []
    for page in repo.shared_member_pages(live):
        held = _member_reads(restored, page)
        missing += [
            [str(r['album_id']), str(r['image_id'])]
            for r in page
            if (r['album_id'], r['image_id']) not in held
        ]
    return missing


def carry_visibility(
    live: Session,
    restored: Session,
    key_map: Mapping[int, int],
    since_the_dump: Mapping[str, Sequence[Any]] | None,
) -> Carried:
    """Narrow what ``restored``'s shares would show to what ``live``'s show (``since_the_dump``: the restore's
    record, given by its undo). Call it after the shares themselves are narrowed."""
    since = since_the_dump or {}
    projects = repo.project_ids(restored)
    out = Carried()
    libraries = repo.project_ids(live)
    out.kept_in_trash = _carry_photos(live, restored, libraries, since)
    _carry_policies(live, restored, projects, key_map)
    rules = _carry_rules(live, restored, projects)
    _carry_coverage(live, restored, rules)
    _drop_releases(live, restored)
    _carry_covered(live, restored, rules)
    _narrow_members(live, restored, {(a, i) for a, i in since.get(ALBUM_MEMBERS, ())})
    if missing := _members_left_out(live, restored):
        out.record[ALBUM_MEMBERS] = missing
    if added := _photos_added(live, restored):
        out.record[PHOTOS_ADDED] = added
        out.record[LAST_PHOTO] = [repo.last_photo_key(restored)]
    return out
