"""A share that stays live never shows more after a restore or its undo (``restore_visibility``), with no
database: the rules run over two in-memory libraries behind the repository's functions. The end-to-end read through
the share path is ``tests/sharing/test_share_restore.py`` (database tier)."""

from __future__ import annotations

import datetime as dt
import uuid
from collections import Counter
from typing import Any

import pytest

from src.domain import tallies
from src.services.backup import restore_visibility as visibility


T0 = dt.datetime(2026, 12, 1, 8, 0, tzinfo=dt.UTC)
PROJECT, OTHER = uuid.UUID(int=1), uuid.UUID(int=2)
A, B, C, D, E, F = (uuid.UUID(int=n) for n in range(10, 16))
ALBUM, PERSON, NEW_PERSON = (uuid.UUID(int=n) for n in (20, 21, 22))
PERSON_RULE, NEW_RULE, ALBUM_RULE, DATE_RULE = (uuid.UUID(int=n) for n in (30, 31, 32, 33))
_SHOWN: dict[str, Any] = {
    'hidden': False,
    'archived': False,
    'trashed_at': None,
    'locked': False,
    'locked_at': None,
    'lat': None,
    'lon': None,
    'location_source': None,
}
_HOME = {'lat': 38.7, 'lon': -9.1, 'location_source': 'exif'}
_AWAY = {'lat': 41.1, 'lon': -8.6, 'location_source': 'user'}


_PLACED = ({'claim_id': 5, 'payload': {'lat': 41.1, 'lon': -8.6, 'location_source': 'user'}},)
_ELSEWHERE = {'lat': 48.8, 'lon': 2.3, 'location_source': 'user'}


@pytest.mark.parametrize(
    ('was', 'now', 'placed', 'kinds'),
    [
        ({}, {}, (), []),
        ({}, {'hidden': True}, (), [('hidden_set', True)]),
        ({'hidden': True}, {}, (), [('hidden_set', False)]),
        ({}, {'archived': True}, (), [('archived_set', True)]),
        ({}, {'trashed_at': T0}, (), [('trashed', None)]),
        ({'trashed_at': T0}, {}, (), [('untrashed', None)]),
        ({}, {'locked': True, 'hidden': True, 'locked_at': T0}, (), [('locked_set', True)]),
        ({'locked': True, 'hidden': True}, {}, (), [('locked_set', False), ('hidden_set', False)]),
        (_HOME, _AWAY, (), [('capture_corrected', None)]),
        # the copy's own claim goes too, or the next fold of the photo brings the old position back
        (_AWAY, _HOME, _PLACED, [('withdraw', None)]),
        (_AWAY, {}, _PLACED, [('withdraw', None)]),
        (_AWAY, _ELSEWHERE, _PLACED, [('withdraw', None), ('capture_corrected', None)]),
    ],
    ids=[
        'same',
        'hidden',
        'shown again',
        'archived',
        'trashed',
        'untrashed',
        'locked',
        'unlocked',
        'moved by a person',
        'back to the file',
        'no position now',
        'moved again',
    ],
)
def test_a_flag_that_differs_is_written_as_the_claim_that_makes_it(
    was: dict[str, Any], now: dict[str, Any], placed: Any, kinds: list[Any]
) -> None:
    found = visibility.flag_claims({'photo_key': 1, **_SHOWN, **was}, {**_SHOWN, **now}, placed)
    assert [(d.kind.value, getattr(d.payload, 'value', None)) for d, _at in found] == kinds
    assert [at for d, at in found if d.kind.value == 'trashed'] == [now.get('trashed_at')] * (
        1 if now.get('trashed_at') else 0
    )
    assert [d.withdraws_claim_id for d, _at in found if d.kind.value == 'withdraw'] == [
        c['claim_id'] for c in placed
    ]


def test_withdrawing_an_imported_time_and_position_keeps_the_time() -> None:
    taken = dt.datetime.fromisoformat('2019-06-01T12:00:00')  # the wall clock: no zone
    claim = {
        'claim_id': 5,
        'payload': {
            'taken_local': '2019-06-01T12:00:00',
            'offset_minutes': 60,
            'lat': 41.1,
            'lon': -8.6,
            'location_source': 'user',
        },
    }
    was = {'photo_key': 1, **_SHOWN, **_AWAY, 'taken_local': taken}

    found = visibility.flag_claims(was, {**_SHOWN, **_HOME}, [claim])

    assert [d.kind.value for d, _at in found] == ['withdraw', 'capture_corrected']
    restated: Any = found[1][0].payload
    assert (restated.taken_local, restated.offset_minutes, restated.lat) == (taken, 60, None)


class Library:
    """One database, as far as the carry reads and writes it."""

    def __init__(self) -> None:
        self.photos: dict[uuid.UUID, dict[str, Any]] = {}
        self.claims: list[dict[str, Any]] = []
        self.policies: dict[uuid.UUID, dict[str, Any]] = {}
        self.locations: dict[uuid.UUID, str] = {}
        self.rules: dict[uuid.UUID, dict[str, Any]] = {}
        self.entities: dict[uuid.UUID, int] = {}
        self.faces: dict[int, list[uuid.UUID]] = {}
        self.decisions: dict[tuple[int, int], str] = {}
        self.candidates: set[tuple[int, int]] = set()
        self.members: set[tuple[uuid.UUID, uuid.UUID]] = set()
        """``(album id, image id)`` of the albums that are shared."""
        self.counts: Counter[Any] = Counter()
        self.recounted: set[int] = set()
        self.places_forgotten: set[int] = set()
        self.projects = {PROJECT, OTHER}
        self.erased: dict[int, uuid.UUID] = {}
        """The mark each erased photo left, by its key."""
        self.last_key = 8
        self.covered: dict[uuid.UUID, set[uuid.UUID]] = {}
        self.bound = False

    def photo(self, image: uuid.UUID, key: int, **flags: Any) -> None:
        self.photos[image] = {
            'project_id': PROJECT,
            'image_id': image,
            'photo_key': key,
            'taken_local': None,
            **_SHOWN,
            **flags,
        }

    def rule(self, rule: uuid.UUID, key: int, kind: str, **over: Any) -> None:
        self.rules[rule] = {
            'rule_key': key,
            'project_id': PROJECT,
            'rule_id': rule,
            'subject_kind': kind,
            'subject': {},
            'level': 'block',
            'enabled': True,
            'note': None,
            'revision': 1,
            'created_at': T0,
            'updated_at': T0,
            'entity_id': None,
            **over,
        }

    def photo_keys(self) -> set[int]:
        return {p['photo_key'] for p in self.photos.values()}

    def image_of(self, photo_key: int) -> uuid.UUID:
        return next(i for i, p in self.photos.items() if p['photo_key'] == photo_key)


class Repo:
    """``src.db.repos.backup_visibility`` over :class:`Library`."""

    CARRIED = tuple(_SHOWN)

    @staticmethod
    def project_ids(db: Library) -> set[uuid.UUID]:
        return db.projects

    @staticmethod
    def photo_pages(db: Library) -> list[Any]:
        return [[dict(p) for p in sorted(db.photos.values(), key=lambda p: p['photo_key'])]]

    @staticmethod
    def photos_named(db: Library, _projects: Any, images: Any) -> list[Any]:
        return [dict(p) for i, p in db.photos.items() if i in set(images)]

    @staticmethod
    def last_photo_key(db: Library) -> int:
        return db.last_key

    @staticmethod
    def erased_photo_pages(db: Library, project: uuid.UUID, above: int) -> list[Any]:
        found = {k: i for k, i in db.erased.items() if project == PROJECT and k > above}
        return [[{'key1': k, 'wire1': i} for k, i in found.items()]]

    @staticmethod
    def set_state(db: Library, rows: Any) -> None:
        for row in rows:
            db.photos[db.image_of(row['b_key'])].update({f: row[f] for f in Repo.CARRIED})

    @staticmethod
    def insert_timeline_sync(db: Library, _project: uuid.UUID, deltas: Any) -> None:
        for delta in deltas:
            db.counts[delta.key] += delta.n

    @staticmethod
    def recount_persons_of_photos_sync(db: Library, keys: Any) -> None:
        db.recounted |= set(keys)

    @staticmethod
    def forget_places(db: Library, keys: Any) -> None:
        db.places_forgotten |= set(keys)

    @staticmethod
    def unwithdrawn_claims(db: Library, photo_keys: Any, kind: str) -> list[Any]:
        gone = {c.get('withdraws_claim_id') for c in db.claims}
        return [
            c
            for c in db.claims
            if c['kind'] == kind and c['photo_key'] in set(photo_keys) and c['claim_id'] not in gone
        ]

    @staticmethod
    def drop_releases(db: Library, rows: Any) -> None:
        for row in rows:
            del db.decisions[row['b_photo'], row['b_rule']]

    @staticmethod
    def append_claims(db: Library, rows: Any) -> None:
        db.claims += rows

    @staticmethod
    def policy_rows(db: Library) -> list[Any]:
        return [dict(r) for r in db.policies.values()]

    @staticmethod
    def put_policies(db: Library, rows: Any) -> None:
        db.policies.update({r['project_id']: dict(r) for r in rows})

    @staticmethod
    def location_rows(db: Library) -> list[Any]:
        return [{'project_id': p, 'location_policy': v} for p, v in db.locations.items()]

    @staticmethod
    def put_locations(db: Library, rows: Any) -> None:
        db.locations.update({r['project_id']: r['location_policy'] for r in rows})

    @staticmethod
    def rule_rows(db: Library) -> list[Any]:
        return [dict(r) for r in db.rules.values()]

    @staticmethod
    def entity_keys(db: Library, _projects: Any, ids: Any) -> dict[Any, int]:
        return {(PROJECT, i): db.entities[i] for i in ids if i in db.entities}

    @staticmethod
    def put_rules(db: Library, rows: Any) -> None:
        for row in rows:
            held = db.rules.get(row['rule_id'])
            key = held['rule_key'] if held else 100 + len(db.rules)
            named = row['subject'].get('entity_key')
            entity = next((i for i, k in db.entities.items() if k == named), None)
            db.rules[row['rule_id']] = {**row, 'rule_key': key, 'entity_id': entity}

    @staticmethod
    def rule_keys(db: Library) -> dict[Any, int]:
        return {(r['project_id'], i): r['rule_key'] for i, r in db.rules.items()}

    @staticmethod
    def album_photo_pages(db: Library, _project: uuid.UUID, album: uuid.UUID) -> list[Any]:
        return [[{'image_id': i} for a, i in sorted(db.members) if a == album]]

    @staticmethod
    def person_photo_pages(db: Library, person_key: int) -> list[Any]:
        return [[{'image_id': i} for i in db.faces.get(person_key, [])]]

    @staticmethod
    def merged_persons(_db: Library) -> dict[int, int]:
        return {}

    @staticmethod
    def decision_pages(db: Library) -> list[Any]:
        by_key = {r['rule_key']: r for r in db.rules.values()}
        return [
            [
                {
                    'project_id': PROJECT,
                    'photo_key': photo,
                    'rule_key': rule,
                    'image_id': db.image_of(photo),
                    'rule_id': by_key[rule]['rule_id'],
                    'decision': decision,
                }
                for (photo, rule), decision in db.decisions.items()
                if photo in db.photo_keys()  # a decision goes with its photo (the cascade)
            ]
        ]

    @staticmethod
    def decisions_of(db: Library, keys: Any) -> dict[Any, str]:
        return {k: v for k, v in db.decisions.items() if k[0] in set(keys)}

    @staticmethod
    def put_decisions(db: Library, rows: Any) -> None:
        db.decisions.update({(r['photo_key'], r['rule_key']): r['decision'] for r in rows})

    @staticmethod
    def candidate_pages(db: Library) -> list[Any]:
        by_key = {r['rule_key']: r for r in db.rules.values()}
        return [
            [
                {
                    'project_id': PROJECT,
                    'image_id': db.image_of(photo),
                    'rule_id': by_key[rule]['rule_id'],
                    'evidence': 'face',
                    'score': 0.5,
                }
                for rule, photo in sorted(db.candidates)
                if photo in db.photo_keys()
            ]
        ]

    @staticmethod
    def candidates_held(db: Library, rules: Any, photos: Any) -> set[tuple[int, int]]:
        return db.candidates & {(r, p) for r in rules for p in photos}

    @staticmethod
    def add_candidates(db: Library, rows: Any) -> None:
        db.candidates |= {(r['rule_key'], r['photo_key']) for r in rows}

    @staticmethod
    def shared_member_pages(db: Library) -> list[Any]:
        return [
            [
                {
                    'project_id': PROJECT,
                    'album_id': album,
                    'image_id': image,
                    'entity_key': db.entities[album],
                    'photo_key': db.photos[image]['photo_key'],
                }
                for album, image in sorted(db.members)
                if image in db.photos
            ]
        ]

    @staticmethod
    def members_held(db: Library, _projects: Any, albums: Any, images: Any) -> set[Any]:
        return {(a, i) for a, i in db.members if a in set(albums) and i in set(images)}

    @staticmethod
    def remove_members(db: Library, rows: Any) -> None:
        albums = {key: album for album, key in db.entities.items()}
        db.members -= {(albums[r['b_entity']], db.image_of(r['b_photo'])) for r in rows}


class Rules:
    """``src.db.repos.backup_rules``: ``Library.covered`` holds the images each rule finds in the photos' own data."""

    @staticmethod
    def bind_library(db: Library, _project: uuid.UUID, _classes: Any = ()) -> None:
        db.bound = True

    @staticmethod
    def _covers(db: Library, rule: Any) -> set[uuid.UUID]:
        assert db.bound
        decided = {
            d: {
                db.image_of(p)
                for (p, r), v in db.decisions.items()
                if r == rule['rule_key'] and v == d
            }
            for d in ('forced', 'released')
        }
        return (db.covered.get(rule['rule_id'], set()) - decided['released']) | decided['forced']

    @staticmethod
    def covered_photo_pages(db: Library, _scope: Any, rule: Any) -> list[Any]:
        return [[dict(db.photos[i]) for i in sorted(Rules._covers(db, rule))]]

    @staticmethod
    def not_covered(db: Library, _scope: Any, rule: Any, keys: Any) -> set[int]:
        return {k for k in keys if db.image_of(k) not in Rules._covers(db, rule)}


def _pair() -> tuple[Library, Library]:
    """What the library holds now, and the copy of another day. Person keys differ on the two sides."""
    live, copy = Library(), Library()
    now: dict[uuid.UUID, dict[str, Any]]
    now = {A: {'hidden': True}, B: {'trashed_at': T0}, C: {'locked': True, 'hidden': True}}
    now |= {D: {'archived': True}, E: {}}
    for key, (image, flags) in enumerate(now.items(), start=1):
        live.photo(image, key, **flags)
        copy.photo(image, key, **({'hidden': True} if image == E else {}))
    copy.photo(F, 6, hidden=True)
    live.entities = {ALBUM: 7, PERSON: 8, NEW_PERSON: 9}
    copy.entities = {ALBUM: 7, PERSON: 3}
    live.members = {(ALBUM, A), (ALBUM, E)}
    copy.members = {(ALBUM, A), (ALBUM, B), (ALBUM, F)}
    live.policies = {
        PROJECT: {'project_id': PROJECT, 'plate_shares': 'hide', 'updated_by_user_key': 5}
    }
    copy.policies = {
        PROJECT: {'project_id': PROJECT, 'plate_shares': 'show', 'updated_by_user_key': None},
        OTHER: {'project_id': OTHER, 'plate_shares': 'hide', 'updated_by_user_key': None},
    }
    live.locations = {PROJECT: 'drop'}
    copy.locations = {PROJECT: 'store', OTHER: 'drop'}
    live.rule(PERSON_RULE, 1, 'person', subject={'entity_key': 8}, entity_id=PERSON)
    live.rule(NEW_RULE, 2, 'person', subject={'entity_key': 9}, entity_id=NEW_PERSON)
    live.rule(ALBUM_RULE, 3, 'album', subject={'entity_key': 7}, entity_id=ALBUM)
    live.rule(DATE_RULE, 4, 'date_range', enabled=False)
    copy.rule(DATE_RULE, 4, 'date_range')
    live.faces = {9: [D]}
    live.decisions = {(2, 3): 'released'}
    live.candidates = {(1, 3)}
    return live, copy


def _carry(monkeypatch: pytest.MonkeyPatch, source: Any, onto: Any, since: Any = None) -> Any:
    # the repository, and the two modules that keep the counts
    for name in ('repo', 'photo_state', 'gallery_state'):
        monkeypatch.setattr(visibility, name, Repo)
    monkeypatch.setattr(visibility, 'rules_repo', Rules)
    return visibility.carry_visibility(source, onto, {5: 2}, since)


def test_the_restored_copy_hides_what_the_library_hides_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()

    carried = _carry(monkeypatch, live, copy)

    erased_at = copy.photos[F]['trashed_at']
    assert erased_at is not None
    assert carried.kept_in_trash == 1
    flags = {i: {f: p[f] for f in _SHOWN if p[f]} for i, p in copy.photos.items()}
    assert flags == {
        A: {'hidden': True},
        B: {'trashed_at': T0},
        C: {'hidden': True, 'locked': True},
        D: {'archived': True},
        E: {},
        # erased since the dump: back in the trash, out of sight
        F: {'hidden': True, 'archived': True, 'trashed_at': erased_at},
    }
    kinds = {(c['photo_key'], c['kind']) for c in copy.claims}
    assert {(1, 'hidden_set'), (2, 'trashed'), (3, 'locked_set'), (4, 'archived_set')} <= kinds
    at = {c['photo_key']: c['at'] for c in copy.claims if c['kind'] == 'trashed'}
    assert at == {2: T0, 6: erased_at}


def _counted(photo: dict[str, Any]) -> Any:
    marks = (photo['taken_local'], photo['trashed_at'], photo['hidden'], photo['archived'])
    bucket, vis = tallies.timeline_key(*marks, photo['locked'])
    return (('bucket', bucket), ('vis', vis))


def test_the_marks_written_move_the_counts_with_them(monkeypatch: pytest.MonkeyPatch) -> None:
    live, copy = _pair()
    before = Counter(_counted(p) for p in copy.photos.values())

    _carry(monkeypatch, live, copy)

    assert copy.photos[F]['trashed_at'] is not None
    moved = Counter(_counted(p) for p in copy.photos.values())
    moved.subtract(before)
    assert {k: n for k, n in copy.counts.items() if n} == {k: n for k, n in moved.items() if n}
    assert copy.counts
    # the photos a person sees or no longer sees (the archived one is still seen)
    assert copy.recounted == {1, 2, 3, 5}


def test_a_photo_moved_since_the_dump_shows_where_it_is_now_and_no_old_place_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()
    live.photos[A].update(_AWAY)
    copy.photos[A].update(_HOME)
    live.photos[D].update(_HOME)
    copy.photos[D].update(_HOME)

    _carry(monkeypatch, live, copy)

    assert {f: copy.photos[A][f] for f in _AWAY} == _AWAY
    assert copy.places_forgotten == {1}
    assert 'capture_corrected' in {c['kind'] for c in copy.claims if c['photo_key'] == 1}


def test_the_undo_keeps_what_was_added_after_the_dump_and_keeps_back_what_was_erased_since(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()
    added = uuid.UUID(int=16)
    live.photo(added, 8)

    record = _carry(monkeypatch, live, copy).record

    assert record[visibility.PHOTOS_ADDED] == [[8, 8]]
    del copy.photos[D]  # erased after the restore
    carried = _carry(monkeypatch, copy, live, record)

    assert live.photos[added]['trashed_at'] is None
    assert not live.photos[added]['hidden']
    assert live.photos[D]['trashed_at'] is not None
    assert live.photos[D]['hidden']
    assert carried.kept_in_trash == 1


def test_the_undo_keeps_back_a_photo_added_again_and_erased_in_the_restored_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both photos came after the dump, so the copy lacks them. One was put into the restored library again and
    erased there; the other it erased before the dump, which says nothing of the copy the kept library has."""
    live, copy = _pair()
    again, before = uuid.UUID(int=16), uuid.UUID(int=17)
    live.photo(again, 9)
    live.photo(before, 10)
    copy.erased = {7: before}

    record = _carry(monkeypatch, live, copy).record
    copy.erased[copy.last_key + 1] = again
    carried = _carry(monkeypatch, copy, live, record)

    assert record[visibility.LAST_PHOTO] == [8]
    assert live.photos[again]['trashed_at'] is not None
    assert live.photos[again]['hidden']
    assert live.photos[before]['trashed_at'] is None
    assert carried.kept_in_trash == 1


def test_the_record_of_the_photos_added_after_the_dump_does_not_grow_with_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is kept in the restore's own row, which every list of backup runs reads: runs of keys, not photos."""
    live, copy = _pair()
    live.photo(uuid.UUID(int=99), 0)
    for n in range(20):
        live.photo(uuid.UUID(int=100 + n), 8 + n)

    record = _carry(monkeypatch, live, copy).record

    assert record[visibility.PHOTOS_ADDED] == [[0, 0], [8, 27]]


def test_the_undo_leaves_a_photo_the_dump_missed_although_its_key_is_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A photo added while the dump ran can hold a key below the copy's highest, here the one of ``F``."""
    live, copy = _pair()
    missed = uuid.UUID(int=16)
    live.photo(missed, 6)

    record = _carry(monkeypatch, live, copy).record
    carried = _carry(monkeypatch, copy, live, record)

    assert carried.kept_in_trash == 0
    assert live.photos[missed]['trashed_at'] is None
    assert not live.photos[missed]['hidden']


def test_a_library_the_current_database_no_longer_holds_keeps_its_photos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its shares all end, and restoring a deleted library must not fill its trash."""
    live, copy = _pair()
    live.photos.clear()
    live.projects = {OTHER}

    assert _carry(monkeypatch, live, copy).kept_in_trash == 0
    assert copy.photos[A]['trashed_at'] is None


def test_a_release_undone_since_the_dump_does_not_come_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()
    keys = {i: r['rule_key'] for i, r in copy.rules.items()}
    release = {
        'claim_id': 9,
        'project_id': PROJECT,
        'photo_key': 1,
        'kind': 'exclusion_released',
        'payload': {'rule_id': str(DATE_RULE)},
    }
    copy.claims = [release]
    # released in the copy, no decision now; a forced one only the copy holds stays
    copy.decisions = {(1, keys[DATE_RULE]): 'released', (4, keys[DATE_RULE]): 'forced'}

    _carry(monkeypatch, live, copy)

    assert (1, keys[DATE_RULE]) not in copy.decisions
    assert copy.decisions[4, keys[DATE_RULE]] == 'forced'
    assert [c['withdraws_claim_id'] for c in copy.claims if c['kind'] == 'withdraw'] == [9]


def test_a_position_undone_since_the_dump_is_withdrawn_from_the_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()
    live.photos[A].update(_HOME)
    copy.photos[A].update(_AWAY)
    copy.claims = [
        {
            'claim_id': 5,
            'project_id': PROJECT,
            'photo_key': 1,
            'kind': 'capture_corrected',
            'payload': _PLACED[0]['payload'],
        }
    ]

    _carry(monkeypatch, live, copy)

    assert {f: copy.photos[A][f] for f in _HOME} == _HOME
    assert [c['withdraws_claim_id'] for c in copy.claims if c['kind'] == 'withdraw'] == [5]


def test_the_restored_copy_takes_the_current_privacy_and_location_policies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()

    _carry(monkeypatch, live, copy)

    assert copy.policies[PROJECT] == {
        'project_id': PROJECT,
        'plate_shares': 'hide',
        'updated_by_user_key': 2,
    }
    assert copy.policies[OTHER]['plate_shares'] == 'hide'
    assert copy.locations == {PROJECT: 'drop', OTHER: 'drop'}


def test_the_restored_copy_keeps_out_what_the_rules_keep_out_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()

    _carry(monkeypatch, live, copy)

    keys = {i: r['rule_key'] for i, r in copy.rules.items()}
    assert copy.rules[DATE_RULE]['enabled'] is False
    assert copy.rules[PERSON_RULE]['subject'] == {'entity_key': 3}
    # the copy does not know the person: the rule names nobody and covers by its candidates alone
    assert copy.rules[NEW_RULE]['subject'] == {'entity_key': 0}
    assert (keys[NEW_RULE], 4) in copy.candidates
    assert (keys[PERSON_RULE], 3) in copy.candidates
    # the album rule covers what joined the album since (the copy's own photos it covers by itself, so that
    # taking one out still frees it); the person's release still wins
    assert copy.decisions == {
        (5, keys[ALBUM_RULE]): 'forced',
        (2, keys[ALBUM_RULE]): 'released',
    }
    assert {c['kind'] for c in copy.claims} >= {'exclusion_forced', 'exclusion_released'}


def test_a_photo_a_rule_finds_now_is_forced_where_the_copy_would_not_find_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()
    live.rules[DATE_RULE]['enabled'] = True
    live.covered = {DATE_RULE: {A, C, D}, PERSON_RULE: {E}}
    live.decisions[4, 4] = 'released'  # a person let D through
    copy.covered = {DATE_RULE: {C}}

    _carry(monkeypatch, live, copy)

    key = copy.rules[DATE_RULE]['rule_key']
    assert {p: d for (p, r), d in copy.decisions.items() if r == key} == {
        1: 'forced',
        4: 'released',
    }
    said = [(c['photo_key'], c['payload']) for c in copy.claims if c['kind'] == 'exclusion_forced']
    assert (1, {'rule_id': str(DATE_RULE)}) in said


def test_a_photo_taken_out_of_a_shared_album_stays_out_and_the_undo_keeps_the_later_adds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live, copy = _pair()

    record = _carry(monkeypatch, live, copy).record

    # B was taken out since the dump; F the library no longer holds, so the copy's row stays
    assert copy.members == {(ALBUM, A), (ALBUM, F)}
    assert [
        (c['photo_key'], c['subject_entity_key'])
        for c in copy.claims
        if c['kind'] == 'member_removed'
    ] == [(2, 7)]
    assert record == {visibility.ALBUM_MEMBERS: [[str(ALBUM), str(E)]]}

    copy.members = {(ALBUM, F)}  # A taken out after the restore
    _carry(monkeypatch, copy, live, record)

    assert live.members == {(ALBUM, E)}
    # the copy never knew the person: the undo leaves the kept database's rule naming them
    assert live.rules[NEW_RULE]['subject'] == {'entity_key': 9}
