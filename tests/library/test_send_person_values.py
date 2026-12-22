"""What a person set stays a person's after the copy: the project records it as a claim of the combine
(carried decider: human), and a later re-read of the file (``source_backfill``, a refreshed file) keeps
those fields of the capture row.

Offline: claims are built by the real builders; the rows are fakes. The same over real rows is in
``test_send_carries_corrections.py`` (marker ``db``).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import pytest
from pydantic import ValidationError

from src.domain import import_fields
from src.domain.claim_builders_combine import carried_photo_values
from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.claim_payloads import CaptureCorrected
from src.domain.claims import commit
from src.domain.person_capture import claimed_fields
from src.services.projects.combine.corrections import person_set
from src.services.record import person_capture
from src.services.source_backfill import capture as backfill
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=3)
FILE_TIME = dt.datetime.fromisoformat('2024-03-05T14:22:11')
SET_TIME = dt.datetime.fromisoformat('2023-07-01T09:00:00')


def _row(**over: Any) -> dict[str, Any]:
    return {
        'photo_key': 7,
        'taken_local': FILE_TIME,
        'taken_utc': None,
        'offset_minutes': None,
        'time_source': 'exif_original',
        'offset_source': 'none',
        'time_precision': 'second',
        'has_location': True,
        'lat': 48.0,
        'lon': 2.0,
        'altitude_m': 30.0,
        'location_accuracy_m': None,
        'heading_deg': None,
        'location_precision': 'exact',
        'gps_speed_mps': None,
        'gps_direction_ref': None,
        'gps_datum': None,
        'title': 'from the file',
        'caption': None,
        'camera_make': 'Canon',
        'exif_status': 'ok',
        **over,
    }


def _set_row() -> dict[str, Any]:
    return _row(
        taken_local=SET_TIME,
        time_source='user',
        lat=10.0,
        lon=20.0,
        altitude_m=None,
        title='',
        caption='mine',
    )


def _claims(said: set[str], row: dict[str, Any]) -> list[Any]:
    drafts = carried_photo_values(7, row, frozenset(said), job_id='j', source_slug='lib', op_id='o')
    return [
        commit(d, claim_id=n, at=dt.datetime(2026, 12, 22, tzinfo=dt.UTC))
        for n, d in enumerate(drafts, 1)
    ]


def test_the_copy_records_each_value_a_person_set_as_their_claim() -> None:
    claims = _claims({'time', 'place', 'title', 'caption'}, {**_set_row(), 'title': None})
    assert [(c.kind, c.actor_kind, c.carried_actor_kind) for c in claims] == [
        (ClaimKind.CAPTURE_CORRECTED, ActorKind.COMBINE, ActorKind.HUMAN),
        (ClaimKind.TEXT_SET, ActorKind.COMBINE, ActorKind.HUMAN),
    ]
    time_and_place, texts = (c.payload for c in claims)
    assert (time_and_place.taken_local, time_and_place.place_held) == (SET_TIME, True)
    # a claim is never changed, so a position in one would outlive a later location policy
    assert (time_and_place.lat, time_and_place.lon) == (None, None)
    assert (texts.title, texts.caption) == ('', 'mine')  # a cleared title stays cleared
    assert claimed_fields(claims) == {'time', 'place', 'title', 'caption'}


def test_a_position_the_project_dropped_is_in_no_claim() -> None:
    claims = _claims({'place'}, _row(lat=None, lon=None))
    assert claims == []


def test_a_held_position_counts_as_set_for_an_import_and_names_no_coordinate() -> None:
    (claim,) = _claims({'place'}, _set_row())
    assert (claim.payload.place_held, claim.payload.lat) == (True, None)
    assert import_fields._sets_place(claim.payload)
    with pytest.raises(ValidationError):
        CaptureCorrected(lat=1.0, lon=2.0, place_held=True, location_source='user')


def test_what_the_library_folded_from_a_person_counts_as_set() -> None:
    state = {
        'time_source': 'camera_clock',
        'location_source': 'exif',
        'title': 'from the file',
        'caption': 'mine',
    }
    assert person_set([_row()], [state], []) == {'time', 'caption'}
    assert person_set([_row()], [], []) == frozenset()
    assert person_set([_set_row()], [], _claims({'place'}, _set_row())) == {'place'}


class _Held:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        claims: list[Any],
        held: dict[str, Any],
        library: bool,
    ) -> None:
        self.asked: list[list[int]] = []

        async def is_library(_s: Any, _p: Any) -> bool:
            return library

        async def load(_s: Any, keys: Any) -> dict[int, list[Any]]:
            return dict.fromkeys(keys, claims)

        async def captures(_s: Any, keys: Any) -> list[dict[str, Any]]:
            self.asked.append(sorted(keys))
            return [held]

        monkeypatch.setattr(person_capture, 'is_library', is_library)
        monkeypatch.setattr(person_capture, 'load_photo_claims', load)
        monkeypatch.setattr(person_capture, 'captures_for_update', captures)


def _reread(policy: str = 'store') -> list[Any]:
    reread = _row(camera_make='Nikon')
    return asyncio.run(
        person_capture.keep_person_set(fake_session(), PROJECT, [reread], policy=policy)
    )


def test_a_reread_keeps_what_a_person_set_and_takes_the_rest_from_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = _set_row()
    _Held(monkeypatch, _claims({'time', 'place', 'title', 'caption'}, held), held, library=False)
    (row,) = _reread()
    assert {
        k: row[k] for k in ('taken_local', 'time_source', 'lat', 'lon', 'title', 'caption')
    } == {
        'taken_local': SET_TIME,
        'time_source': 'user',
        'lat': 10.0,
        'lon': 20.0,
        'title': '',
        'caption': 'mine',
    }
    assert (row['camera_make'], row['altitude_m']) == ('Nikon', None)


def test_a_stricter_location_policy_still_applies_to_a_kept_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = _set_row()
    _Held(monkeypatch, _claims({'place'}, held), held, library=False)
    (row,) = _reread('drop')
    assert (row['lat'], row['lon']) == (None, None)


def test_a_library_rereads_the_file_values_its_fold_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    held = _set_row()
    seen = _Held(monkeypatch, _claims({'time'}, held), held, library=True)
    (row,) = _reread()
    assert (row['taken_local'], seen.asked) == (FILE_TIME, [])


def test_the_backfill_stores_the_kept_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[Any] = []

    async def keep(_s: Any, _p: Any, rows: Any, *, policy: str) -> list[Any]:
        return [{**r, 'title': 'kept', 'policy': policy} for r in rows]

    async def store(_s: Any, _p: Any, *, capture: Any) -> None:
        stored.extend(capture)

    monkeypatch.setattr(backfill, 'keep_person_set', keep)
    monkeypatch.setattr(backfill, 'store_states', store)
    writes = backfill.CaptureWrites([_row()], [], backfill.CaptureCounts())
    asyncio.run(backfill.store_captures(fake_session(), PROJECT, writes, 'store'))
    assert [(r['title'], r['policy']) for r in stored] == [('kept', 'store')]
