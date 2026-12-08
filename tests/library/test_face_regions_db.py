"""Names read from files against a real library (database tier, pending the wave run):

``.venv/bin/python -m pytest tests/library/test_face_regions_db.py -m db``

A region matched to the detected face, a region kept as a face of its own (no landmarks, no score), a
person found by its name key, a person's rejection that a re-run keeps, and a second run that writes no
claim and makes no face. The file reader is a fake; the capture reader itself is held to the real
ExifTool by ``engine/crates/op_media/tests/sidecar_real.rs``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.domain.capture_metadata import CaptureMetadata
from src.services.library.metadata import face_regions


pytestmark = pytest.mark.db


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    return new_people_world(pg)


def region(name: str, x: float, y: float, w: float, h: float) -> dict[str, Any]:
    return {
        'name': name, 'source': 'mwg', 'x': x, 'y': y, 'w': w, 'h': h,
        'applied_w': 4000, 'applied_h': 3000,
    }  # fmt: skip


ALICE = region('Alice', 0.2, 0.2, 0.2, 0.2)
"""Over the face ``put_faces`` makes: the box 0.1, 0.1, 0.3, 0.3."""
BOB = region('Bob', 0.7, 0.5, 0.1, 0.2)
"""Nowhere near a detected face."""


def seed(w: PeopleWorld) -> tuple[int, int]:
    """Photo 1 with one detected face and its detector answered; ``(photo key, face key)``."""
    (face,) = put_faces(w, [(look(0), 1)])
    photo = w.photo(1)
    w.sql(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'face_detector', (SELECT analyser_id FROM analysers "
        "WHERE name = 'people-test'), 'done')",
        photo, w.project,
    )  # fmt: skip
    return photo, face


def import_once(w: PeopleWorld, monkeypatch: pytest.MonkeyPatch, *regions: dict[str, Any]) -> Any:
    async def capture(keys: list[str]) -> list[CaptureMetadata]:
        return [CaptureMetadata(exif_status='ok', face_regions=list(regions)) for _ in keys]

    monkeypatch.setattr(
        face_regions.photo_path,
        'get_photo_path_client',
        lambda: SimpleNamespace(capture=capture),
    )

    async def go() -> Any:
        with w.bound():
            return await face_regions.import_page(w.project, 0)

    return asyncio.run(go())


def person_named(w: PeopleWorld, name: str) -> list[int]:
    rows = w.sql(
        "SELECT entity_key FROM entity_state WHERE project_id = %s AND kind = 'person' AND name = %s",
        w.project,
        name,
    )
    return [r[0] for r in rows]


def import_claims(w: PeopleWorld) -> int:
    return w.sql(
        "SELECT count(*) FROM claims WHERE project_id = %s AND actor = 'import:face_region'",
        w.project,
    )[0][0]


def faces_held(w: PeopleWorld) -> int:
    return w.sql('SELECT count(*) FROM faces WHERE project_id = %s', w.project)[0][0]


def test_a_region_confirms_the_face_it_covers_and_another_becomes_a_face_of_its_own(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    photo, face = seed(w)
    page = import_once(w, monkeypatch, ALICE, BOB)
    assert page is not None
    assert page[1].matched == 1
    assert page[1].new_faces == 1
    (alice,) = person_named(w, 'Alice')
    assert w.state(face) == (alice, 'confirmed')
    own = w.sql(
        'SELECT f.face_key, f.landmarks, f.det_score, f.side_px FROM faces f '
        'JOIN analysers a ON a.analyser_id = f.analyser_id '
        "WHERE f.project_id = %s AND a.kind = 'face_region_import'",
        w.project,
    )
    assert len(own) == 1
    assert own[0][1] is None
    assert own[0][2] is None
    assert own[0][3] is not None
    (bob,) = person_named(w, 'Bob')
    assert w.state(own[0][0]) == (bob, 'confirmed')
    assert photo


def test_a_second_run_over_the_same_files_writes_no_claim_and_makes_no_face(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    seed(w)
    import_once(w, monkeypatch, ALICE, BOB)
    claims = import_claims(w)
    faces = faces_held(w)
    import_once(w, monkeypatch, ALICE, BOB)
    assert import_claims(w) == claims
    assert faces_held(w) == faces
    assert len(person_named(w, 'Alice')) == 1


def test_a_person_with_the_name_is_found_not_made(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    _photo, face = seed(w)
    existing = w.person()
    w.sql(
        "UPDATE entity_state SET name = 'alice', name_key = 'alice' WHERE entity_key = %s", existing
    )
    import_once(w, monkeypatch, region('  ALICE ', 0.2, 0.2, 0.2, 0.2))
    assert w.state(face) == (existing, 'confirmed')
    assert (
        w.sql(
            "SELECT count(*) FROM entity_state WHERE project_id = %s AND kind = 'person'", w.project
        )[0][0]
        == 1
    )


def test_a_persons_rejection_of_an_imported_face_survives_a_re_run(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    photo, face = seed(w)
    import_once(w, monkeypatch, ALICE)
    (alice,) = person_named(w, 'Alice')
    w.reject(face, alice)
    assert w.state(face)[1] != 'confirmed'
    # a re-read of every photo (the route's run), and a new page that holds the same name again
    import_once(w, monkeypatch, ALICE)
    import_once(w, monkeypatch, ALICE, region('Alice', 0.7, 0.5, 0.1, 0.2))
    assert w.state(face) != (alice, 'confirmed')
    assert photo
