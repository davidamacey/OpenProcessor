"""The pure rules of a file edited in place (docs/design/changed_file_same_photo_plan.md, sections 3 to 5)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.domain import photo_refresh as pr
from src.services.curation.ingest_library import face_id_of
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path

CREATED = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
CREATED_NS = int(CREATED.timestamp()) * 1_000_000_000
NEWER_NS = CREATED_NS + 5_000_000_000
OLDER_NS = CREATED_NS - 5_000_000_000
IMAGE_ID = 'a' * 32
SHA = '0123456789abcdef' + 'f' * 48


def at_key(
    photo_key: int = 1,
    *,
    state: str = 'present',
    kind: str = 'image',
    version: str | None = '1:10',
) -> pr.AtKeyFacts:
    return pr.AtKeyFacts(
        photo_key=photo_key,
        source_state=state,
        media_kind=kind,
        source_version=version,
        created_at=CREATED,
    )


def decide(
    *,
    folder_key: bool = True,
    held_key: int | None = None,
    at: tuple[pr.AtKeyFacts, ...] = (),
    version: str | None = '2:20',
    mtime_ns: int | None = NEWER_NS,
) -> pr.Decision:
    return pr.decide_path_identity(
        folder_key=folder_key, held_key=held_key, at_key=at, version=version, mtime_ns=mtime_ns
    )


# ---- file_version and edit evidence


def test_file_version_is_mtime_ns_colon_size() -> None:
    assert pr.file_version(1_700_000_000_123_456_789, 4096) == '1700000000123456789:4096'


def test_a_set_stored_version_that_differs_is_evidence() -> None:
    assert pr.has_edit_evidence('2:20', None, '1:10', CREATED)


def test_a_set_stored_version_that_matches_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('1:10', NEWER_NS, '1:10', CREATED)


def test_a_null_stored_version_with_a_newer_mtime_is_evidence() -> None:
    assert pr.has_edit_evidence('2:20', NEWER_NS, None, CREATED)


def test_a_null_stored_version_with_an_older_mtime_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('2:20', OLDER_NS, None, CREATED)


def test_a_null_stored_version_with_the_same_instant_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('2:20', CREATED_NS, None, CREATED)


def test_a_null_stored_version_without_an_mtime_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('2:20', None, None, CREATED)


def test_no_incoming_version_is_never_evidence() -> None:
    assert not pr.has_edit_evidence(None, NEWER_NS, '1:10', CREATED)
    assert not pr.has_edit_evidence(None, NEWER_NS, None, CREATED)


def test_a_naive_created_at_is_read_as_utc() -> None:
    naive = CREATED.replace(tzinfo=None)
    assert pr.has_edit_evidence('2:20', NEWER_NS, None, naive)
    assert not pr.has_edit_evidence('2:20', OLDER_NS, None, naive)


# ---- decide_path_identity: one case per numbered rule


def test_rule1_not_a_folder_key_with_a_holder_is_duplicate() -> None:
    d = decide(folder_key=False, held_key=7, at=(at_key(3),))
    assert (d.identity, d.photo_key, d.refusal_kind) == (pr.PathIdentity.DUPLICATE, 7, None)


def test_rule1_not_a_folder_key_without_a_holder_is_new() -> None:
    d = decide(folder_key=False, at=(at_key(3),))
    assert (d.identity, d.photo_key) == (pr.PathIdentity.NEW, None)


def test_rule2_two_present_photos_and_the_holder_is_one_of_them_is_duplicate() -> None:
    d = decide(held_key=2, at=(at_key(1), at_key(2)))
    assert (d.identity, d.photo_key) == (pr.PathIdentity.DUPLICATE, 2)


def test_rule2_two_present_photos_and_the_holder_is_elsewhere_is_refused() -> None:
    d = decide(held_key=9, at=(at_key(1), at_key(2)))
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'path_held_twice')


def test_rule2_two_present_photos_and_no_holder_is_refused() -> None:
    d = decide(at=(at_key(1), at_key(2)))
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'path_held_twice')


def test_rule2_a_missing_photo_does_not_count_as_a_second() -> None:
    d = decide(at=(at_key(1), at_key(2, state='missing')))
    assert d.identity is pr.PathIdentity.REFRESH
    assert d.photo_key == 1


def test_rule3_a_video_at_the_key_is_refused() -> None:
    d = decide(at=(at_key(1, kind='video'),))
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'content_changed_in_place')


def test_rule3_wins_over_a_holder_that_is_the_video() -> None:
    d = decide(held_key=1, at=(at_key(1, kind='video'),))
    assert d.identity is pr.PathIdentity.REFUSED


def test_rule4_the_holder_is_the_photo_with_a_new_version_is_touched() -> None:
    d = decide(held_key=1, at=(at_key(1),))
    assert (d.identity, d.photo_key, d.refusal_kind) == (pr.PathIdentity.TOUCHED, 1, None)


def test_rule4_the_holder_is_the_photo_with_the_same_version_is_duplicate() -> None:
    d = decide(held_key=1, at=(at_key(1),), version='1:10')
    assert (d.identity, d.photo_key) == (pr.PathIdentity.DUPLICATE, 1)


def test_rule4_the_holder_is_the_photo_without_a_version_is_duplicate() -> None:
    d = decide(held_key=1, at=(at_key(1),), version=None, mtime_ns=None)
    assert d.identity is pr.PathIdentity.DUPLICATE


def test_rule4_null_stored_version_with_an_older_mtime_is_duplicate() -> None:
    d = decide(held_key=1, at=(at_key(1, version=None),), mtime_ns=OLDER_NS)
    assert d.identity is pr.PathIdentity.DUPLICATE


def test_rule5_the_holder_elsewhere_is_a_conflict_answering_the_holder() -> None:
    d = decide(held_key=9, at=(at_key(1),))
    assert (d.identity, d.photo_key) == (pr.PathIdentity.CONFLICT, 9)


def test_rule6_a_photo_at_the_key_with_evidence_is_refresh() -> None:
    d = decide(at=(at_key(1),))
    assert (d.identity, d.photo_key, d.refusal_kind) == (pr.PathIdentity.REFRESH, 1, None)


def test_rule6_null_stored_version_with_a_newer_mtime_is_refresh() -> None:
    d = decide(at=(at_key(1, version=None),), mtime_ns=NEWER_NS)
    assert d.identity is pr.PathIdentity.REFRESH


def test_rule7_null_stored_version_with_an_older_mtime_is_refused_bit_rot() -> None:
    d = decide(at=(at_key(1, version=None),), mtime_ns=OLDER_NS)
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'content_changed_in_place')


def test_rule7_the_same_version_with_new_bytes_is_refused_bit_rot() -> None:
    d = decide(at=(at_key(1),), version='1:10')
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'content_changed_in_place')


def test_rule7_no_incoming_version_with_a_photo_at_the_key_is_refused() -> None:
    d = decide(at=(at_key(1),), version=None, mtime_ns=None)
    assert d.identity is pr.PathIdentity.REFUSED


def test_rule8_nothing_at_the_key_is_new() -> None:
    d = decide()
    assert (d.identity, d.photo_key) == (pr.PathIdentity.NEW, None)


def test_rule8_only_a_missing_photo_at_the_key_is_new() -> None:
    d = decide(at=(at_key(1, state='missing'),))
    assert d.identity is pr.PathIdentity.NEW


# ---- geometry


def geo(frame: int = 1, width: int = 1000, height: int = 1000) -> pr.Geometry:
    return pr.Geometry(frame=frame, width=width, height=height)


def test_geometry_kept_when_the_aspect_moves_by_0_4_percent() -> None:
    assert pr.geometry_kept(geo(width=1000), geo(width=1004))


def test_geometry_not_kept_when_the_aspect_moves_by_0_6_percent() -> None:
    assert not pr.geometry_kept(geo(width=1000), geo(width=1006))


def test_geometry_not_kept_when_the_frame_changes() -> None:
    assert not pr.geometry_kept(geo(frame=1), geo(frame=6))


def test_geometry_kept_for_identical_geometry() -> None:
    assert pr.geometry_kept(geo(), geo())


# ---- faces


FULL = (0.0, 0.0, 1.0, 1.0)


def old_face(
    key: int, box: tuple[float, float, float, float], kind: str = 'face_detector'
) -> pr.OldFace:
    return pr.OldFace(face_key=key, face_id=uuid.UUID(int=key), box=box, analyser_kind=kind)


def new_face(
    index: int, box: tuple[float, float, float, float], vector: tuple[float, ...] | None = None
) -> pr.NewFace:
    return pr.NewFace(index=index, box=box, vector=vector)


def seen_as(key: int, vector: tuple[float, ...] | None, kind: str = 'face_detector') -> pr.OldFace:
    """An old face with its embedding, somewhere the crop no longer has."""
    return pr.OldFace(key, uuid.UUID(int=key), FULL, kind, vector)


def toward(cosine: float) -> tuple[float, ...]:
    """A unit vector at ``cosine`` to ``(1, 0)``."""
    return (cosine, (1 - cosine * cosine) ** 0.5)


def test_iou_exactly_half_matches_and_keeps_the_old_id() -> None:
    plan = pr.match_faces([old_face(1, FULL)], [new_face(0, (0.0, 0.0, 1.0, 0.5))], True)
    assert plan.keep == (pr.KeptFace(index=0, face_id=uuid.UUID(int=1)),)
    assert plan.delete_keys == ()
    assert plan.insert == ()


def test_iou_below_half_does_not_match() -> None:
    plan = pr.match_faces([old_face(1, FULL)], [new_face(0, (0.0, 0.0, 1.0, 0.49))], True)
    assert plan.keep == ()
    assert plan.delete_keys == (1,)
    assert plan.insert == (0,)


def test_the_best_match_goes_first_and_matching_is_one_to_one() -> None:
    old = [old_face(1, (0.0, 0.0, 1.0, 1.0))]
    new = [new_face(0, (0.0, 0.0, 1.0, 0.6)), new_face(1, (0.0, 0.0, 1.0, 0.9))]
    plan = pr.match_faces(old, new, True)
    assert plan.keep == (pr.KeptFace(index=1, face_id=uuid.UUID(int=1)),)
    assert plan.insert == (0,)
    assert plan.delete_keys == ()


def test_each_old_face_pairs_with_its_own_new_face() -> None:
    a, b = (0.0, 0.0, 0.4, 0.4), (0.6, 0.6, 1.0, 1.0)
    plan = pr.match_faces([old_face(1, a), old_face(2, b)], [new_face(0, b), new_face(1, a)], True)
    assert {k.index: k.face_id for k in plan.keep} == {
        0: uuid.UUID(int=2),
        1: uuid.UUID(int=1),
    }


def test_an_unmatched_old_machine_face_is_deleted_and_an_unmatched_new_one_inserted() -> None:
    a, b = (0.0, 0.0, 0.3, 0.3), (0.7, 0.7, 1.0, 1.0)
    plan = pr.match_faces([old_face(1, a)], [new_face(0, b)], True)
    assert (plan.keep, plan.delete_keys, plan.insert) == ((), (1,), (0,))


def test_drawn_and_imported_faces_are_kept_out_of_matching_and_deletion() -> None:
    old = [
        old_face(1, FULL, 'face_drawn'),
        old_face(2, FULL, 'face_region_import'),
        old_face(3, (0.0, 0.0, 0.2, 0.2)),
    ]
    plan = pr.match_faces(old, [new_face(0, FULL)], True)
    assert plan.keep == ()
    assert plan.delete_keys == (3,)
    assert plan.insert == (0,)
    assert plan.drop_vector_keys == ()


def test_geometry_changed_deletes_every_machine_face_and_inserts_every_new_one() -> None:
    old = [old_face(1, FULL), old_face(2, (0.0, 0.0, 0.2, 0.2))]
    plan = pr.match_faces(old, [new_face(0, FULL), new_face(1, (0.5, 0.5, 0.9, 0.9))], False)
    assert plan.keep == ()
    assert plan.delete_keys == (1, 2)
    assert plan.insert == (0, 1)


def test_after_a_crop_a_new_face_with_the_same_embedding_keeps_the_old_face_and_its_claims() -> (
    None
):
    old = [seen_as(1, (1.0, 0.0)), seen_as(2, (0.0, 1.0))]
    new = [
        new_face(0, (0.5, 0.5, 0.9, 0.9), (0.0, 1.0)),
        new_face(1, (0.1, 0.1, 0.3, 0.3), (1.0, 0.0)),
    ]

    plan = pr.match_faces(old, new, False)

    assert [(k.index, k.face_id) for k in plan.keep] == [
        (0, uuid.UUID(int=2)),
        (1, uuid.UUID(int=1)),
    ]
    assert (plan.delete_keys, plan.insert) == ((), ()), (
        'a confirmed face and a rejected one both stay'
    )


def test_the_embedding_bar_is_the_one_that_assigns_a_face_to_a_person() -> None:
    from src.domain.person_identity import AUTO_COSINE

    old = [seen_as(1, (1.0, 0.0))]

    at = pr.match_faces(old, [new_face(0, FULL, toward(AUTO_COSINE + 1e-6))], False)
    below = pr.match_faces(old, [new_face(0, FULL, toward(AUTO_COSINE - 0.01))], False)

    assert [k.face_id for k in at.keep] == [uuid.UUID(int=1)]
    assert below.keep == ()
    assert (below.delete_keys, below.insert) == ((1,), (0,))


def test_after_a_crop_the_best_embedding_goes_first_and_the_match_is_one_to_one() -> None:
    old = [seen_as(1, (1.0, 0.0))]
    new = [new_face(0, FULL, toward(0.7)), new_face(1, FULL, toward(0.9))]

    plan = pr.match_faces(old, new, False)

    assert [(k.index, k.face_id) for k in plan.keep] == [(1, uuid.UUID(int=1))], 'the better of two'
    assert plan.insert == (0,)


def test_after_a_crop_a_face_without_an_embedding_is_not_matched() -> None:
    plan = pr.match_faces([seen_as(1, None)], [new_face(0, FULL, (1.0, 0.0))], False)
    other = pr.match_faces([seen_as(1, (1.0, 0.0))], [new_face(0, FULL, None)], False)

    assert plan.keep == () == other.keep
    assert plan.delete_keys == (1,)


def test_while_the_geometry_is_kept_the_embedding_is_not_what_matches() -> None:
    old = [pr.OldFace(1, uuid.UUID(int=1), (0.0, 0.0, 0.2, 0.2), 'face_detector', (1.0, 0.0))]
    new = [pr.NewFace(0, (0.6, 0.6, 0.9, 0.9), (1.0, 0.0))]

    assert pr.match_faces(old, new, True).keep == (), (
        'the boxes still fit: they decide, not the vectors'
    )


def test_a_drawn_face_is_never_matched_by_embedding() -> None:
    old = [seen_as(1, (1.0, 0.0), 'face_drawn')]

    plan = pr.match_faces(old, [new_face(0, FULL, (1.0, 0.0))], False)

    assert plan.keep == ()
    assert plan.drop_vector_keys == (1,)


def test_geometry_changed_drops_the_vectors_of_drawn_faces_but_keeps_them() -> None:
    old = [old_face(1, FULL, 'face_drawn'), old_face(2, FULL, 'face_region_import')]
    plan = pr.match_faces(old, [], False)
    assert plan.delete_keys == ()
    assert plan.drop_vector_keys == (1, 2)


def test_refreshed_face_id_is_deterministic_and_never_a_kept_face_id() -> None:
    first = pr.refreshed_face_id(IMAGE_ID, SHA, 0)
    assert first == pr.refreshed_face_id(IMAGE_ID, SHA, 0)
    assert first == uuid.uuid5(uuid.UUID(hex=IMAGE_ID), f'face:{SHA[:16]}:0')
    assert first != face_id_of(IMAGE_ID, 0)
    assert first != pr.refreshed_face_id(IMAGE_ID, SHA, 1)
    assert first != pr.refreshed_face_id(IMAGE_ID, 'e' * 64, 0)


# ---- the folder scan names the same version


def test_the_folder_scan_queue_key_is_file_version(tmp_path: Path) -> None:
    from src.services.curation.bulk_ingest.folder_scan import scan_folder
    from src.services.curation.bulk_ingest.source_queue import SourceQueue

    class Capture:
        def __init__(self) -> None:
            self.entries: list[Any] = []

        def meta_set(self, *_: object) -> None:
            return None

        def enqueue(self, chunk: list[Any]) -> tuple[int, int]:
            self.entries.extend(chunk)
            return len(chunk), 0

    photo = tmp_path / 'a.jpg'
    photo.write_bytes(b'x' * 123)
    queue = Capture()
    scan_folder(fake_as(SourceQueue, queue), tmp_path, extensions=['.jpg'], full=True)
    stat = photo.stat()
    assert [e.etag for e in queue.entries] == [pr.file_version(stat.st_mtime_ns, stat.st_size)]


@pytest.mark.parametrize('kind', pr.PIXEL_EDGE_KINDS)
def test_pixel_edge_kinds_are_analyser_kinds(kind: str) -> None:
    from src.db.models.analysis import ANALYSER_KINDS

    assert kind in ANALYSER_KINDS
