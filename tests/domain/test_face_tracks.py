"""The tracks of a video's faces: the split at a cut, the faces nobody followed and the exemplar (pure)."""

from __future__ import annotations

from src.domain.face_tracks import TrackFace, build_tracks, exemplar_of


def face(
    key: int,
    track: int | None,
    t_s: float,
    *,
    segment: int = 0,
    quality: float | None = 0.5,
    confirmed: bool = False,
    held: bool = False,
) -> TrackFace:
    return TrackFace(key, track, t_s, segment, quality, confirmed, held)


def test_two_people_the_tracker_kept_apart_never_share_a_track() -> None:
    faces = [face(1, 1, 0.0), face(2, 2, 0.0), face(3, 1, 2.0), face(4, 2, 2.0)]
    tracks, renumbered = build_tracks(faces, first_free=3)
    assert [(t.track_no, t.face_keys) for t in tracks] == [(1, (1, 3)), (2, (2, 4))]
    assert renumbered == {}


def test_a_person_who_leaves_and_returns_is_two_tracks() -> None:
    faces = [face(1, 1, 0.0), face(2, 1, 2.0), face(3, 7, 30.0), face(4, 7, 32.0)]
    tracks, _ = build_tracks(faces, first_free=8)
    assert [(t.track_no, t.start_s, t.end_s, t.n_faces) for t in tracks] == [
        (1, 0.0, 2.0, 2),
        (7, 30.0, 32.0, 2),
    ]


def test_a_track_never_spans_a_cut() -> None:
    faces = [
        face(1, 1, 0.0),
        face(2, 1, 2.0),
        face(3, 1, 4.0, segment=1),
        face(4, 1, 6.0, segment=1),
    ]
    tracks, renumbered = build_tracks(faces, first_free=2)
    assert [(t.track_no, t.face_keys) for t in tracks] == [(1, (1, 2)), (2, (3, 4))]
    assert renumbered == {3: 2, 4: 2}


def test_two_faces_of_one_frame_never_share_a_track() -> None:
    # face path P gives every face of a person box that person's number, so a crowd shot has several faces
    # on one number; two faces of one frame are two people (the same-frame rule), so the later ones leave
    faces = [face(1, 5, 0.0), face(2, 5, 0.0), face(3, 5, 0.0), face(4, 5, 2.0)]
    tracks, renumbered = build_tracks(faces, first_free=6)
    assert [(t.track_no, t.face_keys) for t in tracks] == [(5, (1, 4)), (6, (2,)), (7, (3,))]
    assert renumbered == {2: 6, 3: 7}


def test_the_face_a_person_confirmed_keeps_the_number_of_its_frame() -> None:
    faces = [face(1, 5, 0.0), face(2, 5, 0.0, confirmed=True), face(3, 5, 0.0, held=True)]
    tracks, renumbered = build_tracks(faces, first_free=6)
    assert [(t.track_no, t.face_keys) for t in tracks] == [(5, (2,)), (6, (1,)), (7, (3,))]
    assert renumbered == {1: 6, 3: 7}


def test_a_crowded_frame_split_is_stable_on_a_second_run() -> None:
    faces = [face(1, 5, 0.0), face(2, 5, 0.0), face(3, 5, 2.0)]
    tracks, renumbered = build_tracks(faces, first_free=6)
    stored = [face(f.face_key, renumbered.get(f.face_key, f.track_no), f.t_s) for f in faces]
    again, renumbered_again = build_tracks(stored, first_free=8)
    assert [(t.track_no, t.face_keys) for t in again] == [(t.track_no, t.face_keys) for t in tracks]
    assert renumbered_again == {}


def test_a_face_the_tracker_did_not_follow_is_a_track_of_its_own() -> None:
    faces = [face(1, 1, 0.0), face(2, None, 1.0), face(3, None, 2.0)]
    tracks, renumbered = build_tracks(faces, first_free=2)
    assert [(t.track_no, t.face_keys) for t in tracks] == [(1, (1,)), (2, (2,)), (3, (3,))]
    assert renumbered == {2: 2, 3: 3}


def test_a_second_run_on_the_stored_numbers_makes_the_same_tracks_and_renumbers_nothing() -> None:
    faces = [face(1, 1, 0.0), face(2, 1, 4.0, segment=1), face(3, None, 1.0)]
    tracks, renumbered = build_tracks(faces, first_free=2)
    stored = [
        face(f.face_key, renumbered.get(f.face_key, f.track_no), f.t_s, segment=f.segment_no)
        for f in faces
    ]
    again, nothing = build_tracks(stored, first_free=4)
    assert again == tracks
    assert nothing == {}


def test_the_exemplar_is_the_best_quality_face_and_the_earliest_on_a_tie() -> None:
    faces = [
        face(1, 1, 0.0, quality=0.4),
        face(2, 1, 1.0, quality=0.9),
        face(3, 1, 2.0, quality=0.9),
    ]
    assert exemplar_of(faces).face_key == 2
    (track,), _ = build_tracks(faces, first_free=2)
    assert (track.exemplar_face_key, track.start_s, track.end_s) == (2, 0.0, 2.0)


def test_a_face_without_a_quality_loses_to_one_with() -> None:
    assert exemplar_of([face(1, 1, 0.0, quality=None), face(2, 1, 1.0, quality=0.1)]).face_key == 2


def test_a_confirmed_face_stays_the_exemplar_then_the_one_a_run_chose() -> None:
    best = face(1, 1, 0.0, quality=0.99)
    assert exemplar_of([best, face(2, 1, 1.0, quality=0.2, held=True)]).face_key == 2
    assert (
        exemplar_of(
            [
                best,
                face(2, 1, 1.0, quality=0.2, held=True),
                face(3, 1, 2.0, quality=0.1, confirmed=True),
            ]
        ).face_key
        == 3
    )
