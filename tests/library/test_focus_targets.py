"""``focus_targets``: where the viewer's "zoom to the sharpest face or the subject" key goes (plan 17 section 4)."""

from __future__ import annotations

from src.domain.focus_targets import FaceFacts, FocusPlace, SubjectFacts, focus_targets


def _face(key: int, *, sharp: float | None, side: int | None = 100) -> FaceFacts:
    x = key / 20
    return FaceFacts(face_key=key, box=(x, 0.1, x + 0.04, 0.2), sharpness=sharp, side_px=side)


def _keys(targets: list[FocusPlace]) -> list[int]:
    """The key of each face target, read back from its box."""
    return [round(t.box[0] * 20) for t in targets]


def test_faces_come_first_by_sharpness_then_side_then_key() -> None:
    faces = [
        _face(3, sharp=40.0, side=90),
        _face(1, sharp=80.0, side=64),
        _face(2, sharp=40.0, side=120),
        _face(4, sharp=40.0, side=120),
    ]
    got = focus_targets(faces, None, faces_shown=True)
    assert _keys(got) == [1, 2, 4, 3]
    assert [t.kind for t in got] == ['face'] * 4


def test_the_sharpest_face_is_named_and_the_others_are_numbered() -> None:
    got = focus_targets([_face(1, sharp=5.0), _face(2, sharp=9.0)], None, faces_shown=True)
    assert [t.label for t in got] == ['Sharpest face', 'Face 2']


def test_a_face_nobody_measured_is_numbered_not_called_the_sharpest() -> None:
    got = focus_targets([_face(1, sharp=None)], None, faces_shown=True)
    assert [t.label for t in got] == ['Face 1']


def test_a_face_with_no_sharpness_is_not_called_the_sharpest_and_comes_last() -> None:
    got = focus_targets([_face(1, sharp=None), _face(2, sharp=3.0)], None, faces_shown=True)
    assert [t.label for t in got] == ['Sharpest face', 'Face 2']
    assert _keys(got) == [2, 1]


def test_a_face_under_32_px_or_of_unknown_size_is_no_target() -> None:
    faces = [
        _face(1, sharp=9.0, side=31),
        _face(2, sharp=8.0, side=None),
        _face(3, sharp=7.0, side=32),
    ]
    got = focus_targets(faces, None, faces_shown=True)
    assert _keys(got) == [3]


def test_no_face_is_a_target_while_faces_are_not_shown() -> None:
    """Faces off, or an in-app action of blur or hide: the answer holds no face, only the subject."""
    subject = SubjectFacts(class_name='car', box=(0.2, 0.2, 0.8, 0.7))
    got = focus_targets([_face(1, sharp=9.0)], subject, faces_shown=False)
    assert [(t.kind, t.label) for t in got] == [('subject', 'Main subject: car')]


def test_the_subject_follows_the_faces_and_is_named_by_the_detectors_class() -> None:
    subject = SubjectFacts(class_name='Delivery Van', box=(0.2, 0.2, 0.8, 0.7))
    got = focus_targets([_face(1, sharp=9.0)], subject, faces_shown=True)
    assert [t.kind for t in got] == ['face', 'subject']
    assert got[1].label == 'Main subject: Delivery Van'


def test_a_subject_with_no_class_is_the_main_subject() -> None:
    got = focus_targets(
        [], SubjectFacts(class_name=None, box=(0.1, 0.1, 0.5, 0.5)), faces_shown=True
    )
    assert [t.label for t in got] == ['Main subject']


def test_no_faces_and_no_detections_is_no_target() -> None:
    assert focus_targets([], None, faces_shown=True) == []


def test_a_box_that_is_not_inside_the_frame_is_clamped() -> None:
    got = focus_targets(
        [], SubjectFacts(class_name='dog', box=(-0.1, 0.2, 1.2, 0.9)), faces_shown=True
    )
    assert got[0].box == (0.0, 0.2, 1.0, 0.9)
