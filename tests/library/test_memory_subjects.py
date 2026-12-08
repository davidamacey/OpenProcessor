"""The subjects the framing reads: faces, person boxes and object boxes of each photo, by its stored size."""

from __future__ import annotations

from pathlib import Path

from src.db.repos import memory_subject_reads as reads
from src.domain.framing import PhotoSubject
from src.services.library import memory_subjects as ms


def test_each_photo_gets_its_own_faces_persons_and_objects() -> None:
    subjects = ms.subjects_from_rows(
        sizes=[(1, 6000, 4000), (2, 4000, 6000), (3, 3000, 3000)],
        faces=[(1, [0.1, 0.1, 0.2, 0.2]), (1, [0.5, 0.1, 0.6, 0.2]), (2, [0.3, 0.3, 0.4, 0.4])],
        boxes=[
            (1, [0.0, 0.0, 1.0, 1.0], 'person'),
            (1, [0.2, 0.2, 0.4, 0.4], 'dog'),
            (2, [0.2, 0.2, 0.4, 0.4], None),
        ],
    )
    assert subjects[1] == PhotoSubject(
        6000,
        4000,
        faces=((0.1, 0.1, 0.2, 0.2), (0.5, 0.1, 0.6, 0.2)),
        persons=((0.0, 0.0, 1.0, 1.0),),
        animals=((0.2, 0.2, 0.4, 0.4),),
    )
    assert subjects[2].faces == ((0.3, 0.3, 0.4, 0.4),)
    assert subjects[2].objects == ((0.2, 0.2, 0.4, 0.4),)
    assert subjects[3] == PhotoSubject(3000, 3000)


def test_a_box_of_a_photo_that_is_not_in_the_sizes_is_dropped() -> None:
    subjects = ms.subjects_from_rows(
        sizes=[(1, 100, 100)], faces=[(9, [0.1, 0.1, 0.2, 0.2])], boxes=[(9, [0, 0, 1, 1], None)]
    )
    assert set(subjects) == {1}


def test_a_person_box_is_recognised_by_the_class_name_not_an_index() -> None:
    subjects = ms.subjects_from_rows(
        sizes=[(1, 100, 100)], faces=[], boxes=[(1, [0, 0, 0.5, 0.5], ms.PERSON_CLASS)]
    )
    assert subjects[1].persons == ((0, 0, 0.5, 0.5),)
    assert subjects[1].objects == ()


def test_the_service_holds_no_sql_the_repository_does() -> None:
    assert not {n for n in dir(ms) if n.endswith('_SQL')}
    assert 'text(' not in Path(ms.__file__).read_text()
    assert {n for n in dir(reads) if n.endswith('_SQL')} == {
        'SIZES_SQL',
        'FACES_SQL',
        'BOXES_SQL',
        'CAPTURE_SQL',
    }


def test_every_animal_class_of_the_detector_is_an_animal_box_by_name() -> None:
    names = ['cat', 'dog', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']
    subjects = ms.subjects_from_rows(
        sizes=[(1, 100, 100)],
        faces=[],
        boxes=[(1, [0.0, 0.0, 0.1 * (i + 1), 0.5], n) for i, n in enumerate(names)]
        + [(1, [0.5, 0.5, 0.9, 0.9], 'chair')],
    )
    assert len(subjects[1].animals) == len(names)
    assert subjects[1].objects == ((0.5, 0.5, 0.9, 0.9),)


def test_the_capture_time_and_burst_id_of_a_photo_ride_on_its_subject() -> None:
    subjects = ms.subjects_from_rows(
        sizes=[(1, 100, 100), (2, 100, 100)],
        faces=[],
        boxes=[],
        captures=[(1, 1000.5, 'burst-a'), (9, 5.0, None)],
    )
    assert (subjects[1].taken_s, subjects[1].burst_id) == (1000.5, 'burst-a')
    assert (subjects[2].taken_s, subjects[2].burst_id) == (None, None)
