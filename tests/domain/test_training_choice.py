"""The training-set choice: the served detector id, the stored document and its fail-closed read."""

from __future__ import annotations

import pytest

from src.domain.training_choice import (
    DetectorRef,
    TrainingChoice,
    TrainingChoiceInvalidError,
    choice_document,
    choice_from_document,
    detector_ref,
)
from tests._fake_args import fake_as


def test_a_versioned_id_names_its_version_and_a_bare_id_has_the_empty_one() -> None:
    assert detector_ref('m@2') == DetectorRef('m@2', 'm', '2')
    assert detector_ref('m') == DetectorRef('m', 'm', '')


def test_the_stored_document_keeps_name_and_version_beside_the_id() -> None:
    document = choice_document([detector_ref('b@1'), detector_ref('a')])
    assert document == {
        'excluded_detectors': [
            {'id': 'a', 'name': 'a', 'version': ''},
            {'id': 'b@1', 'name': 'b', 'version': '1'},
        ]
    }


def test_a_detector_listed_twice_is_stored_once() -> None:
    assert (
        len(choice_document([detector_ref('a@1'), detector_ref('a@1')])['excluded_detectors']) == 1
    )


def test_a_document_reads_back_as_it_was_written() -> None:
    refs = (detector_ref('a'), detector_ref('b@1'))
    assert choice_from_document(choice_document(refs), 7) == TrainingChoice(7, refs)


@pytest.mark.parametrize('document', [None, {}, {'something_else': 1}])
def test_no_document_or_no_key_means_every_detector_is_in(document: dict | None) -> None:
    assert choice_from_document(document, 3) == TrainingChoice(3, ())


@pytest.mark.parametrize(
    'document',
    [
        {'excluded_detectors': 'a'},
        {'excluded_detectors': ['a']},
        {'excluded_detectors': [{'id': 'a', 'name': 'a'}]},
        {'excluded_detectors': [{'id': 'a', 'name': 'a', 'version': None}]},
        {'excluded_detectors': [{'id': 'a@1', 'name': 'a', 'version': ''}]},
        {'excluded_detectors': [{'id': '', 'name': '', 'version': ''}]},
        ['a'],
    ],
)
def test_a_document_that_does_not_parse_is_refused_never_read_as_every_detector(
    document: object,
) -> None:
    with pytest.raises(TrainingChoiceInvalidError):
        choice_from_document(fake_as(dict, document), 1)
