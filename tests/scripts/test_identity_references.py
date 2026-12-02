"""The verified reference faces of the memories kit (``scripts/bench/identity_references.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.bench import identity_references as refs
from tests.scripts.identity_reference_fakes import (
    OTHER,
    OTHER_BOX,
    OWN,
    OWN_BOX,
    entry,
    extraction,
    lula_for_prabowo,
    reference_file,
)


if TYPE_CHECKING:
    from pathlib import Path


# ------------------------------------------------------------------ the curated file


def test_a_curated_file_is_read_by_identity(tmp_path: Path) -> None:
    loaded = refs.load(reference_file(tmp_path, entry()))
    assert loaded['Prabowo Subianto'].path == 'Prabowo/Prabowo Subianto 2019.jpg'
    assert loaded['Prabowo Subianto'].box == tuple(OWN_BOX)


@pytest.mark.parametrize(
    'bad',
    [
        {'verified_by': ''},
        {'verified_by': None},
        {'verified_on': 'yesterday'},
        {'box': [0.5, 0.5, 0.4, 0.6]},
        {'box': [0.1, 0.1, 0.3]},
        {'box': [0.1, 0.1, 0.3, 1.5]},
        {'path': ''},
        {'identity': ' '},
    ],
)
def test_an_entry_nobody_vouched_for_or_with_no_usable_face_is_refused(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    with pytest.raises(refs.ReferencesError):
        refs.load(reference_file(tmp_path, entry(**bad)))


def test_one_identity_cannot_have_two_references(tmp_path: Path) -> None:
    with pytest.raises(refs.ReferencesError, match=r'Prabowo Subianto.*twice'):
        refs.load(reference_file(tmp_path, entry(), entry()))


def test_a_missing_or_unreadable_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(refs.ReferencesError, match=r'refs\.json'):
        refs.load(tmp_path / 'refs.json')
    (tmp_path / 'refs.json').write_text('{not json')
    with pytest.raises(refs.ReferencesError, match=r'refs\.json'):
        refs.load(tmp_path / 'refs.json')


# ------------------------------------------------------------------ the proposal: the majority face, checked


def test_the_majority_face_is_proposed_and_flagged_when_the_titles_do_not_name_the_identity(
    tmp_path: Path,
) -> None:
    (proposal,) = refs.propose(lula_for_prabowo(tmp_path), ['Prabowo Subianto'])
    assert proposal.path.startswith('Prabowo/Lula da Silva')  # the face in most of the photos
    assert (proposal.linked, proposal.photos) == (4, 5)
    assert proposal.title_support == 0
    assert any('titles' in reason for reason in proposal.weak)


def test_a_majority_face_whose_titles_name_the_identity_is_not_weak(tmp_path: Path) -> None:
    images = [
        (f'Anna Berg/Anna Berg {i}.jpg', 'Anna Berg', [(OWN_BOX, OWN), (OTHER_BOX, OTHER)])
        for i in range(4)
    ]
    (proposal,) = refs.propose(extraction(tmp_path, images), ['Anna Berg'])
    assert proposal.title_support == 4 >= refs.MIN_TITLE_SUPPORT
    assert proposal.weak == []


def test_titles_are_matched_without_accents_or_case(tmp_path: Path) -> None:
    images = [
        (f'Türk/danilo turk {i}.jpg', 'Danilo Türk', [(OWN_BOX, OWN)])
        for i in range(refs.MIN_TITLE_SUPPORT)
    ]
    (proposal,) = refs.propose(extraction(tmp_path, images), ['Danilo Türk'])
    assert proposal.title_support == refs.MIN_TITLE_SUPPORT


def test_the_identity_folder_in_the_path_is_not_evidence_of_a_title(tmp_path: Path) -> None:
    images = [(f'Frei Otto/IMG_{i}.jpg', 'Frei Otto', [(OWN_BOX, OWN)]) for i in range(4)]
    (proposal,) = refs.propose(extraction(tmp_path, images), ['Frei Otto'])
    assert proposal.title_support == 0


# ------------------------------------------------------------------ the curated reference decides


def photos_of(identity: str, paths: list[str]) -> list[dict[str, Any]]:
    return [
        {'file': f'{i:06d}.jpg', 'path': path, 'identity': identity, 'main_box': None}
        for i, path in enumerate(paths)
    ]


def test_the_curated_reference_wins_over_the_majority_face(tmp_path: Path) -> None:
    npz = lula_for_prabowo(tmp_path)
    paths = [str(p) for p in np.load(npz)['files']]
    photos = photos_of('Prabowo Subianto', paths)
    curated = refs.load(reference_file(tmp_path, entry()))
    boxes, refused = refs.boxes_by_references(npz, photos, curated)
    assert refused == {}
    assert boxes['000004.jpg'] == pytest.approx(OWN_BOX)  # his own photo
    assert all(boxes[f'{i:06d}.jpg'] is None for i in range(4))  # Lula's photos have no face of his


def test_an_identity_with_no_verified_reference_is_refused_by_name(tmp_path: Path) -> None:
    npz = lula_for_prabowo(tmp_path)
    paths = [str(p) for p in np.load(npz)['files']]
    photos = photos_of('Prabowo Subianto', paths)
    boxes, refused = refs.boxes_by_references(npz, photos, {})
    assert set(refused) == {'Prabowo Subianto'}
    assert 'no verified reference' in refused['Prabowo Subianto']
    assert set(boxes.values()) == {None}


def test_a_reference_that_matches_no_detected_face_is_refused(tmp_path: Path) -> None:
    npz = lula_for_prabowo(tmp_path)
    paths = [str(p) for p in np.load(npz)['files']]
    curated = refs.load(reference_file(tmp_path, entry(box=[0.0, 0.7, 0.1, 0.9])))
    _, refused = refs.boxes_by_references(npz, photos_of('Prabowo Subianto', paths), curated)
    assert 'matches no detected face' in refused['Prabowo Subianto']


def test_a_reference_photo_missing_from_the_extraction_is_refused(tmp_path: Path) -> None:
    npz = lula_for_prabowo(tmp_path)
    paths = [str(p) for p in np.load(npz)['files']]
    curated = refs.load(reference_file(tmp_path, entry(path='nowhere.jpg')))
    _, refused = refs.boxes_by_references(npz, photos_of('Prabowo Subianto', paths), curated)
    assert 'not in the stored extraction' in refused['Prabowo Subianto']


def test_a_photo_whose_face_does_not_look_like_the_reference_has_no_box_to_vote_with(
    tmp_path: Path,
) -> None:
    images = [(f'X/X {i}.jpg', 'X', [(OWN_BOX, OWN)]) for i in range(3)]
    images.append(('X/X turned.jpg', 'X', [(OWN_BOX, [0.0, 0.0, 1.0, 0.0])]))
    npz = extraction(tmp_path, images)
    photos = photos_of('X', [path for path, _, _ in images])
    curated = refs.load(reference_file(tmp_path, entry(identity='X', path='X/X 0.jpg')))
    boxes, refused = refs.boxes_by_references(npz, photos, curated)
    assert refused == {}
    assert boxes['000003.jpg'] is None
    assert boxes['000000.jpg'] == pytest.approx(OWN_BOX)


def test_a_photo_with_no_detection_or_no_path_has_no_box(tmp_path: Path) -> None:
    images = [(f'X/X {i}.jpg', 'X', [(OWN_BOX, OWN)]) for i in range(3)]
    npz = extraction(tmp_path, images)
    photos = photos_of('X', [path for path, _, _ in images])
    photos.append({'file': 'x.jpg', 'path': None, 'identity': 'X', 'main_box': None})
    photos.append(
        {'file': 'y.jpg', 'path': 'not-in-the-set.jpg', 'identity': 'X', 'main_box': None}
    )
    curated = refs.load(reference_file(tmp_path, entry(identity='X', path='X/X 0.jpg')))
    boxes, _ = refs.boxes_by_references(npz, photos, curated)
    assert boxes['x.jpg'] is None
    assert boxes['y.jpg'] is None


# ------------------------------------------------------------------ the stamp a prepared work folder carries


def test_a_stamped_manifest_gives_back_the_identities_that_were_refused(tmp_path: Path) -> None:
    curated = reference_file(tmp_path, entry())
    manifest: dict[str, Any] = {'photos': []}
    refs.stamp(manifest, curated, {'Frei Otto': 'no verified reference for Frei Otto'})
    assert manifest['references']['file'] == 'refs.json'
    assert len(manifest['references']['sha256']) == 64
    assert refs.require_stamp(manifest) == {'Frei Otto': 'no verified reference for Frei Otto'}


@pytest.mark.parametrize(
    'manifest',
    [
        {'photos': []},
        {'photos': [], 'references': {}},
        {'photos': [], 'references': {'refused': []}},
    ],
)
def test_a_manifest_not_made_from_verified_references_is_refused(manifest: dict[str, Any]) -> None:
    with pytest.raises(refs.ReferencesError, match=r'identity_references_review\.py apply'):
        refs.require_stamp(manifest)


def test_a_refused_identity_is_no_longer_excluded_and_the_input_is_left_alone() -> None:
    photos = [
        {'file': 'a', 'identity': 'Frei Otto', 'excluded': True},
        {'file': 'b', 'identity': 'Anna Berg', 'excluded': True},
    ]
    kept = refs.without_refused(photos, {'Frei Otto': 'why'})
    assert [p['excluded'] for p in kept] == [False, True]
    assert photos[0]['excluded'] is True
