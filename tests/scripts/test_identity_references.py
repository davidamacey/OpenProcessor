"""The verified reference faces of the memories kit (``scripts/bench/identity_references.py``)."""

from __future__ import annotations

import json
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
    stem_titles,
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
    faces = lula_for_prabowo(tmp_path)
    (proposal,) = refs.propose(faces, ['Prabowo Subianto'], stem_titles(faces))
    assert proposal.path.startswith('Prabowo/Lula da Silva')  # the face in most of the photos
    assert (proposal.linked, proposal.photos) == (4, 5)
    assert proposal.title_support == 0
    assert any('Commons title' in reason for reason in proposal.weak)


def test_a_majority_face_whose_titles_name_the_identity_is_not_weak(tmp_path: Path) -> None:
    images = [
        (f'Anna Berg/Anna Berg {i}.jpg', 'Anna Berg', [(OWN_BOX, OWN), (OTHER_BOX, OTHER)])
        for i in range(4)
    ]
    faces = extraction(tmp_path, images)
    (proposal,) = refs.propose(faces, ['Anna Berg'], stem_titles(faces))
    assert proposal.title_support == 4
    assert proposal.weak == []


def test_titles_are_matched_without_accents_or_case(tmp_path: Path) -> None:
    images = [(f'T/danilo turk {i}.jpg', 'Danilo Türk', [(OWN_BOX, OWN)]) for i in range(3)]
    faces = extraction(tmp_path, images)
    (proposal,) = refs.propose(faces, ['Danilo Türk'], stem_titles(faces))
    assert proposal.title_support == 3


def test_a_title_with_only_a_rank_in_common_does_not_name_the_identity() -> None:
    assert not refs.title_names('Queen Elizabeth in 1990', 'Queen Mary of Denmark')
    assert refs.title_names('Frederik and Mary 2011', 'Queen Mary of Denmark')


def test_the_numeric_file_name_and_the_folder_are_no_evidence_without_the_commons_title(
    tmp_path: Path,
) -> None:
    images = [(f'Frei Otto/{i}.jpg', 'Frei Otto', [(OWN_BOX, OWN)]) for i in range(4)]
    (proposal,) = refs.propose(extraction(tmp_path, images), ['Frei Otto'], {})
    assert proposal.title_support == 0
    assert proposal.weak


def test_a_face_in_under_half_of_the_photos_with_a_face_is_weak_even_with_good_titles(
    tmp_path: Path,
) -> None:
    someone = [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    images = [(f'Anna Berg/Anna Berg {i}.jpg', 'Anna Berg', [(OWN_BOX, OWN)]) for i in range(2)]
    images += [
        (f'Anna Berg/Anna Berg other {i}.jpg', 'Anna Berg', [(OWN_BOX, e)])
        for i, e in enumerate(someone)
    ]
    faces = extraction(tmp_path, images)
    (proposal,) = refs.propose(faces, ['Anna Berg'], stem_titles(faces))
    assert (proposal.linked, proposal.with_faces) == (2, 5)
    assert any('photos with a face' in reason for reason in proposal.weak)


def test_the_commons_title_is_the_file_page_name_decoded(tmp_path: Path) -> None:
    labels = tmp_path / 'labels.jsonl'
    labels.write_text(
        json.dumps(
            {
                'path': 'images/Frei_Otto_Q1/1.jpg',
                'file_page': 'https://commons.wikimedia.org/wiki/File:Frei_Otto_1985_%28cropped%29.jpg',
            }
        )
        + '\n'
        + json.dumps({'path': 'images/Frei_Otto_Q1/2.jpg'})
    )
    assert refs.commons_titles(labels) == {
        'images/Frei_Otto_Q1/1.jpg': 'Frei Otto 1985 (cropped)',
        'images/Frei_Otto_Q1/2.jpg': '',
    }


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


# ------------------------------------------------------------------ an identity whose photos do not show the person


def not_shown(**over: Any) -> dict[str, Any]:
    base = {
        'identity': 'Frei Otto',
        'not_shown': 'his Commons photos are buildings; no face of him is in them',
        'verified_by': 'haiku judge wf_x and the coordinator',
        'verified_on': '2026-12-02',
    }
    return base | over


def test_a_not_shown_entry_has_a_reason_and_no_face(tmp_path: Path) -> None:
    loaded = refs.load(reference_file(tmp_path, not_shown()))
    assert (loaded['Frei Otto'].not_shown or '').startswith('his Commons photos are buildings')
    assert (loaded['Frei Otto'].path, loaded['Frei Otto'].box) == (None, None)


@pytest.mark.parametrize(
    'bad',
    [
        {'not_shown': ''},
        {'not_shown': '  '},
        {'path': 'Frei Otto/1.jpg', 'box': OWN_BOX},
        {'verified_by': ''},
    ],
)
def test_a_not_shown_entry_without_a_reason_or_with_a_face_is_refused(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    with pytest.raises(refs.ReferencesError):
        refs.load(reference_file(tmp_path, not_shown(**bad)))


def test_a_not_shown_identity_is_refused_with_its_reason_and_maps_nobody(tmp_path: Path) -> None:
    images = [(f'Frei Otto/{i}.jpg', 'Frei Otto', [(OWN_BOX, OWN)]) for i in range(3)]
    faces = extraction(tmp_path, images)
    photos = photos_of('Frei Otto', [path for path, _, _ in images])
    curated = refs.load(reference_file(tmp_path, not_shown()))
    boxes, refused = refs.boxes_by_references(faces, photos, curated)
    assert set(boxes.values()) == {None}
    assert 'not shown' in refused['Frei Otto']
    assert 'buildings' in refused['Frei Otto']


def test_the_curated_file_round_trips_faces_and_not_shown_entries(tmp_path: Path) -> None:
    both = refs.load(reference_file(tmp_path, entry(), not_shown()))
    out = tmp_path / 'out.json'
    refs.dump(both.values(), out)
    assert refs.load(out) == both
