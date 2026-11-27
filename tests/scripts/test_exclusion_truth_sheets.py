"""The labelling helper of the exclusion evaluation: the sheets, the template and the validator."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from scripts.bench import (
    exclusion_truth as et,
    exclusion_truth_sheets as sheets,
    library_eval_exclusion as ev,
)


if TYPE_CHECKING:
    from pathlib import Path


CENTRE = [0.4, 0.3, 0.6, 0.7]
SIDE = [0.05, 0.05, 0.2, 0.3]
PER_IDENTITY = 4


def _world(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """A stored extraction of 12 identities with 4 photos of 2 faces each, the images, a prepared manifest."""
    images = tmp_path / 'images'
    images.mkdir()
    identity: list[str] = []
    files: list[str] = []
    box: list[list[float]] = []
    face_img: list[int] = []
    score: list[float] = []
    for i in range(12):
        for j in range(PER_IDENTITY):
            name = f'p{i}_{j}.jpg'
            Image.new('RGB', (200, 100), (10 * i, 20 * j, 90)).save(images / name)
            at = len(files)
            files.append(name)
            identity.append(f'Person {i}')
            box += [CENTRE, SIDE]
            face_img += [at, at]
            score += [0.95, 0.5]
    n = len(files)
    npz = tmp_path / 'set.npz'
    np.savez(
        npz,
        files=np.array(files),
        identity=np.array(identity),
        width=np.full(n, 200, dtype=np.int32),
        height=np.full(n, 100, dtype=np.int32),
        face_img=np.array(face_img, dtype=np.int64),
        box=np.array(box, dtype=np.float32),
        score=np.array(score, dtype=np.float32),
        emb=np.tile(np.array([1.0, 0.5, 0.2, 0.1], dtype=np.float32), (len(box), 1)),
    )
    work = tmp_path / 'work'
    manifest = ev.prepare(ev.photo_records(npz), images, work, 0, lambda path, taken: None)
    return npz, work, manifest


def _args(npz: Path) -> str:
    return f'commons={npz}'


def test_every_detected_face_of_a_photo_is_a_numbered_candidate(tmp_path: Path) -> None:
    npz, _, manifest = _world(tmp_path)
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    first = candidates[manifest['photos'][0]['file']]
    assert [round(score, 2) for _, score in first] == [0.95, 0.5]
    assert first[0][0] == pytest.approx(tuple(CENTRE))


def test_a_manifest_of_another_extraction_is_refused(tmp_path: Path) -> None:
    npz, _, manifest = _world(tmp_path)
    manifest['photos'][1]['main_box'] = [0.0, 0.0, 0.1, 0.1]
    with pytest.raises(SystemExit, match='does not match'):
        sheets.candidate_faces(npz, manifest['photos'])


def test_the_sheets_template_and_reference_are_written(tmp_path: Path) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    vectors = sheets.main_vectors(npz, manifest['photos'])
    count = sheets.write_sheets(manifest, work, candidates, out, per_sheet=3, vectors=vectors)
    excluded = sorted({p['identity'] for p in manifest['photos'] if p['excluded']})
    assert count['excluded_photos'] == PER_IDENTITY * len(excluded)
    assert count['sheets'] == 3 * len(excluded)  # a reference sheet and two pages of 3 + 1 photos
    names = sorted(f.name for f in out.glob('*.jpg'))
    assert f'01_{sheets.slug(excluded[0])}_p2.jpg' in names
    assert f'01_{sheets.slug(excluded[0])}_ref.jpg' in names
    with Image.open(out / f'01_{sheets.slug(excluded[0])}_p1.jpg') as page:
        assert page.width == sheets.COLUMNS * sheets.CELL
    rows = [json.loads(x) for x in (out / 'template.jsonl').read_text().splitlines()]
    assert len(rows) == len(manifest['photos'])
    mine = next(r for r, p in zip(rows, manifest['photos'], strict=True) if p['excluded'])
    assert (mine['status'], mine['pick'], mine['n'], mine['sheet'][-2:]) == (None, None, 1, 'p1')
    kept = next(r for r, p in zip(rows, manifest['photos'], strict=True) if not p['excluded'])
    assert (kept['status'], kept['excluded_present'], kept['sheet']) == ('kept', None, None)


def test_the_kept_photos_that_were_hidden_get_a_sheet_and_the_excluded_get_a_reference(
    tmp_path: Path,
) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    hidden = {p['file'] for p in manifest['photos'] if not p['excluded']}
    hidden = set(sorted(hidden)[:5])
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    vectors = sheets.main_vectors(npz, manifest['photos'])
    count = sheets.write_sheets(manifest, work, candidates, out, kept_from=hidden, vectors=vectors)
    assert count['kept_photos'] == len(hidden)
    assert (out / 'kept_p1.jpg').exists()
    assert (out / 'excluded_refs.jpg').exists()
    rows = {
        json.loads(x)['file']: json.loads(x)
        for x in (out / 'template.jsonl').read_text().splitlines()
    }
    assert {f for f, r in rows.items() if r['sheet'] == 'kept_p1'} == hidden


def _filled(template: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in template.read_text().splitlines()]
    for row, p in zip(rows, manifest['photos'], strict=True):
        if p['excluded']:
            row.update(status='face', pick=2)
    return rows


def test_a_filled_template_is_validated_and_written_as_a_truth_the_scoring_reads(
    tmp_path: Path, capsys: Any
) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    sheets.write_sheets(manifest, work, candidates, out)
    rows = _filled(out / 'template.jsonl', manifest)
    rows[0].update(status='absent', pick=None)
    filled = tmp_path / 'filled.jsonl'
    filled.write_text('\n'.join(json.dumps(r) for r in rows))
    truth_path = tmp_path / 'truth.jsonl'
    assert sheets.validate(manifest, work, candidates, filled, truth_path) == 0
    assert json.loads(capsys.readouterr().out)['by_status']['absent'] == 1
    truth = et.load_truth(truth_path, manifest['photos'], lambda f: et.oriented_size(work / f))
    second = manifest['photos'][1]['file']
    assert truth[second].box == pytest.approx(tuple(SIDE))
    assert truth[second].det_score == pytest.approx(0.5)
    assert truth[manifest['photos'][0]['file']].status == 'absent'


def test_an_unfilled_template_and_a_box_outside_the_photo_are_problems(
    tmp_path: Path, capsys: Any
) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    sheets.write_sheets(manifest, work, candidates, out)
    template = out / 'template.jsonl'
    truth_path = tmp_path / 'truth.jsonl'
    assert sheets.validate(manifest, work, candidates, template, truth_path) == 1
    assert 'status must be one of' in capsys.readouterr().err
    assert not truth_path.exists()
    rows = _filled(template, manifest)
    rows[0].update(pick=None, box=[0.5, 0.5, 1.5, 0.9], det_score=0.9)
    filled = tmp_path / 'filled.jsonl'
    filled.write_text('\n'.join(json.dumps(r) for r in rows))
    assert sheets.validate(manifest, work, candidates, filled, truth_path) == 1
    assert 'line 1' in capsys.readouterr().err


def test_the_command_line_writes_sheets_and_validates(tmp_path: Path, capsys: Any) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    assert sheets.main(['sheets', '--work', str(work), '--set', _args(npz), '--out', str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['excluded_photos'] > 0
    filled = tmp_path / 'filled.jsonl'
    filled.write_text('\n'.join(json.dumps(r) for r in _filled(out / 'template.jsonl', manifest)))
    truth = tmp_path / 'truth.jsonl'
    code = sheets.main(
        [
            'validate',
            '--work', str(work),
            '--set', _args(npz),
            '--filled', str(filled),
            '--out', str(truth),
        ]
    )  # fmt: skip
    assert code == 0
    assert truth.exists()


def test_the_reference_is_the_modal_person_not_the_face_at_the_centre(tmp_path: Path) -> None:
    from PIL import Image

    work = tmp_path / 'work'
    work.mkdir()
    photos, vectors = [], {}
    candidates: et.Candidates = {}
    rng = np.random.default_rng(1)
    for j in range(9):
        name = f'{j}.jpg'
        Image.new('RGB', (100, 100), (j * 20, 0, 0)).save(work / name)
        photos.append({'file': name, 'main_box': CENTRE})
        candidates[name] = [(tuple(CENTRE), 0.95)]  # type: ignore[list-item]
        # eight photos of one person, one of a bystander at the centre
        vectors[name] = (
            np.array([0.0, 1.0, 0.0])
            if j == 4
            else np.array([1.0, 0.0, 0.0]) + rng.normal(0, 0.01, 3)
        )
        vectors[name] /= np.linalg.norm(vectors[name])
    crops = sheets.clearest_faces(work, photos, candidates, 8, vectors)
    assert len(crops) == 8
    colours = {
        tuple(np.asarray(c.convert('RGB'))[sheets.REF_TILE // 2, sheets.REF_TILE // 2])
        for c in crops
    }
    left_out = 4 * 20  # the red of the bystander's photo (j = 4)
    assert all(int(c[0]) != left_out for c in colours)


def test_faces_by_file_lists_every_detected_face_of_each_image(tmp_path: Path) -> None:
    npz, _, _ = _world(tmp_path)
    found = sheets.faces_by_file(npz)
    assert len(found) == 12 * PER_IDENTITY
    assert [round(score, 2) for _, score in found['p3_2.jpg']] == [0.95, 0.5]
    assert found['p3_2.jpg'][0][0] == pytest.approx(tuple(CENTRE))


def test_write_pages_cuts_the_items_into_numbered_sheets_and_says_where_each_landed(
    tmp_path: Path,
) -> None:
    _, work, manifest = _world(tmp_path)
    items: list[tuple[str, Path, list[tuple[et.Box, float]]]] = [
        (p['file'], work / p['file'], []) for p in manifest['photos'][:7]
    ]
    out = tmp_path / 'pages'
    out.mkdir()
    landed = sheets.write_pages(items, out, 'sus', 'suspects', 3, columns=3)
    assert sorted(f.name for f in out.iterdir()) == ['sus_p1.jpg', 'sus_p2.jpg', 'sus_p3.jpg']
    assert landed[items[0][0]] == ('sus_p1', 1)
    assert landed[items[4][0]] == ('sus_p2', 2)
    assert landed[items[6][0]] == ('sus_p3', 1)
