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
    identity_references as refs,
    library_eval_exclusion as ev,
)


if TYPE_CHECKING:
    from pathlib import Path


CENTRE = [0.4, 0.3, 0.6, 0.7]  # a bystander at the photo centre
SIDE = [0.05, 0.05, 0.2, 0.3]  # the identity's own face
PER_IDENTITY = 4
BYSTANDER = 15  # embedding axis of the bystander; identity i is axis i
OWN_COLOUR = (255, 0, 0)
BYSTANDER_COLOUR = (0, 255, 0)


def _unit(axis: int) -> list[float]:
    vector = [0.0] * 16
    vector[axis] = 1.0
    return vector


def _world(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """A stored extraction of 12 identities with 4 photos of 2 faces each (a bystander at the centre, the
    identity's own face at the side), the images, and a manifest prepared from curated references.

    Of the excluded identities the first has no curated reference and the second is marked not shown; the
    others have a verified reference. The returned manifest is the one the scoring reads (refused identities
    no longer excluded)."""
    images = tmp_path / 'images'
    images.mkdir()
    identity: list[str] = []
    files: list[str] = []
    box: list[list[float]] = []
    emb: list[list[float]] = []
    face_img: list[int] = []
    for i in range(12):
        for j in range(PER_IDENTITY):
            name = f'p{i}_{j}.jpg'
            image = Image.new('RGB', (200, 100), (10 * i, 20 * j, 90))
            image.paste(BYSTANDER_COLOUR, (80, 30, 120, 70))
            image.paste(OWN_COLOUR, (10, 5, 40, 30))
            image.save(images / name)
            at = len(files)
            files.append(name)
            identity.append(f'Person {i}')
            box += [CENTRE, SIDE]
            emb += [_unit(BYSTANDER), _unit(i)]
            face_img += [at, at]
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
        score=np.full(len(box), 0.95, dtype=np.float32),
        emb=np.array(emb, dtype=np.float32),
    )
    excluded = sorted(ev.split_identities(sorted(set(identity)), 0)[0])
    entries = []
    for who in sorted(set(identity)):
        if who == excluded[0]:
            continue  # no curated reference at all
        if who == excluded[1]:
            entries.append(refs.Reference(who, None, None, 'me', '2026-12-01', None, 'a statue'))
        else:
            first = f'p{who.split()[1]}_0.jpg'
            entries.append(refs.Reference(who, first, tuple(SIDE), 'me', '2026-12-01'))  # type: ignore[arg-type]
    curated = tmp_path / 'refs.json'
    refs.dump(entries, curated)
    records = ev.photo_records(npz)
    boxes, refused = refs.boxes_by_references(
        npz, [{**r, 'path': r['file']} for r in records], refs.load(curated)
    )
    work = tmp_path / 'work'
    manifest = ev.prepare(records, images, work, 0, lambda path, taken: None, main_boxes=boxes)
    refs.stamp(manifest, curated, refused)
    (work / 'manifest.json').write_text(json.dumps(manifest))
    assert set(refused) == {excluded[0], excluded[1]}
    return npz, work, {**manifest, 'photos': ev.verified_photos(manifest)[0]}


def _args(npz: Path) -> str:
    return f'commons={npz}'


def _sheets(tmp_path: Path, manifest: dict[str, Any], npz: Path, **over: Any) -> dict[str, Any]:
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    return sheets.write_sheets(
        manifest,
        tmp_path / 'work',
        candidates,
        tmp_path / 'sheets',
        references=refs.load(tmp_path / 'refs.json'),
        images=tmp_path / 'images',
        **over,
    )


def test_every_detected_face_of_a_photo_is_a_numbered_candidate(tmp_path: Path) -> None:
    npz, _, manifest = _world(tmp_path)
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    first = candidates[manifest['photos'][0]['file']]
    assert [round(score, 2) for _, score in first] == [0.95, 0.95]
    assert first[0][0] == pytest.approx(tuple(CENTRE))


def test_a_manifest_of_another_extraction_is_refused(tmp_path: Path) -> None:
    npz, _, manifest = _world(tmp_path)
    manifest['photos'][1]['path'] = 'not_in_the_extraction.jpg'
    with pytest.raises(SystemExit, match='does not match'):
        sheets.candidate_faces(npz, manifest['photos'])


def test_a_photo_of_another_identity_in_the_extraction_is_refused(tmp_path: Path) -> None:
    npz, _, manifest = _world(tmp_path)
    manifest['photos'][1]['identity'] = 'Somebody else'
    with pytest.raises(SystemExit, match='does not match'):
        sheets.candidate_faces(npz, manifest['photos'])


def test_the_sheets_template_and_reference_are_written(tmp_path: Path) -> None:
    npz, _, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    count = _sheets(tmp_path, manifest, npz, per_sheet=3)
    excluded = sorted({p['identity'] for p in manifest['photos'] if p['excluded']})
    assert excluded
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


def _pixel(path: Path, x: int, y: int) -> tuple[int, ...]:
    with Image.open(path) as sheet:
        return tuple(int(v) for v in np.asarray(sheet.convert('RGB'))[y, x])


def _centre_pixel(path: Path) -> tuple[int, ...]:
    return _pixel(path, sheets.REF_TILE // 2, 28 + sheets.REF_TILE // 2)


def test_a_reference_strip_is_the_curated_face_never_the_face_at_the_centre(
    tmp_path: Path,
) -> None:
    npz, _, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    _sheets(tmp_path, manifest, npz, kept_from={manifest['photos'][-1]['file']})
    excluded = sorted({p['identity'] for p in manifest['photos'] if p['excluded']})
    for index, who in enumerate(excluded, start=1):
        strip = _centre_pixel(out / f'{index:02d}_{sheets.slug(who)}_ref.jpg')
        assert max(abs(a - b) for a, b in zip(strip, OWN_COLOUR, strict=True)) <= 12, who
    # one tile per excluded identity, left to right, each the identity's own face
    for position in range(len(excluded)):
        tile = position % sheets.KEPT_REF_COLUMNS
        row = position // sheets.KEPT_REF_COLUMNS
        pixel = _pixel(
            out / 'excluded_refs.jpg',
            tile * sheets.REF_TILE + sheets.REF_TILE // 2,
            28 + row * sheets.REF_TILE + sheets.REF_TILE // 2,
        )
        assert max(abs(a - b) for a, b in zip(pixel, OWN_COLOUR, strict=True)) <= 12


def test_the_kept_photos_that_were_hidden_get_a_sheet_and_the_excluded_get_a_reference(
    tmp_path: Path,
) -> None:
    npz, _, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    hidden = {p['file'] for p in manifest['photos'] if not p['excluded']}
    hidden = set(sorted(hidden)[:5])
    count = _sheets(tmp_path, manifest, npz, kept_from=hidden)
    assert count['kept_photos'] == len(hidden)
    assert (out / 'kept_p1.jpg').exists()
    assert (out / 'excluded_refs.jpg').exists()
    rows = {
        json.loads(x)['file']: json.loads(x)
        for x in (out / 'template.jsonl').read_text().splitlines()
    }
    assert {f for f, r in rows.items() if r['sheet'] == 'kept_p1'} == hidden


def test_an_identity_without_a_usable_reference_gets_no_strip_and_no_sheet(tmp_path: Path) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    _sheets(tmp_path, manifest, npz)
    stamped = json.loads((work / 'manifest.json').read_text())
    refused = stamped['references']['refused']
    assert len(refused) == 2
    assert any('a statue' in why for why in refused.values())
    assert any('no verified reference' in why for why in refused.values())
    for who in refused:
        assert not list(out.glob(f'*_{sheets.slug(who)}_*.jpg'))
    rows = [json.loads(x) for x in (out / 'template.jsonl').read_text().splitlines()]
    by_file = {r['file']: r for r in rows}
    for p in stamped['photos']:
        if p['identity'] in refused:
            assert (by_file[p['file']]['status'], by_file[p['file']]['sheet']) == ('kept', None)


def test_an_excluded_identity_the_references_do_not_hold_stops_the_sheets(tmp_path: Path) -> None:
    npz, _, manifest = _world(tmp_path)
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    with pytest.raises(refs.ReferencesError, match='no verified reference'):
        sheets.write_sheets(
            manifest,
            tmp_path / 'work',
            candidates,
            tmp_path / 'sheets',
            references={},
            images=tmp_path / 'images',
        )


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
    _sheets(tmp_path, manifest, npz)
    rows = _filled(out / 'template.jsonl', manifest)
    first_excluded = next(i for i, p in enumerate(manifest['photos']) if p['excluded'])
    rows[first_excluded].update(status='absent', pick=None)
    filled = tmp_path / 'filled.jsonl'
    filled.write_text('\n'.join(json.dumps(r) for r in rows))
    truth_path = tmp_path / 'truth.jsonl'
    assert sheets.validate(manifest, work, candidates, filled, truth_path) == 0
    assert json.loads(capsys.readouterr().out)['by_status']['absent'] == 1
    truth = et.load_truth(truth_path, manifest['photos'], lambda f: et.oriented_size(work / f))
    second = manifest['photos'][first_excluded + 1]['file']
    assert truth[second].box == pytest.approx(tuple(SIDE))
    assert truth[second].det_score == pytest.approx(0.95)
    assert truth[manifest['photos'][first_excluded]['file']].status == 'absent'


def test_an_unfilled_template_and_a_box_outside_the_photo_are_problems(
    tmp_path: Path, capsys: Any
) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    candidates = sheets.candidate_faces(npz, manifest['photos'])
    _sheets(tmp_path, manifest, npz)
    template = out / 'template.jsonl'
    truth_path = tmp_path / 'truth.jsonl'
    assert sheets.validate(manifest, work, candidates, template, truth_path) == 1
    assert 'status must be one of' in capsys.readouterr().err
    assert not truth_path.exists()
    rows = _filled(template, manifest)
    first_excluded = next(i for i, p in enumerate(manifest['photos']) if p['excluded'])
    rows[first_excluded].update(pick=None, box=[0.5, 0.5, 1.5, 0.9], det_score=0.9)
    filled = tmp_path / 'filled.jsonl'
    filled.write_text('\n'.join(json.dumps(r) for r in rows))
    assert sheets.validate(manifest, work, candidates, filled, truth_path) == 1
    assert f'line {first_excluded + 1}' in capsys.readouterr().err


def test_the_command_line_writes_sheets_and_validates(tmp_path: Path, capsys: Any) -> None:
    npz, work, manifest = _world(tmp_path)
    out = tmp_path / 'sheets'
    argv = [
        'sheets',
        '--work', str(work),
        '--set', _args(npz),
        '--images', str(tmp_path / 'images'),
        '--references', str(tmp_path / 'refs.json'),
        '--out', str(out),
    ]  # fmt: skip
    assert sheets.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['excluded_photos'] > 0
    assert len(printed['identities_refused']) == 2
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


def test_the_command_line_refuses_a_manifest_made_without_or_from_another_references_file(
    tmp_path: Path, capsys: Any
) -> None:
    npz, work, _ = _world(tmp_path)
    argv = [
        'sheets',
        '--work', str(work),
        '--set', _args(npz),
        '--images', str(tmp_path / 'images'),
        '--out', str(tmp_path / 'sheets'),
    ]  # fmt: skip
    other = tmp_path / 'other.json'
    other.write_text(json.dumps({'references': []}))
    with pytest.raises(SystemExit) as stopped:
        sheets.main([*argv, '--references', str(other)])
    assert stopped.value.code != 0
    assert 'another version' in capsys.readouterr().err
    stamp_free = json.loads((work / 'manifest.json').read_text())
    del stamp_free['references']
    (work / 'manifest.json').write_text(json.dumps(stamp_free))
    with pytest.raises(SystemExit):
        sheets.main([*argv, '--references', str(tmp_path / 'refs.json')])
    assert 'verified references' in capsys.readouterr().err
    with pytest.raises(SystemExit):  # the sheets command has no way to run without the file
        sheets.main(argv)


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
    assert [round(score, 2) for _, score in found['p3_2.jpg']] == [0.95, 0.95]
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
