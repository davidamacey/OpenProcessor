"""The verified truth of the memories evaluation's two leak rows: suspect sheets, template, validator."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from scripts.bench import (
    exclusion_truth as et,
    exclusion_truth_sheets as sheets,
    library_eval_exclusion as ex,
    library_eval_memories as mem,
    memories_placed_truth as pt,
)


if TYPE_CHECKING:
    from pathlib import Path


def _suspects(n_excluded: int, n_utility: int) -> list[pt.Suspect]:
    return [
        *[pt.Suspect(f'e{i}', f'e{i}.jpg', pt.EXCLUDED, 1 + i % 2) for i in range(n_excluded)],
        *[pt.Suspect(f'u{i}', f'u{i}.jpg', pt.UTILITY, 1) for i in range(n_utility)],
    ]


def _work(tmp_path: Path, suspects: list[pt.Suspect]) -> Path:
    work = tmp_path / 'work'
    work.mkdir()
    for s in suspects:
        Image.new('RGB', (120, 80), (200, 40, 40)).save(work / s.file)
    pt.write_suspects(work, suspects)
    return work


def _fill(template: Path, **by_file: Any) -> Path:
    """The template with each line's answer set from ``by_file`` (``{'status': 'absent'}`` or ``{'utility': True}``)."""
    rows = [json.loads(line) for line in template.read_text().splitlines()]
    path = template.with_name('filled.jsonl')
    path.write_text('\n'.join(json.dumps({**r, **by_file[r['file']]}) for r in rows))
    return path


def test_the_suspects_are_written_in_pages_of_six_with_a_template_to_fill(tmp_path: Path) -> None:
    suspects = _suspects(7, 3)
    work = _work(tmp_path, suspects)
    out = tmp_path / 'sheets'
    counts = pt.write_sheets(suspects, work, {'e0.jpg': [((0.1, 0.1, 0.5, 0.6), 0.9)]}, out)
    assert counts == {'sheets': 3, 'excluded': 7, 'utility': 3}
    assert sorted(f.name for f in out.glob('*.jpg')) == [
        'excluded_p1.jpg',
        'excluded_p2.jpg',
        'utility_p1.jpg',
    ]
    rows = [json.loads(line) for line in (out / 'template.jsonl').read_text().splitlines()]
    assert len(rows) == 10
    first, seventh, utility = rows[0], rows[6], rows[7]
    assert (first['sheet'], first['n'], first['placements']) == ('excluded_p1', 1, 1)
    assert (seventh['sheet'], seventh['n']) == ('excluded_p2', 1)
    assert first['status'] is None
    assert first['pick'] is None
    assert utility['question'] == pt.UTILITY
    assert utility['utility'] is None
    rules = (out / 'rules.txt').read_text()
    assert 'present_no_face' in rules
    assert 'utility true' in rules
    assert 'only appears' in rules


def test_a_filled_template_is_validated_against_the_placed_suspects_and_written_as_truth(
    tmp_path: Path,
) -> None:
    suspects = _suspects(2, 2)
    work = _work(tmp_path, suspects)
    out = tmp_path / 'sheets'
    pt.write_sheets(suspects, work, {}, out)
    filled = _fill(
        out / 'template.jsonl',
        **{
            'e0.jpg': {'status': 'face', 'pick': 2},
            'e1.jpg': {'status': 'absent'},
            'u0.jpg': {'utility': True},
            'u1.jpg': {'utility': False},
        },
    )
    truth_file = tmp_path / 'truth.jsonl'
    code, lines = pt.validate(work, filled, truth_file)
    assert code == 0
    assert json.loads(lines[0]) == {
        'excluded': {'face': 1, 'absent': 1, 'suspects': 2},
        'utility': {'true': 1, 'false': 1, 'suspects': 2},
    }
    truth = pt.load(truth_file)
    assert truth == {
        ('e0.jpg', 'excluded'): 'face',
        ('e1.jpg', 'excluded'): 'absent',
        ('u0.jpg', 'utility'): True,
        ('u1.jpg', 'utility'): False,
    }


def test_the_unfilled_template_is_refused_with_the_lines_to_do(tmp_path: Path) -> None:
    suspects = _suspects(1, 1)
    work = _work(tmp_path, suspects)
    out = tmp_path / 'sheets'
    pt.write_sheets(suspects, work, {}, out)
    code, lines = pt.validate(work, out / 'template.jsonl', tmp_path / 'truth.jsonl')
    assert code == 1
    assert lines[0].startswith('2 problems')
    assert 'status must be one of face, present_no_face, absent' in lines[1]
    assert 'utility must be true or false' in lines[2]
    assert not (tmp_path / 'truth.jsonl').exists()


@pytest.mark.parametrize(
    ('row', 'problem'),
    [
        ({'file': 'e0.jpg', 'question': 'excluded', 'status': 'maybe'}, 'status must be one of'),
        (
            {'file': 'e0.jpg', 'question': 'excluded', 'status': 'absent', 'pick': 1},
            'only for a face',
        ),
        (
            {'file': 'e0.jpg', 'question': 'excluded', 'status': 'face', 'pick': 0},
            'pick is the number',
        ),
        (
            {'file': 'e0.jpg', 'question': 'excluded', 'status': 'face', 'pick': True},
            'pick is the number',
        ),
        (
            {'file': 'u0.jpg', 'question': 'utility', 'utility': 'yes'},
            'utility must be true or false',
        ),
        ({'file': 'u0.jpg', 'question': 'colour'}, 'needs a file and a question'),
        ({'question': 'utility', 'utility': True}, 'needs a file and a question'),
    ],
)
def test_a_line_that_is_not_a_judgement_is_a_problem(row: dict[str, Any], problem: str) -> None:
    truth, final, problems = pt.parse([row])
    assert truth == {}
    assert final == []
    assert len(problems) == 1
    assert problem in problems[0]


def test_a_photo_judged_twice_for_one_question_is_a_problem() -> None:
    row = {'file': 'u0.jpg', 'question': 'utility', 'utility': True}
    _, _, problems = pt.parse([row, row])
    assert 'judged twice' in problems[0]


def test_the_same_photo_can_be_judged_for_both_questions() -> None:
    truth, _, problems = pt.parse(
        [
            {'file': 'x.jpg', 'question': 'excluded', 'status': 'face'},
            {'file': 'x.jpg', 'question': 'utility', 'utility': False},
        ]
    )
    assert problems == []
    assert len(truth) == 2


def test_a_suspect_without_a_line_and_a_line_for_no_suspect_are_problems(tmp_path: Path) -> None:
    suspects = _suspects(2, 0)
    work = _work(tmp_path, suspects)
    filled = tmp_path / 'filled.jsonl'
    filled.write_text(
        '\n'.join(
            json.dumps(r)
            for r in (
                {'file': 'e0.jpg', 'question': 'excluded', 'status': 'absent'},
                {'file': 'stranger.jpg', 'question': 'excluded', 'status': 'absent'},
            )
        )
    )
    code, lines = pt.validate(work, filled, None)
    assert code == 1
    assert 'e1.jpg (excluded) has no line' in lines[1]
    assert 'stranger.jpg (excluded) is not a placed suspect' in lines[2]


def test_loading_an_invalid_truth_file_raises_with_the_sentence(tmp_path: Path) -> None:
    path = tmp_path / 'truth.jsonl'
    path.write_text(json.dumps({'file': 'a', 'question': 'utility', 'utility': 'maybe'}))
    with pytest.raises(et.TruthError) as bad:
        pt.load(path)
    assert (
        bad.value.sentence() == 'the truth file is not valid: line 1: utility must be true or false'
    )


def _extraction(tmp_path: Path) -> Path:
    npz = tmp_path / 'set.npz'
    np.savez(
        npz,
        files=np.array(['a.jpg', 'b.jpg']),
        identity=np.array(['X', 'X']),
        width=np.array([120, 120]),
        height=np.array([80, 80]),
        face_img=np.array([0, 1], dtype=np.int64),
        box=np.array([[0.1, 0.1, 0.5, 0.6], [0.6, 0.2, 0.9, 0.7]], dtype=np.float32),
        score=np.array([0.95, 0.9], dtype=np.float32),
        emb=np.array([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32),
    )
    return npz


def test_the_suspects_step_reads_the_run_and_draws_the_faces_of_the_commons_photo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suspects = [
        pt.Suspect('i1', '000000.jpg', pt.EXCLUDED, 1),
        pt.Suspect('i2', '000001.jpg', pt.UTILITY, 1),
    ]
    work = _work(tmp_path, suspects)
    (work / 'manifest.json').write_text(
        json.dumps(
            {
                'photos': [
                    {
                        'file': '000000.jpg',
                        'path': 'a.jpg',
                        'identity': 'X',
                        'main_box': [0.1, 0.1, 0.5, 0.6],
                    },
                    {
                        'file': '000001.jpg',
                        'path': 'b.jpg',
                        'identity': 'X',
                        'main_box': [0.6, 0.2, 0.9, 0.7],
                    },
                ]
            }
        )
    )
    out = tmp_path / 'sheets'
    code = mem.main(
        [
            '--suspects',
            '--work',
            str(work),
            '--faces',
            str(_extraction(tmp_path)),
            '--out',
            str(out),
        ]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {'sheets': 2, 'excluded': 1, 'utility': 1}
    assert {f.name for f in out.iterdir()} == {
        'excluded_p1.jpg', 'utility_p1.jpg', 'template.jsonl', 'rules.txt'
    }  # fmt: skip


def test_the_validate_step_writes_the_truth_and_the_scoring_loads_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suspects = _suspects(1, 1)
    work = _work(tmp_path, suspects)
    out = tmp_path / 'sheets'
    pt.write_sheets(suspects, work, {}, out)
    filled = _fill(
        out / 'template.jsonl', **{'e0.jpg': {'status': 'face'}, 'u0.jpg': {'utility': True}}
    )
    truth = tmp_path / 'truth.jsonl'
    assert (
        mem.main(
            [
                '--validate-suspects',
                '--work',
                str(work),
                '--filled',
                str(filled),
                '--out',
                str(truth),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert pt.load(truth) == {('e0.jpg', 'excluded'): 'face', ('u0.jpg', 'utility'): True}
    bad = tmp_path / 'bad.jsonl'
    bad.write_text('')
    assert mem.main(['--validate-suspects', '--work', str(work), '--filled', str(bad)]) == 1
    assert 'has no line' in capsys.readouterr().err


def test_every_excluded_cell_shows_the_identity_and_its_reference_faces(tmp_path: Path) -> None:
    suspects = _suspects(3, 1)
    work = _work(tmp_path, suspects)
    marker = (10, 250, 10)
    refs = {
        s.file: ('Some Person', [Image.new('RGB', (180, 180), marker)] * 2)
        for s in suspects
        if s.question == pt.EXCLUDED
    }
    plain, shown = tmp_path / 'plain', tmp_path / 'shown'
    pt.write_sheets(suspects, work, {}, plain)
    pt.write_sheets(suspects, work, {}, shown, references=refs)
    with Image.open(plain / 'excluded_p1.jpg') as a, Image.open(shown / 'excluded_p1.jpg') as b:
        assert b.height == a.height + sheets.STRIP_HEIGHT  # one row of three cells
        y = 28 + sheets.CELL + sheets.STRIP_LABEL + 30
        for column in range(3):
            red, green, blue = np.asarray(b.convert('RGB'))[y, column * sheets.CELL + 20].tolist()
            assert green > 200 > red + 100
            assert blue < 100
    with Image.open(shown / 'utility_p1.jpg') as u, Image.open(plain / 'utility_p1.jpg') as v:
        assert u.height == v.height


# ------------------------------------------------------------------ the identity's own face, by reference

OWN_BOX = [0.7, 0.1, 0.8, 0.3]
CENTRE_BOX = [0.4, 0.4, 0.6, 0.6]
OWN_EMB = [1.0, 0.0, 0.0, 0.0]
OTHER_EMB = [0.0, 1.0, 0.0, 0.0]  # an unrelated face: cosine 0 to the identity's own


def bystander_extraction(tmp_path: Path, turned: bool = False) -> tuple[Path, list[dict[str, Any]]]:
    """Five photos of one identity: its own face off to the side in every one, another person at the centre
    in four. The manifest's centre-face box is the bystander's in those four."""
    rows: list[tuple[int, list[float], list[float]]] = []
    for photo in range(5):
        own = (
            [0.0, 0.0, 1.0, 0.0] if turned and photo == 4 else OWN_EMB
        )  # a face that no longer looks like it
        rows.append((photo, OWN_BOX, own))
        if photo < 4:
            rows.append((photo, CENTRE_BOX, OTHER_EMB))
    npz = tmp_path / 'set.npz'
    np.savez(
        npz,
        files=np.array([f'c{i}.jpg' for i in range(5)]),
        identity=np.array(['X'] * 5),
        width=np.array([120] * 5),
        height=np.array([80] * 5),
        face_img=np.array([r[0] for r in rows], dtype=np.int64),
        box=np.array([r[1] for r in rows], dtype=np.float32),
        score=np.array([0.95] * len(rows), dtype=np.float32),
        emb=np.array([r[2] for r in rows], dtype=np.float32),
    )
    photos = [
        {
            'file': f'{i:06d}.jpg',
            'path': f'c{i}.jpg',
            'identity': 'X',
            'main_box': CENTRE_BOX if i < 4 else OWN_BOX,
        }
        for i in range(5)
    ]
    return npz, photos


def test_the_identity_face_is_the_one_in_most_of_its_photos_not_the_one_at_the_centre(
    tmp_path: Path,
) -> None:
    npz, photos = bystander_extraction(tmp_path)
    boxes = pt.identity_main_boxes(npz, photos)
    assert boxes == {p['file']: pytest.approx(OWN_BOX) for p in photos}


def test_a_photo_whose_face_does_not_look_like_the_identity_has_no_box_to_vote_with(
    tmp_path: Path,
) -> None:
    npz, photos = bystander_extraction(tmp_path, turned=True)
    boxes = pt.identity_main_boxes(npz, photos)
    assert boxes[photos[4]['file']] is None
    assert boxes[photos[0]['file']] == pytest.approx(OWN_BOX)


def test_a_photo_with_no_detection_or_no_path_has_no_box(tmp_path: Path) -> None:
    npz, photos = bystander_extraction(tmp_path)
    photos.append({'file': 'x.jpg', 'path': None, 'identity': 'X', 'main_box': None})
    photos.append(
        {'file': 'y.jpg', 'path': 'not-in-the-set.jpg', 'identity': 'X', 'main_box': None}
    )
    boxes = pt.identity_main_boxes(npz, photos)
    assert boxes['x.jpg'] is None
    assert boxes['y.jpg'] is None


class _ServedFaces:
    """The product's photo detail: the bishop is the person at the centre, the identity's own face is Tagle's."""

    def get(self, path: str, **params: Any) -> dict[str, Any]:
        return {
            'faces': [
                {'box': CENTRE_BOX, 'person_id': 'P-bystander'},
                {'box': OWN_BOX, 'person_id': 'P-identity'},
            ]
        }


def test_an_identity_whose_centre_face_is_a_bystander_maps_to_its_own_person(
    tmp_path: Path,
) -> None:
    npz, photos = bystander_extraction(tmp_path)
    for p in photos:
        p['image_id'] = p['file']
    assert ex.main_face_person(_ServedFaces(), photos)[0] == 'P-bystander'  # the centre-face map
    boxes = pt.identity_main_boxes(npz, photos)
    own = [{**p, 'main_box': boxes[p['file']]} for p in photos]
    assert ex.main_face_person(_ServedFaces(), own)[0] == 'P-identity'
