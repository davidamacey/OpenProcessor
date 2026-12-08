"""The review sheets, the validator and the work-folder stamp of the curated references."""

from __future__ import annotations

import json
from datetime import date
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from scripts.bench import identity_references as refs, identity_references_review as review
from tests.scripts.identity_reference_fakes import (
    OWN_BOX,
    OWN_TUPLE,
    anna_and_prabowo,
    lula_for_prabowo,
    stem_titles,
)


if TYPE_CHECKING:
    from pathlib import Path

TODAY = date(2026, 12, 2)


def judged(faces: Path, **verdicts: Any) -> list[dict[str, Any]]:
    out = []
    for p in refs.propose(faces, ['Anna Berg', 'Prabowo Subianto'], stem_titles(faces)):
        who = p.identity.split()[0].lower()
        out.append(
            {
                'identity': p.identity,
                'path': p.path,
                'box': p.box,
                'verdict': verdicts.get(who),
                'override': verdicts.get(f'{who}_override'),
            }
        )
    return out


def test_a_verified_proposal_with_good_evidence_is_added_with_who_and_when(
    tmp_path: Path,
) -> None:
    faces = anna_and_prabowo(tmp_path)
    merged, problems = review.validate(
        faces,
        judged(faces, anna='verified', prabowo='mixed'),
        {},
        'wf_1',
        TODAY,
        stem_titles(faces),
    )
    assert problems == []
    assert set(merged) == {'Anna Berg'}  # the mixed one is not curated, so it is refused later
    assert (merged['Anna Berg'].verified_by, merged['Anna Berg'].verified_on) == (
        'wf_1',
        '2026-12-02',
    )


def test_a_weak_proposal_is_not_added_on_a_verdict_alone(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    merged, problems = review.validate(
        faces,
        judged(faces, anna='mixed', prabowo='verified'),
        {},
        'wf_1',
        TODAY,
        stem_titles(faces),
    )
    assert 'Prabowo Subianto' not in merged
    assert 'needs an override' in problems[0]


def test_an_override_sentence_lets_a_weak_proposal_in_and_is_kept(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    rows = judged(
        faces,
        anna='mixed',
        prabowo='verified',
        prabowo_override='captions are in Indonesian, face checked',
    )
    merged, problems = review.validate(faces, rows, {}, 'wf_1', TODAY, stem_titles(faces))
    assert problems == []
    assert merged['Prabowo Subianto'].note == 'captions are in Indonesian, face checked'


def test_a_line_with_no_verdict_or_a_bad_one_is_a_problem(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    _, problems = review.validate(
        faces, judged(faces, anna='probably'), {}, 'wf_1', TODAY, stem_titles(faces)
    )
    assert len(problems) == 2  # Anna's verdict is bad, Prabowo's is missing
    assert all('verdict must be one of' in p for p in problems)


def test_a_template_from_another_extraction_is_refused(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    rows = judged(faces, anna='verified', prabowo='mixed')
    rows[0]['path'] = 'elsewhere.jpg'
    _, problems = review.validate(faces, rows, {}, 'wf_1', TODAY, stem_titles(faces))
    assert 'another extraction' in problems[0]


def test_existing_curated_lines_are_kept(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    old = refs.Reference(
        'Prabowo Subianto', 'Prabowo/Prabowo Subianto 2019.jpg', OWN_TUPLE, 'me', '2026-11-30'
    )
    merged, _ = review.validate(
        faces,
        judged(faces, anna='verified', prabowo='mixed'),
        {old.identity: old},
        'wf_1',
        TODAY,
        stem_titles(faces),
    )
    assert merged['Prabowo Subianto'] == old


# ------------------------------------------------------------------ the sheets


def commons_images(root: Path, faces: Path) -> None:
    """Grey photos at the extraction's paths and the ``labels.jsonl`` the Commons titles are read from."""
    rows = []
    for name in np.load(faces)['files']:
        target = root / str(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (100, 100), (90, 90, 90)).save(target)
        title = PurePosixPath(str(name)).stem.replace(' ', '_')
        rows.append(
            {
                'path': str(name),
                'file_page': f'https://commons.wikimedia.org/wiki/File:{title}.jpg',
            }
        )
    (root / 'labels.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))


def test_the_sheets_template_and_judge_jobs_cover_each_proposal(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    images, out = tmp_path / 'img', tmp_path / 'out'
    commons_images(images, faces)
    counts = review.write_sheets(
        refs.propose(faces, ['Anna Berg', 'Prabowo Subianto'], stem_titles(faces)), images, out
    )
    assert counts == {'sheets': 2}
    rows = [json.loads(line) for line in (out / 'template.jsonl').read_text().splitlines()]
    assert [r['identity'] for r in rows] == ['Anna Berg', 'Prabowo Subianto']
    assert all(r['verdict'] is None and (out / r['sheet']).is_file() for r in rows)
    assert rows[0]['weak'] == []
    assert rows[1]['weak']
    jobs = json.loads((out / 'judge_jobs.json').read_text())
    assert [j['sheet'] for j in jobs] == [r['sheet'] for r in rows]
    assert 'REFERENCE' in jobs[0]['question']


def test_the_sheets_command_skips_identities_the_curated_file_holds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    faces = lula_for_prabowo(tmp_path)
    images, work, out = tmp_path / 'img', tmp_path / 'work', tmp_path / 'out'
    work.mkdir()
    commons_images(images, faces)
    photos = [{'file': f'{i}.jpg', 'identity': 'Prabowo Subianto'} for i in range(5)]
    (work / 'manifest.json').write_text(json.dumps({'photos': photos}))
    curated = tmp_path / 'refs.json'
    refs.dump(
        [
            refs.Reference(
                'Prabowo Subianto',
                'Prabowo/Prabowo Subianto 2019.jpg',
                OWN_TUPLE,
                'me',
                '2026-12-01',
            )
        ],
        curated,
    )
    argv = [
        'sheets',
        '--work',
        str(work),
        '--faces',
        str(faces),
        '--images',
        str(images),
        '--references',
        str(curated),
        '--out',
        str(out),
    ]
    assert review.main(argv) == 0
    assert json.loads(capsys.readouterr().out) == {'sheets': 0, 'identities_without_a_face': []}


# ------------------------------------------------------------------ stamping a work folder


def test_apply_gives_the_manifests_the_verified_boxes_and_names_the_refused(
    tmp_path: Path,
) -> None:
    faces = anna_and_prabowo(tmp_path)
    work = tmp_path / 'work'
    work.mkdir()
    photos = [
        {'file': f'{i}.jpg', 'path': path, 'identity': who, 'main_box': [0.4, 0.4, 0.6, 0.6]}
        for i, (path, who) in enumerate(
            [(f'Anna Berg/Anna Berg {n}.jpg', 'Anna Berg') for n in range(4)]
            + [('Prabowo/Lula da Silva 0.jpg', 'Prabowo Subianto')]
        )
    ]
    for name in review.MANIFESTS:
        (work / name).write_text(json.dumps({'photos': photos}))
    curated = tmp_path / 'refs.json'
    refs.dump(
        [refs.Reference('Anna Berg', 'Anna Berg/Anna Berg 0.jpg', OWN_TUPLE, 'me', '2026-12-01')],
        curated,
    )
    summary = review.apply(work, faces, curated)
    for name in review.MANIFESTS:
        manifest = json.loads((work / name).read_text())
        assert [p['main_box'] for p in manifest['photos'][:4]] == [pytest.approx(OWN_BOX)] * 4
        assert manifest['photos'][4]['main_box'] is None
        assert set(manifest['references']['refused']) == {'Prabowo Subianto'}
        assert len(manifest['references']['sha256']) == 64
    assert set(summary) == set(review.MANIFESTS)


# ------------------------------------------------------------------ not_shown


def test_not_shown_with_a_reason_is_written_as_a_refusal_even_when_the_proposal_is_weak(
    tmp_path: Path,
) -> None:
    faces = anna_and_prabowo(tmp_path)
    rows = judged(
        faces,
        anna='verified',
        prabowo='not_shown',
    )
    rows[1]['reason'] = 'the folder holds Lula, not Prabowo'
    merged, problems = review.validate(faces, rows, {}, 'wf_1', TODAY, stem_titles(faces))
    assert problems == []
    assert merged['Prabowo Subianto'].not_shown == 'the folder holds Lula, not Prabowo'
    assert merged['Prabowo Subianto'].path is None
    assert merged['Anna Berg'].not_shown is None


def test_not_shown_without_a_reason_is_a_problem(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    _, problems = review.validate(
        faces,
        judged(faces, anna='mixed', prabowo='not_shown'),
        {},
        'wf_1',
        TODAY,
        stem_titles(faces),
    )
    assert len(problems) == 1
    assert 'needs a reason' in problems[0]


def test_the_judge_question_and_the_rules_offer_not_shown(tmp_path: Path) -> None:
    faces = anna_and_prabowo(tmp_path)
    images, out = tmp_path / 'img', tmp_path / 'out'
    commons_images(images, faces)
    review.write_sheets(refs.propose(faces, ['Anna Berg'], stem_titles(faces)), images, out)
    row = json.loads((out / 'template.jsonl').read_text().splitlines()[0])
    assert row['reason'] is None
    assert 'not_shown' in (out / 'rules.txt').read_text()
    assert 'not_shown' in json.loads((out / 'judge_jobs.json').read_text())[0]['question']


# ------------------------------------------------------------------ all identities, batches, judged results


def test_sheets_without_a_work_folder_cover_every_identity_the_curated_file_lacks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    faces = anna_and_prabowo(tmp_path)
    images, out = tmp_path / 'img', tmp_path / 'out'
    commons_images(images, faces)
    curated = tmp_path / 'refs.json'
    refs.dump(
        [refs.Reference('Anna Berg', None, None, 'me', '2026-12-01', None, 'not a face')], curated
    )
    argv = ['sheets', '--faces', str(faces), '--images', str(images), '--references', str(curated)]
    assert review.main([*argv, '--out', str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['sheets'] == 1
    rows = [json.loads(line) for line in (out / 'template.jsonl').read_text().splitlines()]
    assert [r['identity'] for r in rows] == ['Prabowo Subianto']


def test_the_jobs_are_split_into_batches_of_about_equal_size(tmp_path: Path) -> None:
    jobs = [{'identity': f'p{i}', 'sheet': f'{i}.jpg', 'question': 'q'} for i in range(14)]
    review.write_batches(jobs, 6, tmp_path)
    batches = [json.loads((tmp_path / f'batch_{k}.json').read_text()) for k in range(1, 7)]
    assert sorted(len(b) for b in batches) == [2, 2, 2, 2, 3, 3]
    assert [j for b in batches for j in b] == jobs  # disjoint, in order, none lost
    assert not (tmp_path / 'batch_7.json').exists()


def test_judged_results_are_laid_over_the_template_by_identity(tmp_path: Path) -> None:
    template = [
        {'identity': 'Anna Berg', 'verdict': None, 'override': None, 'reason': None},
        {'identity': 'Frei Otto', 'verdict': None, 'override': None, 'reason': None},
    ]
    judged_rows = [
        {'identity': 'Frei Otto', 'verdict': 'not_shown', 'reason': 'buildings'},
        {'identity': 'Anna Berg', 'verdict': 'verified'},
    ]
    merged, problems = review.overlay(template, judged_rows)
    assert problems == []
    assert [(r['identity'], r['verdict'], r['reason']) for r in merged] == [
        ('Anna Berg', 'verified', None),
        ('Frei Otto', 'not_shown', 'buildings'),
    ]


def test_a_judged_identity_that_is_not_in_the_template_is_a_problem() -> None:
    _, problems = review.overlay(
        [{'identity': 'Anna Berg', 'verdict': None}],
        [{'identity': 'Nobody', 'verdict': 'verified'}],
    )
    assert 'Nobody' in problems[0]
