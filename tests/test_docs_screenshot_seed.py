"""The docs screenshot seeding (issue #335): the pure decisions the seeder makes before it
touches a stack, and the illustrative-results and stand-in segmenter helpers it relies on."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'frontend' / 'scripts'))
sys.path.insert(0, str(ROOT / 'docker' / 'test'))

import fake_segmenter
from docs_screenshots import ctx, registry, seed

from scripts.curation import seed_docs_run_results as results


def _listing(*slugs: str) -> dict:
    return {'projects': [{'slug': s} for s in ('default', *slugs)]}


def test_an_empty_stack_is_seeded() -> None:
    assert seed.stack_state(_listing()) == 'empty'


def test_a_fully_seeded_stack_is_left_alone() -> None:
    assert seed.stack_state(_listing(*ctx.SEEDED_PROJECTS)) == 'seeded'


@pytest.mark.parametrize('extra', [('private-one',), ('private-one', *ctx.SEEDED_PROJECTS)])
def test_a_stack_holding_anything_else_is_refused(extra: tuple[str, ...]) -> None:
    with pytest.raises(seed.SeedError, match='private-one'):
        seed.stack_state(_listing(*extra))


def test_a_partly_seeded_stack_is_refused() -> None:
    with pytest.raises(seed.SeedError, match=r'beside the seeded ones'):
        seed.stack_state(_listing(ctx.MAIN_PROJECT))


def test_the_import_mapping_goes_by_name_through_the_rename() -> None:
    preview = {
        'classes': [
            {'dataset_class': 'Car'},
            {'dataset_class': 'automobile'},
            {'dataset_class': 'bus'},
        ]
    }
    ids = {'car': 7, 'bus': 9}
    got = seed.import_mapping(preview, ids, seed.YOLO_TO_CLASS)
    assert got == [
        {'dataset_class': 'Car', 'action': 'map', 'class_id': 7},
        {'dataset_class': 'automobile', 'action': 'map', 'class_id': 7},
        {'dataset_class': 'bus', 'action': 'map', 'class_id': 9},
    ]


def test_an_unknown_class_in_the_preview_is_an_error_not_a_guess() -> None:
    with pytest.raises(KeyError):
        seed.import_mapping({'classes': [{'dataset_class': 'zebra'}]}, {'car': 1}, {})


def test_the_wheel_profile_body_is_the_example_without_comment_and_name() -> None:
    example = json.loads(seed.WHEEL_EXAMPLE.read_text())
    body = seed.wheel_profile_body(example)
    assert '_comment' not in body
    assert 'name' not in body
    assert body['segmenter_text_prompt'] == 'wheel'
    assert body['parent_classes'] == ['car']


def test_the_worker_pass_count_is_read_from_its_last_summary_line() -> None:
    log = (
        'x region_worker_done avg_cps=1 elapsed_s=2 processed=155 written=155\n'
        'x region_worker_done avg_cps=0 elapsed_s=1 processed=0 written=0\n'
    )
    assert seed.worker_processed(log) == 0
    assert seed.worker_processed(log.splitlines()[0]) == 155
    assert seed.worker_processed('nothing here') == 0


def test_missing_public_data_is_named(tmp_path: Path) -> None:
    (tmp_path / 'import_fixture').mkdir()
    assert seed.missing_data(tmp_path) == ['coco_va_readme']


def test_staging_refuses_without_the_fetched_data(tmp_path: Path) -> None:
    with pytest.raises(seed.SeedError, match='make sample-coco-import'):
        seed.stage_public_data(tmp_path / 'none', tmp_path / 'source')


def test_staging_copies_each_dataset_once(tmp_path: Path) -> None:
    samples, source = tmp_path / 'samples', tmp_path / 'source'
    for name in seed.STAGED:
        (samples / name).mkdir(parents=True)
        (samples / name / 'a.txt').write_text(name)
    seed.stage_public_data(samples, source)
    (source / 'coco_sample' / 'a.txt').write_text('edited')
    seed.stage_public_data(samples, source)  # a re-run leaves staged data alone
    assert (source / 'coco_sample' / 'a.txt').read_text() == 'edited'
    assert (source / 'import_fixture' / 'a.txt').read_text() == 'import_fixture'


def test_every_seeded_state_is_a_registered_state() -> None:
    assert len(registry.SEEDED_STATES) == 16
    assert set(registry.SEEDED_STATES) <= set(registry.STATES)


def test_the_confusion_matrix_keeps_every_class_support() -> None:
    supports = [50, 30, 20, 7]
    matrix = results.confusion_counts(supports)
    assert [sum(row) for row in matrix] == supports
    assert all(matrix[i][i] > sum(matrix[i]) / 2 for i in range(4))


def test_per_class_rows_are_derived_from_the_matrix() -> None:
    rows = results.per_class_rows(['a', 'b'], [[8, 2], [1, 9]])
    assert rows[0]['support'] == 10
    assert rows[0]['precision'] == round(8 / 9, 3)
    assert rows[1]['recall'] == 0.9


def test_the_stand_in_segmenter_honours_the_request_limits() -> None:
    every = fake_segmenter.segment(
        {'max_candidates': 4, 'return_masks': True, 'text_prompt': 'wheel'}
    )
    assert len(every['candidates']) == 3
    assert all(c['mask_polygon'] for c in every['candidates'])
    capped = fake_segmenter.segment({'max_candidates': 1})
    assert [c['score'] for c in capped['candidates']] == [0.91]
    assert capped['candidates'][0]['mask_polygon'] is None
    floor = fake_segmenter.segment({'max_candidates': 4, 'min_score': 0.5})
    assert [c['score'] for c in floor['candidates']] == [0.91, 0.86]


def test_the_stand_in_segmenter_answers_every_prompt_of_one_image_in_order() -> None:
    answer = fake_segmenter.segment_prompts(
        {
            'prompts': [
                {'text_prompt': 'wheel', 'max_candidates': 1},
                {'text_prompt': 'door', 'max_candidates': 4, 'min_score': 0.5},
            ],
            'return_masks': True,
        }
    )
    assert answer is not None
    assert [r['prompt'] for r in answer['results']] == ['wheel', 'door']
    assert [len(r['candidates']) for r in answer['results']] == [1, 2]
    assert all(c['mask_polygon'] for r in answer['results'] for c in r['candidates'])
    assert all(r['error'] is None for r in answer['results'])


def test_the_stand_in_segmenter_refuses_the_prompt_counts_the_real_one_refuses() -> None:
    assert fake_segmenter.segment_prompts({'prompts': []}) is None
    assert fake_segmenter.segment_prompts({}) is None
    many = [{'text_prompt': f'p{i}'} for i in range(fake_segmenter.MAX_PROMPTS + 1)]
    assert fake_segmenter.segment_prompts({'prompts': many}) is None
    assert fake_segmenter.segment_prompts({'prompts': many[:-1]}) is not None


def test_the_seed_scripts_take_a_project_defaulting_to_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_CURATION_PROJECT', 'from-env')
    run = ['--job-id', str(uuid.uuid4()), '--class', 'a=1']
    assert results.build_parser().parse_args(run).project == 'from-env'
    assert results.build_parser().parse_args([*run, '--project', 'p']).project == 'p'


def test_the_run_results_seeder_runs_in_the_ml_container_not_the_api_container() -> None:
    argv = seed.run_results_argv('shots-ml', 'coco-import', 'job-1', ['--class=car=3'])
    assert argv[:4] == ['docker', 'exec', 'shots-ml', 'python']
    assert argv[4:] == [
        'scripts/curation/seed_docs_run_results.py',
        '--project',
        'coco-import',
        '--job-id',
        'job-1',
        '--class=car=3',
    ]


@pytest.mark.parametrize(
    ('answer', 'made'),
    [((201, {}), True), ((422, {'errors': [{'code': 'no_candidate_source'}]}), False)],
)
def test_a_wheel_profile_is_skipped_only_when_the_install_has_no_segmenter(
    answer: tuple[int, dict], made: bool
) -> None:
    assert seed.create_wheel_profile(lambda *_a: answer, 'p', 'wheels', activate=False) is made


def test_any_other_refusal_of_a_wheel_profile_stops_the_seeding() -> None:
    with pytest.raises(seed.SeedError, match='409'):
        seed.create_wheel_profile(lambda *_a: (409, {}), 'p', 'wheels', activate=False)
