"""The per-stage cost table (``scripts/bench/stage_cost.py``): the cells, the dependency closure, the
milliseconds maths from a recorded pair of engine scrapes, and the table.

The scrapes hold a ``region`` stage and the per-plan counters: a table that read an older set of series
could not give these numbers.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import stage_cost
from scripts.bench.immich_compare import cmpkit, op_cmp


if TYPE_CHECKING:
    from pathlib import Path


BEFORE = """\
# TYPE op_frame_engine_images counter
op_frame_engine_images_total{status="ok",decode_route="gpu"} 100.0
op_frame_engine_images_total{status="corrupt",decode_route="none"} 1.0
# TYPE op_frame_engine_stage_seconds counter
op_frame_engine_stage_seconds_total{stage="decode"} 5.0
op_frame_engine_stage_seconds_total{stage="detect"} 10.0
# TYPE op_frame_engine_plan_photos counter
op_frame_engine_plan_photos_total{plan="detect+embed_frame"} 100.0
# TYPE op_frame_engine_plan_seconds counter
op_frame_engine_plan_seconds_total{plan="detect+embed_frame"} 50.0
# EOF
"""

# Ten more photos: six ran `detect+embed_frame`, four ran `region` (the plate pass).
AFTER = """\
# TYPE op_frame_engine_images counter
op_frame_engine_images_total{status="ok",decode_route="gpu"} 106.0
op_frame_engine_images_total{status="ok",decode_route="cpu_progressive"} 4.0
op_frame_engine_images_total{status="corrupt",decode_route="none"} 1.0
# TYPE op_frame_engine_stage_seconds counter
op_frame_engine_stage_seconds_total{stage="decode"} 5.5
op_frame_engine_stage_seconds_total{stage="detect"} 11.0
op_frame_engine_stage_seconds_total{stage="region"} 0.3
op_frame_engine_stage_seconds_total{stage="embed_pe_frame"} 0.4
op_frame_engine_stage_seconds_total{stage="embed_pe_crops"} 0.2
op_frame_engine_stage_seconds_total{stage="derivative_render"} 0.1
# TYPE op_frame_engine_plan_photos counter
op_frame_engine_plan_photos_total{plan="detect+embed_frame"} 106.0
op_frame_engine_plan_photos_total{plan="region"} 4.0
# TYPE op_frame_engine_plan_seconds counter
op_frame_engine_plan_seconds_total{plan="detect+embed_frame"} 53.0
op_frame_engine_plan_seconds_total{plan="region"} 0.8
# EOF
"""


@pytest.fixture(scope='module')
def stage_branch() -> dict[str, str]:
    return stage_cost.contract_stage_branch()


def _row(before: str = BEFORE, after: str = AFTER, **extra: Any) -> dict[str, Any]:
    delta = op_cmp.counter_delta(cmpkit.scrape_text(before), cmpkit.scrape_text(after))
    return {
        'status': 'complete', 'run_tag': 'sc-x', 'engine': {'counter_delta': delta},
        'photos_per_s_full': 20.0, 't1_searchable_s': 4.0, 't2_full_s': 9.0, **extra,
    }  # fmt: skip


def test_milliseconds_per_photo_come_from_the_delta_of_the_scrapes(
    stage_branch: dict[str, str],
) -> None:
    cost = stage_cost.cost_of_row(_row(), stage_branch)
    assert cost['photos_ok'] == 10  # the corrupt photo and the earlier ones are not in the delta
    ms = cost['stage_ms_per_photo']
    assert ms['decode'] == pytest.approx(50.0)
    assert ms['detect'] == pytest.approx(100.0)
    assert ms['region'] == pytest.approx(30.0)
    assert ms['embed_pe_frame'] == pytest.approx(40.0)
    assert ms['embed_pe_crops'] == pytest.approx(20.0)
    assert cost['stage_sum_ms_per_photo'] == pytest.approx(250.0)


def test_stages_sum_per_branch_through_the_contracts_map(stage_branch: dict[str, str]) -> None:
    branches = stage_cost.cost_of_row(_row(), stage_branch)['branch_ms_per_photo']
    assert branches == pytest.approx(
        {
            'always': 50.0,
            'detect': 100.0,
            'region': 30.0,
            'embed_frame': 40.0,
            'embed_crops': 20.0,
            'derivatives': 10.0,
        }
    )


def test_each_plan_has_its_own_wall_milliseconds_per_photo(stage_branch: dict[str, str]) -> None:
    cost = stage_cost.cost_of_row(_row(), stage_branch)
    plans = cost['plans']
    assert plans['detect+embed_frame']['photos'] == 6
    assert plans['detect+embed_frame']['wall_ms_per_photo'] == pytest.approx(500.0)
    assert plans['region']['wall_ms_per_photo'] == pytest.approx(200.0)
    assert cost['wall_ms_per_photo'] == pytest.approx(380.0)  # (3.0 + 0.8) s over 10 photos


def test_a_block_with_no_photo_or_an_unmapped_stage_is_refused(
    stage_branch: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match='no photo ok'):
        stage_cost.cost_of_row(_row(before=AFTER, after=AFTER), stage_branch)
    odd = AFTER.replace('stage="region"', 'stage="not_a_stage"')
    with pytest.raises(ValueError, match='not_a_stage'):
        stage_cost.cost_of_row(_row(after=odd), stage_branch)


def test_a_counter_that_went_down_means_the_engine_restarted() -> None:
    restarted = AFTER.replace(
        '{status="ok",decode_route="gpu"} 106.0', '{status="ok",decode_route="gpu"} 3.0'
    )
    with pytest.raises(SystemExit, match='restarted'):
        op_cmp.counter_delta(cmpkit.scrape_text(BEFORE), cmpkit.scrape_text(restarted))


def test_every_stage_of_the_contract_maps_to_a_plan_branch_or_always_or_derivatives(
    stage_branch: dict[str, str],
) -> None:
    contract = json.loads(stage_cost.CONTRACT.read_text(encoding='utf-8'))
    assert set(stage_branch) == set(contract['stages'])
    assert set(stage_branch.values()) <= {*contract['branches'], 'always', 'derivatives'}


def test_a_stage_turned_off_takes_what_needs_it() -> None:
    assert stage_cost.dependents('detect') == {'detect', 'region', 'embed_crops', 'clustering'}
    assert stage_cost.dependents('embed_frame') == {'embed_frame', 'near_duplicates'}
    assert stage_cost.dependents('faces') == {'faces'}


def test_the_cells_are_the_plans_and_leave_no_dependent_of_an_off_stage_on() -> None:
    table = stage_cost.cells()
    assert list(table) == [
        'full', 'off-detect', 'off-embed_crops', 'off-embed_frame', 'off-faces', 'off-ocr',
        'off-signals', 'full-previews', 'detect_and_label', 'detect_cluster_label', 'photo_library',
    ]  # fmt: skip
    assert table['full'].preset == 'full'
    assert table['photo_library'].preset == 'photo_library'
    assert set(table['off-detect'].stages_on or ()) == {
        'embed_frame', 'faces', 'ocr', 'near_duplicates', 'signals',
    }  # fmt: skip
    assert 'clustering' not in (table['off-embed_crops'].stages_on or ())
    assert 'near_duplicates' not in (table['off-embed_frame'].stages_on or ())
    assert 'previews' in (table['full-previews'].stages_on or ())
    assert [c.repeats for c in (table['full'], table['photo_library'], table['off-faces'])] == [
        3,
        3,
        1,
    ]


def test_a_custom_cell_names_every_stage_so_a_typo_cannot_turn_one_off() -> None:
    body = stage_cost.expected_stages(stage_cost.cells()['off-faces'])
    assert body is not None
    assert body['faces'] is False
    assert body['ocr'] is True
    assert set(body) == set(op_cmp.PROCESSING_STAGES)
    assert stage_cost.expected_stages(stage_cost.cells()['full']) is None
    with pytest.raises(SystemExit, match='unknown processing stage'):
        op_cmp.stages_body(['detect', 'facs'])


def test_a_block_is_started_with_arguments_op_cmp_accepts() -> None:
    common = [
        '--base-url', 'http://stub', '--key-file', 'k', '--compose-project', 'p', '--gpu', 'GPU-x',
        '--cpus', '0-3', '--engine-metrics', 'http://stub/metrics', '--engine-container', 'e',
        '--set', 's1', '--folder', '/data/s1', '--report-dir', 'r',
    ]  # fmt: skip
    cells = stage_cost.cells()
    off = op_cmp.build_parser().parse_args(
        stage_cost.block_argv(common, cells['off-faces'], 'sc-off-faces-attr-r1', 'attribution')
    )
    assert off.preset is None
    assert 'faces' not in off.stages_on
    assert 'ocr' in off.stages_on
    assert off.engine_pass == 'attribution'
    assert off.run_tag == 'sc-off-faces-attr-r1'
    like = op_cmp.build_parser().parse_args(
        stage_cost.block_argv(common, cells['photo_library'], 't', 'throughput')
    )
    assert like.preset == 'photo_library'
    assert like.stages_on is None


def _item(cell: str, pass_name: str, row: dict[str, Any]) -> dict[str, Any]:
    return {'cell': cell, 'pass': pass_name, 'repeat': 1, 'row': row}


def test_the_summary_takes_medians_compares_with_full_and_leaves_incomplete_blocks_out(
    stage_branch: dict[str, str],
) -> None:
    half = AFTER.replace('stage="detect"} 11.0', 'stage="detect"} 10.5')
    items = [
        _item('full', 'attribution', _row()),
        _item('full', 'throughput', _row(photos_per_s_full=20.0)),
        _item('off-faces', 'attribution', _row(after=half)),
        _item('off-faces', 'throughput', _row(photos_per_s_full=26.0)),
        _item('off-ocr', 'throughput', _row(status='timeout')),
    ]
    entries = {e['cell']: e for e in stage_cost.summarise(items, stage_branch)}
    assert entries['full']['stage_sum_ms_per_photo'] == pytest.approx(250.0)
    assert entries['off-faces']['stage_sum_ms_per_photo'] == pytest.approx(
        200.0
    )  # detect 50 ms, not 100
    assert entries['off-faces']['saved_stage_sum_ms_per_photo'] == pytest.approx(50.0)
    assert entries['full']['saved_wall_ms_per_photo'] == 0
    assert entries['off-faces']['photos_per_s'] == 26.0
    assert entries['off-ocr']['excluded'] == ['sc-x: timeout']
    assert entries['off-ocr']['wall_ms_per_photo'] is None


def test_the_markdown_has_a_row_per_cell_and_a_column_per_branch(
    stage_branch: dict[str, str],
) -> None:
    items = [_item('full', 'attribution', _row()), _item('full', 'throughput', _row())]
    text = stage_cost.markdown(stage_cost.summarise(items, stage_branch))
    header = text.splitlines()[0]
    for column in ('cell', 'stage sum ms', 'region ms', 'embed_frame ms', 'wall ms', 'photos/s'):
        assert column in header
    assert '| full | 1/1 | 250.0 |' in text
    assert 'detect+embed_frame' in text
    assert 'region' in text


def _common(report: Path) -> list[str]:
    return [
        '--base-url', 'http://stub', '--key-file', 'k', '--compose-project', 'p', '--gpu', 'GPU-x',
        '--cpus', '0-3', '--engine-metrics', 'http://stub/metrics', '--engine-container', 'e',
        '--set', 's1', '--folder', '/data/s1', '--report-dir', str(report),
    ]  # fmt: skip


def test_the_cells_command_lists_every_cell_with_its_choice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert stage_cost.main(['cells']) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [x['cell'] for x in lines] == list(stage_cost.cells())
    assert lines[0] == {'cell': 'full', 'preset': 'full', 'stages_on': None, 'repeats': 3}


def test_run_keeps_a_row_per_block_and_marks_a_cell_served_other_stages_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served = {'wrong': True}

    def fake_block(args: Any) -> tuple[int, dict[str, Any]]:
        stages = args.stages_on
        row = {'status': 'complete', 'run_tag': args.run_tag, 'engine_pass': args.engine_pass,
               'processing_stages': served if stages is None else op_cmp.stages_body(stages)}  # fmt: skip
        return 0, row

    monkeypatch.setattr(op_cmp, 'timed_block', fake_block)
    out = tmp_path / 'out'
    argv = [
        'run',
        '--pass',
        'attribution',
        '--cells',
        'off-faces',
        '--round',
        'k1',
        '--out-dir',
        str(out),
    ]
    assert stage_cost.main([*argv, *_common(tmp_path)]) == 0
    kept = [json.loads(x) for x in (out / 'cells.jsonl').read_text().splitlines()]
    assert [(k['cell'], k['pass'], k['row']['status']) for k in kept] == [
        ('off-faces', 'attribution', 'complete')
    ]
    assert kept[0]['row']['run_tag'] == 'sc-off-faces-attr-r1-k1'

    monkeypatch.setattr(
        op_cmp,
        'timed_block',
        lambda a: (0, {'status': 'complete', 'run_tag': a.run_tag, 'processing_stages': served}),
    )
    assert stage_cost.main([*argv, *_common(tmp_path)]) == 5
    last = json.loads((out / 'cells.jsonl').read_text().splitlines()[-1])
    assert last['row']['status'] == 'invalid'


def test_run_refuses_an_unknown_cell(tmp_path: Path) -> None:
    argv = ['run', '--pass', 'throughput', '--cells', 'off-everything', '--out-dir', str(tmp_path)]
    with pytest.raises(SystemExit, match='unknown cell'):
        stage_cost.main([*argv, *_common(tmp_path)])


def test_run_tags_carry_the_round_so_a_second_round_never_meets_a_retired_slug() -> None:
    first = stage_cost.run_tag('full', 'attribution', 1, 'a1')
    again = stage_cost.run_tag('full', 'attribution', 1, 'b2')
    assert first != again
    assert first.endswith('a1')
    slug = op_cmp.project_slug(None, 'coco', first)
    assert slug != op_cmp.project_slug(None, 'coco', again)
