#!/usr/bin/env python3
"""The per-stage cost table: the pipeline with every stage on, and with each one off.

Each cell is one timed ingest block of a fresh library project whose processing choice is set before any
photo (``PUT .../processing``, plan ``docs/design/v080_rust/10_selectable_pipeline_plan.md`` section 5.3). The
block is ``scripts/bench/immich_compare/op_cmp.py``'s, so the stage seconds come from the frame engine's own
counters (``op_frame_engine_stage_seconds_total{stage}``, ``op_frame_engine_plan_seconds_total{plan}`` and the
photo counts), scraped before and after, and the end-to-end times (T1 searchable, T2 fully processed) are the
comparison harness's.

Two passes per cell. The attribution pass runs with ``OP_FRAME_ENGINE_STAGE_SYNC=1`` on the engine (kernel
stages wait for the card, so the seconds land in the stage that ran them) and supplies the milliseconds per
photo per stage and per branch. The throughput pass runs without it and supplies photos per second and the
wall milliseconds per photo of each plan. The engine's setting is restarted between the passes by the person
running this; the row records the pass named on the command line.

    PY=<repo>/.venv/bin/python
    export OP_CMP_DATA_ROOT=<public sets> OP_CMP_REPORT_DIR=<report folder>
    COMMON="--base-url URL --key-file FILE --compose-project NAME --gpu GPU-<uuid> --cpus <cpu list> \\
            --engine-metrics http://HOST:PORT/metrics --engine-container NAME --set s1 --folder <set as the API sees it> \\
            --out-dir <folder for cells.jsonl>"
    # engine up with OP_FRAME_ENGINE_STAGE_SYNC=1:
    $PY scripts/bench/stage_cost.py run $COMMON --pass attribution
    # engine restarted without it:
    $PY scripts/bench/stage_cost.py run $COMMON --pass throughput
    $PY scripts/bench/stage_cost.py table --out-dir <same folder>     # writes stage_cost.json and stage_cost.md

``--round ID`` suffixes every run tag (a retired project slug is refused, so use a new one per round). ``run --cells full,off-faces`` runs only the cells named; ``cells`` prints the cells and the choice each sends. ``--repeats N`` overrides the repeats (3 for ``full`` and ``photo_library``, else 1).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.immich_compare import cmpkit, op_cmp


CONTRACT = _REPO_ROOT / 'contracts' / 'json' / 'frame_engine_v1.json'
#: What each stage needs (``STAGE_REQUIRES`` of ``src/domain/processing_choice.py``): the closure of a
#: stage turned off is what a valid choice must also leave out.
REQUIRES = {
    'region': ('detect',),
    'embed_crops': ('detect',),
    'clustering': ('embed_crops',),
    'near_duplicates': ('embed_frame',),
}
FULL_STAGES = (
    'detect', 'region', 'embed_crops', 'embed_frame', 'faces', 'ocr', 'near_duplicates', 'signals',
    'clustering',
)  # fmt: skip
#: The stages one cell turns off (each with what needs it), after the plan's section 5.3.
OFF_STAGES = ('detect', 'embed_crops', 'embed_frame', 'faces', 'ocr', 'signals')
PRESET_CELLS = ('detect_and_label', 'detect_cluster_label', 'photo_library')
REPEATED = {'full': 3, 'photo_library': 3}
PASSES = ('attribution', 'throughput')
OK_STATUS = 'complete'


@dataclass(frozen=True)
class Cell:
    """One cell: a preset, or the exact stages left on."""

    name: str
    preset: str | None = None
    stages_on: tuple[str, ...] | None = None

    @property
    def repeats(self) -> int:
        return REPEATED.get(self.name, 1)


def dependents(stage: str) -> set[str]:
    """``stage`` and every stage that needs it, directly or through another."""
    out = {stage}
    grew = True
    while grew:
        grew = False
        for name, needs in REQUIRES.items():
            if name not in out and any(n in out for n in needs):
                out.add(name)
                grew = True
    return out


def cells() -> dict[str, Cell]:
    """Every cell of the table, by name, in table order."""
    out = {'full': Cell('full', preset='full')}
    for stage in OFF_STAGES:
        left = tuple(s for s in FULL_STAGES if s not in dependents(stage))
        out[f'off-{stage}'] = Cell(f'off-{stage}', stages_on=left)
    out['full-previews'] = Cell('full-previews', stages_on=(*FULL_STAGES, 'previews'))
    for preset in PRESET_CELLS:
        out[preset] = Cell(preset, preset=preset)
    return out


def contract_stage_branch(path: Path = CONTRACT) -> dict[str, str]:
    """The stage-to-branch map of the engine contract (``STAGE_BRANCH``)."""
    return dict(json.loads(path.read_text(encoding='utf-8'))['stage_branch'])


def _split(delta: dict[str, float], name: str, label: str) -> dict[str, float]:
    """The series ``name`` of a counter delta, by the value of ``label``."""
    out: dict[str, float] = {}
    for key, value in delta.items():
        series, labels = cmpkit.parse_series_key(key)
        if series == name and label in labels:
            out[labels[label]] = out.get(labels[label], 0.0) + value
    return out


def cost_of_row(row: dict[str, Any], stage_branch: dict[str, str]) -> dict[str, Any]:
    """Milliseconds per photo of one block, from the engine counter deltas of its row: per stage
    (``delta stage seconds / delta photos answered ok``), per branch through ``stage_branch``, and per plan
    (``delta plan seconds / delta plan photos``, the wall time from arrival to answer)."""
    delta = row['engine']['counter_delta']
    photos = _split(delta, 'op_frame_engine_images_total', 'status').get('ok', 0.0)
    if photos <= 0:
        raise ValueError(
            f'run {row.get("run_tag")}: the engine answered no photo ok during the block'
        )
    seconds = _split(delta, 'op_frame_engine_stage_seconds_total', 'stage')
    unknown = sorted(set(seconds) - set(stage_branch))
    if unknown:
        raise ValueError(
            f'run {row.get("run_tag")}: stages without a branch in the contract: {unknown}'
        )
    stage_ms = {stage: 1000.0 * s / photos for stage, s in seconds.items()}
    branch_ms: dict[str, float] = {}
    for stage, ms in stage_ms.items():
        branch_ms[stage_branch[stage]] = branch_ms.get(stage_branch[stage], 0.0) + ms
    plan_photos = _split(delta, 'op_frame_engine_plan_photos_total', 'plan')
    plan_seconds = _split(delta, 'op_frame_engine_plan_seconds_total', 'plan')
    plans = {
        plan: {'photos': n, 'wall_ms_per_photo': 1000.0 * plan_seconds.get(plan, 0.0) / n}
        for plan, n in plan_photos.items()
        if n > 0
    }
    total_photos = sum(p['photos'] for p in plans.values())
    wall = (
        1000.0 * sum(plan_seconds.values()) / total_photos if total_photos else None
    )  # photos of every plan together
    return {
        'photos_ok': photos, 'stage_ms_per_photo': stage_ms, 'branch_ms_per_photo': branch_ms,
        'stage_sum_ms_per_photo': sum(stage_ms.values()), 'plans': plans, 'wall_ms_per_photo': wall,
    }  # fmt: skip


def median_of(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def _round(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


def summarise(rows: list[dict[str, Any]], stage_branch: dict[str, str]) -> list[dict[str, Any]]:
    """One entry per cell: the median over its complete blocks of each pass. A block that did not
    complete is listed in ``excluded`` and never folded in. ``saved_*`` compare with ``full``."""
    by_cell: dict[str, dict[str, list[dict[str, Any]]]] = {}
    excluded: dict[str, list[str]] = {}
    for item in rows:
        cell, pass_name, row = item['cell'], item['pass'], item['row']
        if row.get('status') != OK_STATUS:
            excluded.setdefault(cell, []).append(f'{row.get("run_tag")}: {row.get("status")}')
            continue
        by_cell.setdefault(cell, {}).setdefault(pass_name, []).append({'row': row, **item})
    out: list[dict[str, Any]] = []
    for name in cells():
        passes = by_cell.get(name)
        if not passes and name not in excluded:
            continue
        passes = passes or {}
        attribution = [cost_of_row(i['row'], stage_branch) for i in passes.get('attribution', [])]
        throughput = [cost_of_row(i['row'], stage_branch) for i in passes.get('throughput', [])]
        rows_t = [i['row'] for i in passes.get('throughput', [])]
        branches = sorted({b for c in attribution for b in c['branch_ms_per_photo']})
        out.append({
            'cell': name,
            'runs': {p: len(v) for p, v in passes.items()},
            'excluded': excluded.get(name, []),
            'stage_ms_per_photo': {
                stage: _round(median_of([c['stage_ms_per_photo'].get(stage) for c in attribution]), 2)
                for stage in sorted({s for c in attribution for s in c['stage_ms_per_photo']})
            },
            'branch_ms_per_photo': {
                b: _round(median_of([c['branch_ms_per_photo'].get(b) for c in attribution]), 2) for b in branches
            },
            'stage_sum_ms_per_photo': _round(median_of([c['stage_sum_ms_per_photo'] for c in attribution]), 2),
            'wall_ms_per_photo': _round(median_of([c['wall_ms_per_photo'] for c in throughput]), 2),
            'plans': sorted({p for c in throughput for p in c['plans']}),
            'photos_per_s': _round(median_of([r.get('photos_per_s_full') for r in rows_t]), 2),
            't1_searchable_s': _round(median_of([r.get('t1_searchable_s') for r in rows_t])),
            't2_full_s': _round(median_of([r.get('t2_full_s') for r in rows_t])),
        })  # fmt: skip
    full = next((e for e in out if e['cell'] == 'full'), None)
    for entry in out:
        for key in ('stage_sum_ms_per_photo', 'wall_ms_per_photo'):
            have, base = entry[key], full[key] if full else None
            entry[f'saved_{key}'] = None if have is None or base is None else round(base - have, 2)
    return out


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return '-'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def markdown(entries: list[dict[str, Any]]) -> str:
    """The cost table. Milliseconds per photo: ``stage sum`` and the branch columns from the attribution
    pass, ``wall`` and photos per second from the throughput pass; ``saved`` is ``full`` minus the cell."""
    branches = sorted({b for e in entries for b in e['branch_ms_per_photo']})
    head = ['cell', 'runs (attr/thr)', 'stage sum ms', 'saved ms', *(f'{b} ms' for b in branches),
            'wall ms', 'saved wall ms', 'photos/s', 'T1 s', 'T2 s', 'plan']  # fmt: skip
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for e in entries:
        runs = f'{e["runs"].get("attribution", 0)}/{e["runs"].get("throughput", 0)}'
        cols = [
            e['cell'], runs, _fmt(e['stage_sum_ms_per_photo']), _fmt(e['saved_stage_sum_ms_per_photo']),
            *(_fmt(e['branch_ms_per_photo'].get(b)) for b in branches),
            _fmt(e['wall_ms_per_photo']), _fmt(e['saved_wall_ms_per_photo']), _fmt(e['photos_per_s'], 2),
            _fmt(e['t1_searchable_s']), _fmt(e['t2_full_s']), ', '.join(e['plans']) or '-',
        ]  # fmt: skip
        lines.append('| ' + ' | '.join(cols) + ' |')
    skipped = [f'- {e["cell"]}: {", ".join(e["excluded"])}' for e in entries if e['excluded']]
    if skipped:
        lines += ['', 'Blocks left out (did not complete):', *skipped]
    return '\n'.join(lines) + '\n'


def expected_stages(cell: Cell) -> dict[str, bool] | None:
    """The stage booleans a custom cell must be served back as (``None`` for a preset: the server's)."""
    return None if cell.stages_on is None else op_cmp.stages_body(list(cell.stages_on))


def block_argv(common: list[str], cell: Cell, tag: str, pass_name: str) -> list[str]:
    """The ``op_cmp.py run`` arguments of one block: the shared ones, the cell's choice and its tag."""
    argv = ['run', *common, '--label', f'stage-cost-{cell.name}-{pass_name}', '--run-tag', tag,
            '--engine-pass', pass_name]  # fmt: skip
    if cell.preset:
        argv += ['--preset', cell.preset]
    else:
        argv += ['--stages-on', ','.join(cell.stages_on or ())]
    return argv


def run_tag(cell: str, pass_name: str, repeat: int, round_id: str) -> str:
    """The block's run tag, with the round: the comparison project's slug comes from the tag and a retired slug
    is refused (409 ``slug_retired``), so a second round must not reuse the first round's tags."""
    return f'sc-{cell}-{pass_name[:4]}-r{repeat}-{round_id}'


def run_cells(args: argparse.Namespace, common: list[str]) -> int:
    chosen = cells()
    names = args.cells.split(',') if args.cells else list(chosen)
    unknown = [n for n in names if n not in chosen]
    if unknown:
        raise SystemExit(f'unknown cell(s) {unknown}; the cells are {list(chosen)}')
    out_dir = cmpkit.location(args.out_dir, '--out-dir')
    sink = cmpkit.Jsonl(out_dir / 'cells.jsonl')
    code = 0
    for name in names:
        cell = chosen[name]
        for repeat in range(1, (args.repeats or cell.repeats) + 1):
            tag = run_tag(name, args.pass_name, repeat, args.round_id)
            block_args = op_cmp.build_parser().parse_args(
                block_argv(common, cell, tag, args.pass_name)
            )
            exit_code, row = op_cmp.timed_block(block_args)
            served = row.get('processing_stages')
            want = expected_stages(cell)
            valid = want is None or served == want
            if not valid:
                row['status'] = 'invalid'
                print(
                    json.dumps(
                        {
                            'cell': name,
                            'invalid': 'served stages differ from the cell',
                            'served': served,
                        }
                    )
                )
            sink.write({'cell': name, 'pass': args.pass_name, 'repeat': repeat, 'row': row})
            if exit_code == cmpkit.REFUSED_EXIT:
                return exit_code
            code = code or (exit_code if exit_code else (0 if valid else 5))
    return code


def table(args: argparse.Namespace) -> int:
    out_dir = cmpkit.location(args.out_dir, '--out-dir')
    lines = (out_dir / 'cells.jsonl').read_text(encoding='utf-8').splitlines()
    rows = [json.loads(x) for x in lines if x.strip()]
    entries = summarise(rows, contract_stage_branch())
    (out_dir / 'stage_cost.json').write_text(
        json.dumps(entries, indent=1, sort_keys=True), encoding='utf-8'
    )
    (out_dir / 'stage_cost.md').write_text(markdown(entries), encoding='utf-8')
    print(out_dir / 'stage_cost.md')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest='step', required=True)
    r = sub.add_parser(
        'run', help='run the cells (the arguments after --out-dir go to op_cmp.py run)'
    )
    r.add_argument('--pass', dest='pass_name', required=True, choices=PASSES)
    r.add_argument(
        '--round',
        dest='round_id',
        default=datetime.now(UTC).strftime('%m%d%H%M'),
        help='suffix of every run tag (default: the start time); use a new one per round and the same '
        'one for both passes of a round',
    )
    r.add_argument('--cells', help='comma list of cells (default: all)')
    r.add_argument(
        '--repeats',
        type=int,
        help='blocks per cell (default: 3 for full and photo_library, else 1)',
    )
    r.add_argument(
        '--out-dir', type=Path, required=True, help='folder of cells.jsonl and the table'
    )
    sub.add_parser('cells', help='print the cells and the choice each sends')
    t = sub.add_parser('table', help='write stage_cost.json and stage_cost.md from cells.jsonl')
    t.add_argument('--out-dir', type=Path, required=True)
    args, rest = parser.parse_known_args(argv)
    if args.step == 'table':
        if rest:
            parser.error(f'unexpected arguments {rest}')
        return table(args)
    if args.step == 'cells':
        for cell in cells().values():
            print(json.dumps({'cell': cell.name, 'preset': cell.preset, 'stages_on': cell.stages_on,
                              'repeats': cell.repeats}))  # fmt: skip
        return 0
    return run_cells(args, rest)


if __name__ == '__main__':
    sys.exit(main())
