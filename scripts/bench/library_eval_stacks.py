#!/usr/bin/env python3
"""Stacks gate (P5 row G4): do the product's served stacks hold the near-duplicate families together?

Takes the first ``--families`` families (default 300) of the tier-2 near-duplicate manifest
(``artifacts_local/near_dup/t2/near_dup_2000_t2.json``, ``docs/research/near_duplicate_detection.md``
section 7: ``originals[f]`` is family ``f``, ``copies`` carry ``family`` and ``transform``), writes each
family's original and copies into ``<work>/photos`` as ``<family:05d>__orig.<ext>`` and
``<family:05d>__<transform>.<ext>``, ingests the folder through ``POST /ingest/image`` (the load path of
the other library tools, ``_eval_api.ingest``), runs a full image-level duplicate scan
(``POST /near_duplicates/runs``), pages ``GET /library/stacks`` by its cursor and opens every stack
(``GET /library/stacks/{group_id}``) for its members. The tool talks to the API only.

    python -I scripts/bench/library_eval_stacks.py --project <slug> --manifest <t2 json> --work <dir> \
        [--api http://localhost:4603] [--api-root <path of --work/photos seen by the API>] \
        [--families 300] [--link copy|hardlink|symlink] [--bar 0.81] [--score-only] [--out report.json]

``--score-only`` skips the preparation, the ingest and the scan and scores the library recorded in
``<work>/library.json`` (written by the first run).

Bars (registered in the P5 card, G4): a copy is recalled when it is in the stack of its family's original.
Every photo row counts under its own transform label, also when two files share an ``image_id`` (``T-q60``
and ``CB-q60`` are the same bytes, so the product gives them one id). The two bars are decided apart:

* no stack may hold photos of two families (mixed groups, point 0), in every encoder space;
* ``T-q60`` recall, by the space of the run behind the stacks (``GET /near_duplicates/status``):
  MobileCLIP (``mobileclip2_s2*``) must reach ``--bar`` (0.81, the research's MobileCLIP control at the
  shipped cut 0.98) minus the half-width of its 95 % Wilson interval. PE (``pe_core_l14_336*``) is
  judged at the cut the research confirmed (0.92 or lower, section 10 of the note): ``T-q60`` recall at
  least ``PE_BAR_RECALL`` (0.90, the note's section 1.8 bar) minus the same margin. At a higher cut (the
  PE control at 0.98 recalls 0.000 of ``T-q60`` copies, section 8) no bar is registered and the row is
  reported as INFO. Another space is refused.

The report records the run's space, cut and member count; the tool refuses (exit 3) a run that is not
``current``, a member count that differs from the distinct ingested ids, and a transform with no scored
photo. Every transform's recall is reported with its Wilson interval. Exit 0 pass or info, 1 a bar
missed, 3 a photo failed to ingest, no sample, or a refused run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import (
    Api,
    HttpApi,
    exit_code,
    ingest,
    ingest_failure_lines,
    paged,
    wait_job,
)
from scripts.bench._eval_stats import wilson


if TYPE_CHECKING:
    from collections.abc import Callable

SOURCE = 'library_eval_stacks'
DEFAULT_FAMILIES = 300
BAR_RECALL = 0.81  # the research's MobileCLIP control at T-q60 (``docs/research/near_duplicate_detection.md``)
MOBILECLIP_SPACE_PREFIX = 'mobileclip2_s2'
PE_SPACE_PREFIX = 'pe_core_l14_336'
PE_BAR_RECALL = 0.90  # ``docs/research/near_duplicate_detection.md`` section 1.8, confirmed at 0.92 in section 10
PE_CONFIRMED_CUT = 0.92
GATE_TRANSFORM = 'T-q60'
ORIGINAL = 'orig'
JOB_TIMEOUT_SECONDS = 3600.0
Link = Literal['copy', 'hardlink', 'symlink']
_LINKERS: dict[str, Callable[[str, Path], Any]] = {
    'copy': shutil.copy2,
    'hardlink': os.link,
    'symlink': lambda src, dst: dst.symlink_to(src),
}


def prepare(manifest: Path, work: Path, families: int, link: Link) -> list[dict[str, Any]]:
    """Write the folder of the first ``families`` families; the photo rows (file, family, transform)."""
    doc = json.loads(manifest.read_text())
    out = work / 'photos'
    out.mkdir(parents=True, exist_ok=True)
    linker = _LINKERS[link]
    photos: list[dict[str, Any]] = []

    def place(source: str, family: int, transform: str) -> None:
        name = f'{family:05d}__{transform}{Path(source).suffix}'
        target = out / name
        if not target.exists():
            linker(source, target)
        photos.append({'file': name, 'family': family, 'transform': transform})

    for family in range(min(families, len(doc['originals']))):
        place(doc['originals'][family]['path'], family, ORIGINAL)
    for copy in doc['copies']:
        if copy['family'] < families:
            place(copy['path'], copy['family'], copy['transform'])
    return photos


def recall_passes(k: int, n: int, bar: float) -> bool:
    """``k`` of ``n`` reaches ``bar`` minus the half-width of its 95 % Wilson interval (none with no sample)."""
    if n == 0:
        return False
    low, high = wilson(k, n)
    return k / n >= bar - (high - low) / 2


def _interval(k: int, n: int) -> dict[str, Any]:
    low, high = wilson(k, n)
    return {'k': k, 'n': n, 'rate': k / n if n else None, 'low95': low, 'high95': high}


def score(photos: list[dict[str, Any]], stacks: list[list[str]]) -> dict[str, Any]:
    """Per-transform recall and the mixed groups of ``stacks`` (lists of image ids) over the ingested ``photos``.

    Rows, not ids, are counted: files with the same bytes share an ``image_id`` and each still counts under
    its own transform.
    """
    rows_of: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in photos:
        if p.get('image_id'):
            rows_of[p['image_id']].append(p)
    stack_of: dict[str, int] = {}
    mixed = 0
    for index, members in enumerate(stacks):
        known = [p for i in members for p in rows_of.get(i, [])]
        mixed += len({p['family'] for p in known}) > 1
        for i in members:
            if i in rows_of:
                stack_of[i] = index
    original = {
        p['family']: p['image_id']
        for rows in rows_of.values()
        for p in rows
        if p['transform'] == ORIGINAL
    }
    hit: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for rows in rows_of.values():
        for p in rows:
            if p['transform'] == ORIGINAL or p['family'] not in original:
                continue
            total[p['transform']] += 1
            mine = stack_of.get(p['image_id'])
            hit[p['transform']] += mine is not None and mine == stack_of.get(original[p['family']])
    return {
        'per_transform': {t: _interval(hit[t], total[t]) for t in sorted(total)},
        'mixed_groups': {'k': mixed, 'n': len(stacks)},
    }


def unscored_transforms(photos: list[dict[str, Any]], report: dict[str, Any]) -> list[str]:
    """Transform labels of the library that no scored photo carries (a tool or ingest fault, not a small sample)."""
    wanted = {p['transform'] for p in photos} - {ORIGINAL}
    return sorted(wanted - set(report['per_transform']))


def served_stacks(api: Api) -> list[list[str]]:
    """The image ids of every served stack: the list by its cursor, each stack opened for its members."""
    return [
        [m['image_id'] for m in api.get(f'/library/stacks/{s["group_id"]}')['members']]
        for s in paged(api, '/library/stacks', 'stacks')
    ]


def image_run(api: Api) -> dict[str, Any] | None:
    """The image-level ``current_run`` of ``GET /near_duplicates/status`` (``None`` when no run exists)."""
    for level in api.get('/near_duplicates/status')['levels']:
        if level['level'] == 'image':
            return level['current_run']  # type: ignore[no-any-return]
    return None


def run_record(run: dict[str, Any]) -> dict[str, Any]:
    """What the report keeps of the run behind the stacks: its space, cut and member count."""
    return {
        'id': run['id'],
        'status': run['status'],
        'space': run['space'],
        'dedup_cosine': run['params'].get('dedup_cosine'),
        'members_scored': run['members_scored'],
        'dedup_groups': run['dedup_groups'],
    }


def refusal(run: dict[str, Any] | None, photos: list[dict[str, Any]]) -> str | None:
    """Why the stacks cannot be judged (no current run, or a run over other photos than the ingested ones)."""
    if run is None or run['status'] != 'current':
        return 'no current image-level duplicate run'
    ids = {p['image_id'] for p in photos if p.get('image_id')}
    if run['members_scored'] != len(ids):
        return f'the run scored {run["members_scored"]} members, the library has {len(ids)} distinct images'
    if not run['space'].startswith((MOBILECLIP_SPACE_PREFIX, PE_SPACE_PREFIX)):
        return f'no G4 bar is registered for the space {run["space"]!r}'
    return None


def judged(
    report: dict[str, Any], bar: float, space: str, cut: float | None = None
) -> list[dict[str, Any]]:
    """The two bars as verdict rows (pass, fail, too_few or info), each decided on its own sample.

    The ``T-q60`` bar is the MobileCLIP ``bar``, or in the PE space ``PE_BAR_RECALL`` at a run cut of
    ``PE_CONFIRMED_CUT`` or lower; a PE run at a higher cut has no registered bar and the row is info.
    """
    q60 = report['per_transform'].get(GATE_TRANSFORM, _interval(0, 0))
    mixed = report['mixed_groups']
    is_pe = space.startswith(PE_SPACE_PREFIX)
    if is_pe and (cut is None or cut > PE_CONFIRMED_CUT):
        bar_name, q60_verdict = f'{GATE_TRANSFORM}_recall_info_no_pe_bar', 'info'
    else:
        needed = PE_BAR_RECALL if is_pe else bar
        bar_name = f'{GATE_TRANSFORM}_recall_at_least_{needed}_minus_wilson_margin'
        q60_verdict = 'pass' if recall_passes(q60['k'], q60['n'], needed) else 'fail'
    if q60['n'] == 0:
        q60_verdict = 'too_few'
    return [
        {'bar': bar_name, 'verdict': q60_verdict, **q60},
        {
            'bar': 'mixed_groups_zero',
            'verdict': 'too_few' if mixed['n'] == 0 else ('pass' if mixed['k'] == 0 else 'fail'),
            **mixed,
        },
    ]


def overall(rows: list[dict[str, Any]]) -> str:
    verdicts = {r['verdict'] for r in rows}
    for name in ('fail', 'too_few', 'info'):
        if name in verdicts:
            return name
    return 'pass'


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--api', default='http://localhost:4603')
    ap.add_argument('--project', required=True)
    ap.add_argument('--manifest', type=Path, required=True, help='near_dup_2000_t2.json')
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--api-root', help='path of <work>/photos as the API sees it')
    ap.add_argument('--families', type=int, default=DEFAULT_FAMILIES)
    ap.add_argument('--link', choices=sorted(_LINKERS), default='copy')
    ap.add_argument('--bar', type=float, default=BAR_RECALL)
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--out', type=Path)
    return ap


def main(argv: list[str] | None = None, api: Api | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = api or HttpApi(args.api, args.project)
    library = args.work / 'library.json'
    if args.score_only:
        photos = json.loads(library.read_text())['photos']
    else:
        photos = prepare(args.manifest, args.work, args.families, args.link)
        failed = ingest(client, photos, args.api_root or str(args.work / 'photos'), SOURCE)
        library.write_text(json.dumps({'photos': photos}))
        for line in ingest_failure_lines(failed, len(photos)):
            print(line)
        if failed:
            return exit_code([{'verdict': 'too_few'}])
        run = client.post('/near_duplicates/runs', {'level': 'image', 'mode': 'full'})
        status = wait_job(client, run['job_id'], JOB_TIMEOUT_SECONDS)
        if status != 'completed':
            print(f'the duplicate run ended {status}', file=sys.stderr)
            return exit_code([{'verdict': 'too_few'}])
    run = image_run(client)
    reason = refusal(run, photos)
    if reason or run is None:
        print(f'refused: {reason}', file=sys.stderr)
        return exit_code([{'verdict': 'too_few'}])
    report = score(photos, served_stacks(client))
    missing = unscored_transforms(photos, report)
    if missing:
        print(f'refused: transform {", ".join(missing)} has no scored photo', file=sys.stderr)
        return exit_code([{'verdict': 'too_few'}])
    rows = judged(report, args.bar, run['space'], run['params'].get('dedup_cosine'))
    report |= {'families': len({p['family'] for p in photos}), 'run': run_record(run), 'bars': rows}
    report['verdict'] = overall(rows)
    for row in rows:
        print(f'{row["bar"]}: {row["k"]}/{row["n"]} {row["verdict"]}')
    for name, r in report['per_transform'].items():
        print(f'  {name}: {r["k"]}/{r["n"]} ({r["low95"]:.3f}-{r["high95"]:.3f})')
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    return exit_code(rows)


if __name__ == '__main__':
    sys.exit(main())
