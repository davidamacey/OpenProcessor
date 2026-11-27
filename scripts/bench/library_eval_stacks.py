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
``T-q60`` recall must be at least ``--bar`` (0.81, the research's MobileCLIP control) minus the half-width
of its 95 % Wilson interval, and no stack may hold photos of two families (mixed groups, point 0). Every
transform's recall is reported with its Wilson interval. Exit 0 pass, 1 a bar missed, 3 a photo failed to
ingest or no sample (no stack served).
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
    """Per-transform recall and the mixed groups of ``stacks`` (lists of image ids) over the ingested ``photos``."""
    info = {p['image_id']: p for p in photos if p.get('image_id')}
    stack_of: dict[str, int] = {}
    mixed = 0
    for index, members in enumerate(stacks):
        known = [info[i] for i in members if i in info]
        mixed += len({p['family'] for p in known}) > 1
        for p in known:
            stack_of[p['image_id']] = index
    original = {p['family']: p['image_id'] for p in info.values() if p['transform'] == ORIGINAL}
    hit: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for p in info.values():
        if p['transform'] == ORIGINAL or p['family'] not in original:
            continue
        total[p['transform']] += 1
        mine = stack_of.get(p['image_id'])
        hit[p['transform']] += mine is not None and mine == stack_of.get(original[p['family']])
    return {
        'per_transform': {t: _interval(hit[t], total[t]) for t in sorted(total)},
        'mixed_groups': {'k': mixed, 'n': len(stacks)},
    }


def served_stacks(api: Api) -> list[list[str]]:
    """The image ids of every served stack: the list by its cursor, each stack opened for its members."""
    return [
        [m['image_id'] for m in api.get(f'/library/stacks/{s["group_id"]}')['members']]
        for s in paged(api, '/library/stacks', 'stacks')
    ]


def judged(report: dict[str, Any], bar: float) -> list[dict[str, Any]]:
    """The two bars as verdict rows (pass, fail or too_few)."""
    q60 = report['per_transform'].get(GATE_TRANSFORM, _interval(0, 0))
    mixed = report['mixed_groups']
    empty = q60['n'] == 0 or mixed['n'] == 0
    return [
        {
            'bar': f'{GATE_TRANSFORM}_recall_at_least_{bar}_minus_wilson_margin',
            'verdict': 'too_few'
            if empty
            else ('pass' if recall_passes(q60['k'], q60['n'], bar) else 'fail'),
            **q60,
        },
        {
            'bar': 'mixed_groups_zero',
            'verdict': 'too_few' if empty else ('pass' if mixed['k'] == 0 else 'fail'),
            **mixed,
        },
    ]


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
    report = score(photos, served_stacks(client))
    rows = judged(report, args.bar)
    report |= {'families': len({p['family'] for p in photos}), 'bars': rows}
    report['verdict'] = 'fail' if any(r['verdict'] == 'fail' for r in rows) else rows[0]['verdict']
    for row in rows:
        print(f'{row["bar"]}: {row["k"]}/{row["n"]} {row["verdict"]}')
    for name, r in report['per_transform'].items():
        print(f'  {name}: {r["k"]}/{r["n"]} ({r["low95"]:.3f}-{r["high95"]:.3f})')
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    return exit_code(rows)


if __name__ == '__main__':
    sys.exit(main())
