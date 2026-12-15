#!/usr/bin/env python3
"""Check the region-detection cascade against a ground-truth YOLO dataset.

Point it at a YOLO dataset of whole frames labeled with the *region* class
(e.g. ``nc: 1, names: {0: defect}``, background frames included) whose
images were ingested — typically with ``import_labeled_dataset.py
--images-only`` so the region labels never enter the item class registry.
It reads every item on those frames from the project's record, takes the region
boxes in an accepted status (``--accept-status``, default ``detected``) and
scores them against the ground truth:

* recall at IoU 0.5 and at ``--iou``, precision, F1, mean IoU of matches
  (greedy one-to-one matching, highest IoU first);
* the false-positive gate: background frames with >= 1 region, and the
  number of such regions;
* frames not ingested, frames with no items (the ingest detector found no
  parent object), and frames still pending in the cascade — pending frames
  are reported and left out of the metrics, never counted as misses
  (``--wait-pending`` polls until the cohort drains);
* breakdowns by region detector and by region status, plus, for missed
  boxes, whether a region in a *non*-accepted status (e.g. ``verify_rejected``)
  did cover them.

Outputs under ``--out-dir``: ``summary.json``, ``misses.jsonl`` (every missed
GT box, worst first) and ``false_positives.jsonl``; a table goes to stdout.

Cohort, in order of precedence:

* ``--import-id`` — a dataset import of this project (``POST
  /datasets/imports``): the frames it wrote, read from ``GET
  /datasets/imports/{id}/entries`` on ``--api`` (``--splits`` narrows to
  e.g. ``test``). Ground truth is the dataset's own label files at each
  entry's ``rel_path`` under ``--dataset``, so the evaluated frames are
  exactly the imported ones and a frame the import skipped or failed is
  never scored;
* ``--state-dir`` — the import state dir; reads ``ingested/<split>.jsonl``
  (carries each image's ``image_id``, so content duplicates ingested under
  another path still resolve);
* ``--image-list`` — a file of local image paths, one per line;
* otherwise every image of ``--splits`` in the dataset.

Paths are joined to the stored photos by ``image_id`` when known, else by the
server-side path (``--path-map LOCAL=SERVER`` if the dataset is mounted
elsewhere on the server; unnecessary when both see the same path).

    # Or, for a dataset imported through the API:
    python3 scripts/curation/eval_regions_vs_gt.py --dataset DS/data.yaml \\
        --import-id imp_20260101T000000_ab12cd34 --splits test --api http://localhost:4603

    # After: import_labeled_dataset.py --dataset DS --images-only --splits test \\
    #            --state-dir ./state/regions
    python3 scripts/curation/eval_regions_vs_gt.py --dataset DS/data.yaml \\
        --state-dir ./state/regions --splits test --wait-pending 1800 \\
        --out-dir ./state/regions/eval

Exit codes: 0 done; 1 bad input; 2 ``--wait-pending`` timed out with frames
still pending.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from scripts.curation._project_worker_utils import curation_api_prefix, scoped_url
from scripts.curation.ingest_upload import map_identifier, parse_path_map
from scripts.lib import api_auth
from src.config import RegionStatus
from src.config.project_context import current_project_id
from src.db.engine import run_with_engine
from src.db.session import async_session_factory
from src.services.curation.dataset_import.issues import IssueCollector
from src.services.curation.dataset_import.scan import FormatUndetectedError
from src.services.curation.dataset_import.yolo import discover_yolo, label_path_for
from src.services.curation.region_eval import DEFAULT_ACCEPTED_STATUSES, EvalResult, run_eval
from src.services.curation.region_eval_data import CohortImage, DbRegionSource
from src.services.curation.region_eval_geometry import parse_yolo_labels
from src.services.projects.script_binding import add_project_argument, bind_script_project


logger = logging.getLogger('eval_regions_vs_gt')


class DatasetError(RuntimeError):
    """The dataset layout or an entry of it cannot be used."""


def discover(dataset: Path) -> dict[str, list[Path]]:
    """``{split: [image paths]}`` of a YOLO dataset, read by the importer's own reader; a
    blocking scan issue (no names, a missing split directory) refuses the evaluation."""
    issues = IssueCollector()
    try:
        splits, _names = discover_yolo(dataset, issues)
    except FormatUndetectedError as exc:
        raise DatasetError(f'{dataset}: no data.yaml, or a names file with images/') from exc
    blocking = [i for i in issues.issues() if i.blocking]
    if blocking:
        raise DatasetError(f'{dataset}: ' + '; '.join(f'{i.code} ({i.message})' for i in blocking))
    return {split or 'all': images for split, images in splits.items()}


# =============================================================================
# Cohort
# =============================================================================


def read_gt(image: Path, class_ids: list[int] | None) -> list[tuple[float, float, float, float]]:
    try:
        text = label_path_for(image).read_text(encoding='utf-8')
    except FileNotFoundError:
        return []
    return parse_yolo_labels(text, class_ids)


def _entry(
    image: Path,
    split: str,
    *,
    path_map: tuple[str, str] | None,
    class_ids: list[int] | None,
    server_path: str | None = None,
    image_id: str | None = None,
) -> CohortImage:
    return CohortImage(
        key=str(image),
        server_path=server_path or map_identifier(image, path_map),
        gt=read_gt(image, class_ids),
        split=split,
        image_id=image_id or None,
    )


def _dedupe_cohort(cohort: list[CohortImage]) -> list[CohortImage]:
    """Drop repeat entries for the same image, keeping the first occurrence.

    A ``data.yaml`` that lists the same directory under two split keys
    (e.g. ``train:`` and ``val:`` both pointing at ``images/validation``)
    makes :func:`discover` return that image under both splits, so
    the naive per-split concatenation in :func:`build_cohort` would count
    it twice in ``[total]`` and score it twice. Identity is ``image_id``
    when the source (e.g. ``ingested/<split>.jsonl``) provided one, else
    the resolved image path -- both splits resolve to the exact same file
    in the duplicate-directory case, so the path alone already collapses
    them.
    """
    seen: set[str] = set()
    deduped: list[CohortImage] = []
    for entry in cohort:
        identity = entry.image_id or entry.key
        if identity in seen:
            continue
        seen.add(identity)
        deduped.append(entry)
    return deduped


IMPORT_ENTRY_PAGE_SIZE = 500


def fetch_import_entries(
    api: str,
    project: str,
    import_id: str,
    splits: list[str] | None,
    headers: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Every ledger entry of one import, paged, optionally limited to ``splits``."""
    import requests

    url = scoped_url(
        api.rstrip('/'), curation_api_prefix(), project, f'/datasets/imports/{import_id}/entries'
    )
    out: list[dict[str, Any]] = []
    split_filters: list[str | None] = list(splits) if splits else [None]
    for split in split_filters:
        params: dict[str, Any] = {'page_size': IMPORT_ENTRY_PAGE_SIZE}
        if split is not None:
            params['split'] = split
        while True:
            response = requests.get(url, params=params, headers=headers, timeout=60)
            if response.status_code != 200:
                raise DatasetError(f'GET {url} -> {response.status_code}: {response.text[:200]}')
            body = response.json()
            out.extend(body['items'])
            if body['next_cursor'] is None:
                break
            params = {**params, 'cursor': body['next_cursor']}
    return out


def cohort_from_import(
    entries: list[dict[str, Any]],
    dataset_root: Path,
    *,
    path_map: tuple[str, str] | None,
    class_ids: list[int] | None,
) -> list[CohortImage]:
    """Frames of an import: ground truth from the dataset's label file at each
    entry's ``rel_path``; the index join from the entry's own ``image_id`` /
    ``image_path`` (so a frame the import reused from another path still
    resolves). Entries without an ``image_id`` are skipped. An entry whose
    ``rel_path`` leaves ``dataset_root`` (``..``, an absolute path) is an error:
    the label file is read from disk."""
    root = dataset_root.resolve()
    cohort = []
    for e in entries:
        if not e.get('image_id'):
            continue
        image = (dataset_root / e['rel_path']).resolve()
        if not image.is_relative_to(root):
            raise DatasetError(f'entry rel_path {e["rel_path"]!r} is outside the dataset {root}')
        cohort.append(
            _entry(
                dataset_root / e['rel_path'],
                e.get('split') or '',
                path_map=path_map,
                class_ids=class_ids,
                server_path=e.get('image_path'),
                image_id=e['image_id'],
            )
        )
    return _dedupe_cohort(cohort)


def build_cohort(args: argparse.Namespace) -> list[CohortImage]:
    """Resolve the evaluated frames from an import / state dir / image list / dataset."""
    kw: dict[str, Any] = {'path_map': args.path_map, 'class_ids': args.gt_class or None}
    wanted = [s.strip() for s in args.splits.split(',')] if args.splits else None

    if getattr(args, 'import_id', None):
        entries = fetch_import_entries(
            args.api,
            args.project,
            args.import_id,
            wanted,
            api_auth.headers_for(args.api, args),
        )
        root = args.dataset if args.dataset.is_dir() else args.dataset.parent
        cohort = cohort_from_import(entries, root, **kw)
        if not cohort:
            raise DatasetError(f'import {args.import_id}: no written frames in the selected splits')
        return cohort

    if args.state_dir is not None:
        ingested = args.state_dir / 'ingested'
        files = sorted(ingested.glob('*.jsonl')) if ingested.is_dir() else []
        if wanted:
            files = [f for f in files if f.stem in wanted]
            missing = sorted(set(wanted) - {f.stem for f in files})
            if missing:
                raise DatasetError(f'no {ingested}/<split>.jsonl for splits {missing}')
        if not files:
            raise DatasetError(
                f'{ingested}: no ingested/<split>.jsonl lists (run the import first)'
            )
        cohort = []
        for f in files:
            for line in f.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    row = json.loads(line)
                    cohort.append(
                        _entry(
                            Path(row['image']),
                            f.stem,
                            server_path=row.get('server_path'),
                            image_id=row.get('image_id'),
                            **kw,
                        )
                    )
        return _dedupe_cohort(cohort)

    if args.image_list is not None:
        split = wanted[0] if wanted and len(wanted) == 1 else 'list'
        lines = args.image_list.read_text(encoding='utf-8').splitlines()
        cohort = [_entry(Path(ln.strip()), split, **kw) for ln in lines if ln.strip()]
        return _dedupe_cohort(cohort)

    found = discover(args.dataset)
    splits = wanted or list(found)
    missing = [s for s in splits if s not in found]
    if missing:
        raise DatasetError(f'splits not in dataset: {missing} (found: {sorted(found)})')
    cohort = [_entry(img, split, **kw) for split in splits for img in found[split]]
    return _dedupe_cohort(cohort)


# =============================================================================
# Output
# =============================================================================


def _fmt(v: Any) -> str:
    if v is None:
        return '-'
    if isinstance(v, float):
        return f'{v:.4f}'
    return f'{v:,}' if isinstance(v, int) else str(v)


def render(result: EvalResult, *, worst: int) -> str:
    s = result.summary
    rows = [('total', s['total'])] + [(f'split {k}', v) for k, v in s['splits'].items()]
    cols = [
        ('images', 'images'),
        ('not_ingested', 'not ingested'),
        ('pending_images', 'pending'),
        ('no_item_images', 'no items'),
        ('evaluated_images', 'evaluated'),
        ('evaluated_gt_boxes', 'GT boxes'),
        ('predictions', 'regions'),
        ('tp', 'TP'),
        ('false_positives', 'FP'),
        ('recall_at_0.5', 'R@0.5'),
        ('recall', f'R@{s["iou_threshold"]}'),
        ('precision', 'P'),
        ('f1', 'F1'),
        ('mean_iou_matched', 'mIoU'),
        ('evaluated_backgrounds', 'bg frames'),
        ('backgrounds_with_detection', 'bg w/ region'),
        ('background_fp_regions', 'bg FP regions'),
    ]
    out = [
        (
            f'accepted statuses: {", ".join(s["accepted_statuses"])}   '
            f'IoU threshold: {s["iou_threshold"]}   dedup IoU: {s["dedup_iou"]}'
        ),
        '',
    ]
    for label, m in rows:
        out.append(f'[{label}]')
        out.extend(f'  {title:<16}{_fmt(m.get(key)):>12}' for key, title in cols)
    out += ['', 'by detector (accepted regions):']
    for det, c in s['total']['by_detector'].items():
        out.append(
            f'  {det:<32} regions={c["predictions"]:>8,} tp={c["tp"]:>8,} fp={c["fp"]:>8,}'
            f' precision={_fmt(c["precision"])}'
        )
    out += ['', 'by region status (all items on cohort frames):']
    for status, c in s['by_status'].items():
        out.append(f'  {status:<24} items={c["items"]:>8,} with_box={c["with_box"]:>8,}')
    out += ['', f'miss reasons: {json.dumps(s["miss_reasons"])}']
    if s['missed_but_boxed_by_status']:
        out.append(
            'missed GT boxes covered by a non-accepted region: '
            + json.dumps(s['missed_but_boxed_by_status'])
        )
    if worst and result.misses:
        out += ['', f'worst {min(worst, len(result.misses))} misses:']
        for m in result.misses[:worst]:
            box = ', '.join(f'{v:.3f}' for v in m['gt_box'])
            out.append(f'  iou={m["best_iou"]:.3f} {m["reason"]:<28} [{box}] {m["image"]}')
    if s.get('wait_timed_out'):
        out += ['', 'WARNING: --wait-pending timed out; pending frames are excluded above.']
    return '\n'.join(out)


def write_outputs(result: EvalResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'summary.json').write_text(json.dumps(result.summary, indent=2), encoding='utf-8')
    for name, rows in (('misses', result.misses), ('false_positives', result.false_positives)):
        (out_dir / f'{name}.jsonl').write_text(
            ''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8'
        )


# =============================================================================
# CLI
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        '--dataset',
        required=True,
        type=Path,
        help=(
            'data.yaml, or a dataset root that holds one or a names file (classes.txt, obj.names, '
            'names.txt) beside images/; read by the importer, so a root with neither is refused. '
            '--splits names the importer split keys: a data.yaml `valid:` is `val`, a dataset with '
            'no split keys is `all`'
        ),
    )
    p.add_argument('--splits', default=None, help='Comma-separated subset (default: all)')
    p.add_argument(
        '--import-id',
        default=None,
        help='Cohort = the frames of this dataset import (GET /datasets/imports/{id}/entries)',
    )
    p.add_argument(
        '--api',
        default=os.environ.get('OP_API', 'http://localhost:4603'),
        help='API base URL for --import-id (default: $OP_API, else http://localhost:4603)',
    )
    api_auth.add_api_key_argument(p)
    p.add_argument('--state-dir', type=Path, default=None, help='Import state dir (cohort)')
    p.add_argument('--image-list', type=Path, default=None, help='File of local image paths')
    p.add_argument(
        '--path-map',
        type=parse_path_map,
        default=None,
        metavar='LOCAL=SERVER',
        help='Rewrite the local dataset prefix to the path the server indexed',
    )
    p.add_argument(
        '--gt-class',
        type=int,
        action='append',
        default=[],
        help='Ground-truth class id(s) to score (repeatable; default: every row)',
    )
    p.add_argument(
        '--accept-status',
        action='append',
        default=[],
        choices=[s.value for s in RegionStatus],
        help='Region status counted as a detection (repeatable; default: '
        f'{", ".join(DEFAULT_ACCEPTED_STATUSES)})',
    )
    p.add_argument('--iou', type=float, default=0.5, help='Match IoU threshold (default 0.5)')
    p.add_argument(
        '--dedup-iou',
        type=float,
        default=0.7,
        help='Merge accepted regions on one frame overlapping at >= this IoU (0 = off)',
    )
    p.add_argument(
        '--wait-pending',
        type=float,
        default=0.0,
        metavar='SECONDS',
        help='Poll until no cohort frame is pending (or this many seconds pass)',
    )
    p.add_argument('--poll-interval', type=float, default=30.0, metavar='SECONDS')
    p.add_argument('--out-dir', type=Path, default=Path('region_eval'))
    p.add_argument('--worst', type=int, default=20, help='Misses to print (all go to JSONL)')
    add_project_argument(p)
    return p


async def _async_main(args: argparse.Namespace, cohort: list[CohortImage]) -> int:
    def _progress(result: EvalResult, remaining: float) -> None:
        t = result.summary['total']
        logger.info(
            'pending frames=%d evaluated=%d recall=%s (%.0fs left)',
            t['pending_images'],
            t['evaluated_images'],
            t['recall'],
            max(0.0, remaining),
        )

    async with async_session_factory()() as session:
        result = await run_eval(
            DbRegionSource(session, current_project_id()),
            cohort,
            accepted=args.accept_status or DEFAULT_ACCEPTED_STATUSES,
            iou_threshold=args.iou,
            dedup_iou=args.dedup_iou,
            wait_pending_s=args.wait_pending,
            poll_interval_s=args.poll_interval,
            on_poll=_progress if args.wait_pending > 0 else None,
        )
    write_outputs(result, args.out_dir)
    print(render(result, worst=args.worst))
    print(f'\nwritten: {args.out_dir}/summary.json, misses.jsonl, false_positives.jsonl')
    return 2 if result.summary.get('wait_timed_out') else 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = build_parser().parse_args(argv)
    bind_script_project(args.project)
    if not 0.0 < args.iou <= 1.0 or not 0.0 <= args.dedup_iou <= 1.0:
        logger.error('--iou must be in (0, 1] and --dedup-iou in [0, 1]')
        return 1
    try:
        cohort = build_cohort(args)
    except (DatasetError, OSError, json.JSONDecodeError, KeyError) as exc:
        logger.error('%s', exc)
        return 1
    if not cohort:
        logger.error('empty cohort')
        return 1
    pos = sum(1 for c in cohort if c.positive)
    logger.info('cohort: %d frames (%d with GT regions, %d background)', len(cohort), pos,
                len(cohort) - pos)  # fmt: skip
    return asyncio.run(run_with_engine(_async_main(args, cohort), 'op-eval-regions-vs-gt'))


if __name__ == '__main__':
    sys.exit(main())
