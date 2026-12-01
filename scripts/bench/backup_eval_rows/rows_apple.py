"""Row ``apple``: the Apple import script run twice over a public sample of 300 photos (lane EK11)."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_api import ingest, refuse
from scripts.bench._eval_rows_intake import field_matches
from scripts.bench._eval_run_ch9 import score
from scripts.bench._eval_sets_ch9 import DEFAULT_SEED, WorkTree
from scripts.bench._eval_wire_ch9 import photo_detail
from scripts.bench.backup_eval_rows.apple_sample import MAC_FOLDER, make_apple_sample
from scripts.bench.backup_eval_rows.bars import APPLE_PHOTOS, bars_for


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench.backup_eval_rows.context import Ctx

SCRIPT_MODULE = 'scripts.library.import_apple'  # lane L-IA: --icloud <folder of parts>, --osxphotos <folder>, --api-base, --project
SCRIPT_SECONDS = 1800.0
SOURCE = 'backup-eval-apple'


def public_photos(root: Path | None) -> list[Path]:
    if root is None or not root.is_dir():
        refuse(
            'the apple row needs --apple-data-root (a folder of public JPEGs, such as COCO val2017)'
        )
    photos = sorted(root.glob('*.jpg'))[:APPLE_PHOTOS]
    if len(photos) < APPLE_PHOTOS:
        refuse(
            f'the apple row needs {APPLE_PHOTOS} public photos under {root}, found {len(photos)}'
        )
    return photos


def run_import(ctx: Ctx, sample: Path, mac: Path) -> None:
    out = ctx.stack.run(
        [sys.executable, '-m', SCRIPT_MODULE, '--project', ctx.op_project, '--icloud', str(sample),
         '--osxphotos', str(mac), '--api-base', ctx.base_url],
        SCRIPT_SECONDS,
    )  # fmt: skip
    if out.returncode != 0:
        raise RuntimeError(f'{SCRIPT_MODULE} exited {out.returncode}: {out.stderr.strip()[:500]}')


def row_apple(ctx: Ctx) -> list[dict[str, Any]]:
    """Capture times, albums, favourites and descriptions match the sample's truth; a second run writes nothing."""
    bars = bars_for('apple')
    tree = WorkTree(ctx.work)
    photos = public_photos(ctx.options.apple_data_root)
    truth = make_apple_sample(tree, photos, DEFAULT_SEED)
    root = ctx.options.extra.get('ingest_root') or str(ctx.work)
    # the photos first by path (one stored copy each); the script's own upload then meets duplicates
    for p in photos:
        tree.copy(p, 'apple_photos', p.name)
    entries = [{'file': p.name} for p in photos]
    failed = ingest(ctx.papi, entries, f'{root}/apple_photos', SOURCE)
    if failed:
        refuse(f'{len(failed)} photos of the apple sample did not ingest: {failed[0]}')
    ids = {e['file'].rsplit('.', 1)[0]: e['image_id'] for e in entries}
    sample, mac = ctx.work / 'apple', ctx.work / MAC_FOLDER
    run_import(ctx, sample, mac)
    hits = field_matches(truth, ids, ctx.papi)
    first = {i: photo_detail(ctx.papi, i) for i in ids.values()}
    run_import(ctx, sample, mac)
    changed = sum(photo_detail(ctx.papi, i) != d for i, d in first.items())
    n = len(truth)
    return [
        score(bars, 'apple_capture_times_match', hits['times'], n),
        score(bars, 'apple_albums_match', hits['albums'], n),
        score(bars, 'apple_favourites_match', hits['favourites'], n),
        score(bars, 'apple_descriptions_match', hits['descriptions'], n),
        score(bars, 'apple_second_run_writes', changed, n),
    ]
