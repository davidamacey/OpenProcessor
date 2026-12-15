"""Run R5: draw the judge groups from the private burst list, build the judge sheets, read the verdicts.

    judge_groups.py draw    --list L.json --tree TREE --out DIR [--n 300] [--seed 20261120]
    judge_groups.py collect --out DIR

``draw`` cuts every group to its first 6 consecutive photos, drops byte-identical copies (a group
keeps at least 3 distinct photos), draws groups with a fixed seed and
writes, for each, two contact sheets with the photos in different random orders (the existing
sheet builder of ``src/services/labeling/contact_sheet.py`` and the call budget of the visual
judge's run loop). A judge that can view image files reads ``DIR/pending/<sheet_id>.png`` and
``<sheet_id>.prompt.txt`` and writes ``DIR/verdicts/<sheet_id>.json`` holding ``{"best_cell": n}``
(the sheet-file exchange of ``scripts/research/visual_judge.py``). ``collect`` maps each cell back
to its photo, keeps the groups where both passes name the same photo and writes
``DIR/truth.private.json``. Everything under DIR names private photos and stays private.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.judge_protocol import estimate_tokens
from scripts.research.judge_run import Budget
from src.services.labeling import contact_sheet as cs


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

MAX_GROUP = 6
MIN_GROUP = 3
GRID = (3, 2)
THUMB_PX = 480
SHEET_KIND = 'photo_series'
SIDE = 960
PASSES = ('a', 'b')
MAX_TOKENS_PER_SHEET = 4000

PROMPT = (
    'This image is a contact sheet of {n} numbered photos of one scene taken within a few seconds, '
    'in random order. Name the one best shot a person would keep from this series: in focus where '
    'it matters, well exposed, a good moment, and where people are in it, eyes open and a pleasing '
    'expression. Judge only what is visible. Reply with only this JSON object and nothing else: '
    '{{"best_cell": <the number of one cell from 1 to {n}>}}'
)


def cut_group(group: Sequence[str], size: int = MAX_GROUP) -> list[str]:
    """The first ``size`` consecutive photos of a group."""
    return list(group[:size])


def draw_ids(n_groups: int, seed: int) -> list[int]:
    """The order in which groups are tried; the same seed gives the same order."""
    ids = list(range(n_groups))
    random.Random(seed).shuffle(ids)
    return ids


def distinct(images: Sequence[bytes]) -> list[int]:
    """Positions of the first copy of each distinct picture; a byte-identical copy is dropped."""
    seen: set[str] = set()
    keep = []
    for i, data in enumerate(images):
        digest = hashlib.sha256(data).hexdigest()
        if digest not in seen:
            seen.add(digest)
            keep.append(i)
    return keep


def group_id(index: int) -> str:
    return f'g{index:05d}'


def _jpeg(path: Path) -> bytes:
    with Image.open(path) as img:
        img.draft('RGB', (SIDE * 2, SIDE * 2))
        rgb = ImageOps.exif_transpose(img).convert('RGB')
    rgb.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, 'JPEG', quality=92)
    return buf.getvalue()


def _members(images: Sequence[bytes]) -> list[cs.SheetMember]:
    return [cs.SheetMember(item_id=f'{k:02d}', image=data) for k, data in enumerate(images)]


def build_pair(gid: str, images: Sequence[bytes], seed: int) -> list[cs.Sheet]:
    """The two sheets of a group; the second order differs from the first."""
    members = _members(images)
    first = cs.build_cluster_sheet(
        members,
        sheet_id=f'{gid}a',
        seed=seed,
        kind=SHEET_KIND,
        grid=GRID,
        thumb_px=THUMB_PX,
        selection_id=gid,
        order_variant=0,
    )
    order = [c['item_id'] for c in first.manifest['cells']]
    for variant in range(1, 64):
        second = cs.build_cluster_sheet(
            members,
            sheet_id=f'{gid}b',
            seed=seed,
            kind=SHEET_KIND,
            grid=GRID,
            thumb_px=THUMB_PX,
            selection_id=gid,
            order_variant=variant,
        )
        if [c['item_id'] for c in second.manifest['cells']] != order:
            return [first, second]
    raise ValueError(f'{gid}: no second order differs from the first')


def parse_best_cell(text: str, n_cells: int) -> int | None:
    """The cell number of a verdict, or None when the reply is not the asked JSON."""
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if not m:
        return None
    try:
        value = json.loads(m.group(0)).get('best_cell')
    except (json.JSONDecodeError, AttributeError):
        return None
    return value if isinstance(value, int) and 1 <= value <= n_cells else None


def agreed_truth(
    manifests: Mapping[str, Mapping[str, Any]], verdicts: Mapping[str, str | None]
) -> tuple[dict[str, int], dict[str, int]]:
    """``(truth, counts)``: ``truth[gid]`` is the index in the group of the photo both passes name."""
    counts = {'groups': 0, 'answered_both': 0, 'agreed': 0}
    truth: dict[str, int] = {}
    gids = sorted({sid[:-1] for sid in manifests})
    for gid in gids:
        counts['groups'] += 1
        picks = []
        for letter in PASSES:
            manifest = manifests.get(f'{gid}{letter}')
            text = verdicts.get(f'{gid}{letter}')
            cell = parse_best_cell(text, len(manifest['cells'])) if manifest and text else None
            picks.append(int(cs.cell_to_item(manifest, cell)[0]) if cell and manifest else None)
        first, second = picks
        if first is None or second is None:
            continue
        counts['answered_both'] += 1
        if first == second:
            counts['agreed'] += 1
            truth[gid] = first
    return truth, counts


def draw(args: argparse.Namespace) -> int:
    groups = json.loads(Path(args.list).read_text())['groups']
    tree, out = Path(args.tree), Path(args.out)
    budget = Budget(
        out / 'budget.json',
        max_calls=len(PASSES) * args.n,
        max_input_tokens=len(PASSES) * args.n * MAX_TOKENS_PER_SHEET,
    )
    chosen: dict[str, list[str]] = {}
    for index in draw_ids(len(groups), args.seed):
        if len(chosen) == args.n:
            break
        members = cut_group(groups[index])
        try:
            images = [_jpeg(tree / rel) for rel in members]
            keep = distinct(images)
            if len(keep) < MIN_GROUP:
                continue
            members = [members[i] for i in keep]
            images = [images[i] for i in keep]
            sheets = build_pair(group_id(index), images, args.seed)
        except (OSError, ValueError):
            continue
        for sheet in sheets:
            budget.reserve(sheet.sheet_id, estimate_tokens(sheet.png))
            _write_pending(out, sheet)
        chosen[group_id(index)] = members
    (out / 'groups.private.json').write_text(json.dumps(chosen, sort_keys=True))
    (out / 'verdicts').mkdir(parents=True, exist_ok=True)
    sys.stdout.write(json.dumps({'groups': len(chosen), 'sheets': 2 * len(chosen)}) + '\n')
    return 0 if len(chosen) == args.n else 1


def _write_pending(out: Path, sheet: cs.Sheet) -> None:
    (out / 'pending').mkdir(parents=True, exist_ok=True)
    (out / 'manifests').mkdir(exist_ok=True)
    (out / 'pending' / f'{sheet.sheet_id}.png').write_bytes(sheet.png)
    n = len(sheet.manifest['cells'])
    (out / 'pending' / f'{sheet.sheet_id}.prompt.txt').write_text(PROMPT.format(n=n) + '\n')
    (out / 'manifests' / f'{sheet.sheet_id}.json').write_text(
        json.dumps(sheet.manifest, sort_keys=True)
    )


def collect(args: argparse.Namespace) -> int:
    out = Path(args.out)
    manifests = {
        p.stem: json.loads(p.read_text()) for p in sorted((out / 'manifests').glob('*.json'))
    }
    verdicts = {p.stem: p.read_text() for p in sorted((out / 'verdicts').glob('*.json'))}
    truth, counts = agreed_truth(manifests, verdicts)
    (out / 'truth.private.json').write_text(json.dumps(truth, sort_keys=True))
    sys.stdout.write(json.dumps(counts) + '\n')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('draw')
    d.add_argument('--list', type=Path, required=True)
    d.add_argument('--tree', type=Path, required=True)
    d.add_argument('--out', type=Path, required=True)
    d.add_argument('--n', type=int, default=300)
    d.add_argument('--seed', type=int, default=20261120)
    c = sub.add_parser('collect')
    c.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    return draw(args) if args.cmd == 'draw' else collect(args)


if __name__ == '__main__':
    raise SystemExit(main())
