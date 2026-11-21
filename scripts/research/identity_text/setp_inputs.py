"""Inputs and the two-model reference of the set P half of run R7.

    python -I setp_inputs.py select <out> --set-p-manifest M --bursts B --setp-root R --bursts-root R2 \\
        [--n-bursts 120] [--window 6]
    python -I setp_inputs.py sheets <out> <sheets_dir> --public-check <openalpr_root> [--public-n 200] [--min-height 8]
    python -I setp_inputs.py reference <out> --a <folder> --b <folder>

``select`` writes ``<out>/inputs.private.jsonl`` (one row per photo: ``photo`` an opaque id, ``part`` ``reader``
or ``vote``, ``burst`` an opaque id or null, ``container_path`` under ``/setp/`` or ``/bursts/``). ``sheets``
mixes the set P crops (at least ``--min-height`` px high) and the public-check crops into shuffled contact
sheets for two blind transcription passes and writes ``sheet_NNNN.png`` and ``TRANSCRIBE.md`` (nothing else)
into ``<sheets_dir>``; the private key goes to ``<out>/sheet_key.private.json``. ``reference`` keeps a box only
when both passes say legible and give the same ``text_norm``; nothing is settled by hand. Every output lies
under ``artifacts_local/research/R7``; only counts are printed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.identity_text import product, read_plates, score


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SETP_MOUNT = '/setp/'
BURSTS_MOUNT = '/bursts/'
DEFAULT_BURSTS = 120
DEFAULT_WINDOW = 6
TILE_HEIGHT = 96
TILE_MAX_WIDTH = 400
COLUMNS, ROWS = 3, 4
PER_SHEET = COLUMNS * ROWS
CELL_W, CELL_H = TILE_MAX_WIDTH + 20, TILE_HEIGHT + 48
STATUSES = ('agreed', 'disagreed', 'illegible', 'missing')

INSTRUCTION = """\
# Transcribe the plate tiles (run R7)

Each sheet picture holds up to 12 tiles in a grid of 3 columns and 4 rows. Every tile is a small picture of a
vehicle registration plate with a large tile number above it (1 to 12). For every numbered tile of the sheets
you were given, write one JSON line to your output file:

    {"sheet": <sheet number>, "tile": <tile number>, "text": "<the plate characters>", "legible": true}

The sheet number is the number in the sheet's file name (`sheet_0007.png` is sheet 7).

Rules:
- Copy the characters exactly as printed: letters A to Z and digits 0 to 9 only. Leave out spaces, dashes,
  dots, stickers, state or country names and any other small print. Use capital letters.
- Two-line plates: the top line first, then the bottom line, joined without a space.
- Do not guess. If a character cannot be read, or the tile holds no plate, write
  `{"sheet": <sheet number>, "tile": <tile number>, "text": "", "legible": false}`.
- Work each tile on its own. Do not look at another transcription, a model reading or a file name.
- Skip a grid cell that holds no number and no picture.
- One output line per numbered tile, sheets in number order and tiles in number order, nothing else in the file.
"""


# ---- select -----------------------------------------------------------------------------------------


def burst_path(source_rel: str) -> str:
    """A set P photo's path inside the burst list: its source path without the first folder."""
    return source_rel.split('/', 1)[1]


def burst_window(group: Sequence[str], first_index: int, window: int = DEFAULT_WINDOW) -> list[str]:
    """``window`` consecutive photos starting at ``first_index``, shifted back to stay inside the burst;
    a burst of ``window`` photos or fewer is taken whole."""
    if len(group) <= window:
        return list(group)
    start = min(first_index, len(group) - window)
    return list(group[start : start + window])


def build_inputs(
    files: Sequence[Mapping[str, Any]],
    groups: Sequence[Sequence[str]],
    n_bursts: int,
    window: int,
    seed: int,
) -> list[dict[str, Any]]:
    """The reader rows (every set P photo) and the vote rows (the windows of ``n_bursts`` sampled bursts that
    hold a set P photo; the window starts at the burst's first set P photo)."""
    where: dict[str, tuple[int, int]] = {}
    for gi, group in enumerate(groups):
        for pi, path in enumerate(group):
            where[path] = (gi, pi)
    first_in: dict[int, int] = {}
    for f in files:
        hit = where.get(burst_path(f['source_rel']))
        if hit is not None:
            first_in[hit[0]] = min(first_in.get(hit[0], hit[1]), hit[1])
    if len(first_in) < n_bursts:
        raise ValueError(f'{len(first_in)} eligible bursts, {n_bursts} asked: refused')
    picked = sorted(random.Random(seed).sample(sorted(first_in), n_bursts))
    rows: list[dict[str, Any]] = [
        {'part': 'reader', 'burst': None, 'container_path': f'{SETP_MOUNT}{f["name"]}'}
        for f in files
    ]
    for bi, gi in enumerate(picked):
        rows.extend(
            {'part': 'vote', 'burst': f'bu{bi:03d}', 'container_path': f'{BURSTS_MOUNT}{path}'}
            for path in burst_window(groups[gi], first_in[gi], window)
        )
    return [{'photo': f'ph{i:05d}', **row} for i, row in enumerate(rows)]


def run_select(args: argparse.Namespace) -> None:
    files = json.loads(Path(args.set_p_manifest).read_text())['files']
    groups = json.loads(Path(args.bursts).read_text())['groups']
    rows = build_inputs(files, groups, args.n_bursts, args.window, score.SEED)
    roots = {SETP_MOUNT: Path(args.setp_root), BURSTS_MOUNT: Path(args.bursts_root)}
    for row in rows:
        mount = SETP_MOUNT if row['container_path'].startswith(SETP_MOUNT) else BURSTS_MOUNT
        if not (roots[mount] / row['container_path'].removeprefix(mount)).is_file():
            raise FileNotFoundError('an input photo is missing: refused')
    out = score.ensure_output_path(Path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'inputs.private.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    parts = Counter(r['part'] for r in rows)
    suffixes = Counter(Path(r['container_path']).suffix.lower() for r in rows)
    print(
        f'photos {len(rows)}, reader {parts["reader"]}, vote {parts["vote"]} in '
        f'{len({r["burst"] for r in rows if r["burst"]})} bursts, suffixes {dict(suffixes)}'
    )


# ---- sheets -----------------------------------------------------------------------------------------


def _tile(crop: np.ndarray) -> np.ndarray:
    h, w = crop.shape[:2]
    scale = min(TILE_HEIGHT / h, TILE_MAX_WIDTH / w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(crop, size, interpolation=interp)


def _draw_sheet(tiles: Sequence[np.ndarray]) -> np.ndarray:
    sheet = np.full((ROWS * CELL_H, COLUMNS * CELL_W, 3), 255, np.uint8)
    for slot, tile in enumerate(tiles):
        x0, y0 = (slot % COLUMNS) * CELL_W, (slot // COLUMNS) * CELL_H
        cv2.rectangle(sheet, (x0, y0), (x0 + CELL_W - 1, y0 + CELL_H - 1), (200, 200, 200), 1)
        cv2.putText(
            sheet, str(slot + 1), (x0 + 8, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3
        )
        h, w = tile.shape[:2]
        sheet[y0 + 44 : y0 + 44 + h, x0 + 10 : x0 + 10 + w] = tile
    return sheet


def build_sheets(
    entries: Sequence[tuple[str, str, np.ndarray]], sheets_dir: Path, seed: int
) -> list[dict[str, Any]]:
    """Shuffle ``(kind, id, crop)`` entries with the seed and write the sheets and the instruction; returns
    the private key rows (``sheet``, ``tile``, ``kind``, ``id``). The sheets folder holds no id."""
    order = sorted(entries, key=lambda e: (e[0], e[1]))
    random.Random(seed).shuffle(order)
    sheets_dir.mkdir(parents=True, exist_ok=True)
    key: list[dict[str, Any]] = []
    for s, start in enumerate(range(0, len(order), PER_SHEET), start=1):
        chunk = order[start : start + PER_SHEET]
        cv2.imwrite(
            str(sheets_dir / f'sheet_{s:04d}.png'), _draw_sheet([_tile(c) for _, _, c in chunk])
        )
        key.extend(
            {'sheet': s, 'tile': t, 'kind': kind, 'id': ident}
            for t, (kind, ident, _) in enumerate(chunk, start=1)
        )
    (sheets_dir / 'TRANSCRIBE.md').write_text(INSTRUCTION)
    return key


def run_sheets(args: argparse.Namespace) -> None:
    out = score.ensure_output_path(Path(args.out))
    sheets_dir = score.ensure_output_path(Path(args.sheets_dir))
    boxes = [json.loads(line) for line in (out / 'boxes.jsonl').read_text().splitlines()]
    big = [b for b in boxes if b['crop_h'] >= args.min_height]
    entries: list[tuple[str, str, np.ndarray]] = []
    for b in big:
        crop = cv2.imread(str(out / 'crops' / f'{b["ref"]}.jpg'))
        if crop is None:
            raise ValueError('unreadable crop: refused')
        entries.append(('setp', b['ref'], crop))
    entries.extend(
        ('pub', it.id, it.crop)
        for it in read_plates.load_openalpr(Path(args.public_check), args.public_n)
    )
    key = build_sheets(entries, sheets_dir, score.SEED)
    (out / 'sheet_key.private.json').write_text(json.dumps(key))
    print(
        f'sheets {key[-1]["sheet"]}, set P tiles {len(big)}, public tiles {args.public_n}, '
        f'too small {len(boxes) - len(big)}'
    )


# ---- reference --------------------------------------------------------------------------------------


def _index_pass(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[int, int], Mapping[str, Any] | None]:
    """Lines by (sheet, tile); a tile written twice or a line without its fields is ambiguous (``None``)."""
    out: dict[tuple[int, int], Mapping[str, Any] | None] = {}
    for row in rows:
        if not {'sheet', 'tile', 'text', 'legible'} <= row.keys():
            continue
        k = (int(row['sheet']), int(row['tile']))
        out[k] = None if k in out else row
    return out


def two_pass_reference(
    key: Sequence[Mapping[str, Any]],
    a_rows: Sequence[Mapping[str, Any]],
    b_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Per entry: ``agreed`` (both legible, equal non-empty ``text_norm``; ``text`` holds it), else
    ``missing`` (a line absent or ambiguous in either pass), ``illegible`` (either pass), or ``disagreed``.
    The text of an excluded entry is empty: nothing is settled."""
    ia, ib = _index_pass(a_rows), _index_pass(b_rows)
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in key:
        slot = (entry['sheet'], entry['tile'])
        a, b = ia.get(slot), ib.get(slot)
        item: dict[str, Any] = {'status': 'missing', 'text': ''}
        if a is not None and b is not None:
            ta, tb = product.normalize(str(a['text'])), product.normalize(str(b['text']))
            item.update(
                a_text=ta, a_legible=bool(a['legible']), b_text=tb, b_legible=bool(b['legible'])
            )
            if not (a['legible'] and b['legible'] and ta and tb):
                item['status'] = 'illegible'
            elif ta != tb:
                item['status'] = 'disagreed'
            else:
                item.update(status='agreed', text=ta)
        result[(entry['kind'], entry['id'])] = item
    return result


def count_statuses(
    result: Mapping[tuple[str, str], Mapping[str, Any]], kind: str | None = None
) -> dict[str, int]:
    counts = Counter(v['status'] for k, v in result.items() if kind is None or k[0] == kind)
    return {s: counts.get(s, 0) for s in STATUSES}


def public_check_counts(
    result: Mapping[tuple[str, str], Mapping[str, Any]], human: Mapping[str, str]
) -> dict[str, int]:
    """Public crops sent, kept by the reference, and kept with the human text."""
    pub = {k[1]: v for k, v in result.items() if k[0] == 'pub'}
    kept = {i: v for i, v in pub.items() if v['status'] == 'agreed'}
    return {
        'n_public': len(pub),
        'n_kept': len(kept),
        'n_exact': sum(1 for i, v in kept.items() if v['text'] == human[i]),
    }


def _load_pass(folder: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for f in sorted(folder.glob('chunk_*.jsonl'))
        for line in f.read_text().splitlines()
        if line.strip()
    ]


def run_reference(args: argparse.Namespace) -> None:
    out = score.ensure_output_path(Path(args.out))
    key = json.loads((out / 'sheet_key.private.json').read_text())
    result = two_pass_reference(key, _load_pass(Path(args.a)), _load_pass(Path(args.b)))
    (out / 'reference.jsonl').write_text(
        ''.join(
            json.dumps({'ref': k[1], 'text': v['text'], 'legible': True}) + '\n'
            for k, v in sorted(result.items())
            if k[0] == 'setp' and v['status'] == 'agreed'
        )
    )
    (out / 'public_check.jsonl').write_text(
        ''.join(
            json.dumps({'id': k[1], **v}) + '\n' for k, v in sorted(result.items()) if k[0] == 'pub'
        )
    )
    sent = {k[1] for k in result if k[0] == 'setp'}
    boxes = [json.loads(line) for line in (out / 'boxes.jsonl').read_text().splitlines()]
    print(
        f'set P {count_statuses(result, "setp")}, too small {sum(1 for b in boxes if b["ref"] not in sent)}; '
        f'public {count_statuses(result, "pub")}'
    )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    sel = sub.add_parser('select')
    sel.add_argument('out')
    sel.add_argument('--set-p-manifest', required=True)
    sel.add_argument('--bursts', required=True)
    sel.add_argument('--n-bursts', type=int, default=DEFAULT_BURSTS)
    sel.add_argument('--window', type=int, default=DEFAULT_WINDOW)
    sel.add_argument('--setp-root', required=True, help='the folder mounted as /setp')
    sel.add_argument('--bursts-root', required=True, help='the folder mounted as /bursts')
    sel.set_defaults(run=run_select)
    sh = sub.add_parser('sheets')
    sh.add_argument('out')
    sh.add_argument('sheets_dir')
    sh.add_argument('--public-check', required=True)
    sh.add_argument('--public-n', type=int, default=200)
    sh.add_argument('--min-height', type=int, default=8)
    sh.set_defaults(run=run_sheets)
    ref = sub.add_parser('reference')
    ref.add_argument('out')
    ref.add_argument('--a', required=True)
    ref.add_argument('--b', required=True)
    ref.set_defaults(run=run_reference)
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
