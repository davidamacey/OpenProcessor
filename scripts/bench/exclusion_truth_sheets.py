#!/usr/bin/env python3
"""Labelling helper of the exclusion evaluation: contact sheets for a visual checker, and the validator.

    # write the sheets and the answer template for a prepared --work folder
    python -I scripts/bench/exclusion_truth_sheets.py sheets --work <dir> --set commons=<commons_faces.npz> \
        --images <commons dir> --references <identity_references.json> \
        --out <sheets dir> [--per-sheet 20] [--kept-from <dir>/hidden_kept.txt]

    # check a filled template against the manifest; with --out also write the truth file the scoring reads
    python -I scripts/bench/exclusion_truth_sheets.py validate --work <dir> --set commons=<commons_faces.npz> \
        --filled <sheets dir>/template.jsonl --out <dir>/truth.jsonl

``sheets`` writes, per excluded identity, ``NN_<name>_ref.jpg`` (its verified reference face, to know the person)
and ``NN_<name>_p<k>.jpg`` (its photos in a numbered grid, every detected face drawn with its own number), one
``excluded_refs.jpg`` (the reference face of each excluded identity, for judging kept photos) and
``template.jsonl``: one line per photo of the manifest. For a photo of an excluded identity the checker sets
``status`` to ``face`` (and ``pick`` to the number of the drawn face that is the identity), ``present_no_face``
or ``absent``. A photo of a kept identity is on a sheet only when ``--kept-from`` lists it (the photos a rule
hid, ``hidden_kept.txt`` of a scoring run): the checker sets ``excluded_present`` to the names of the excluded
identities that appear in it, ``[]`` for none; the lines of the photos left out stay ``null`` (not judged).
The faces on the reference sheets are cropped from the curated references only (``identity_references.py``):
the work folder must be stamped by ``library_eval_exclusion.py --prepare --references`` (or
``identity_references_review.py apply``) from the same file as ``--references``. An identity with no verified
reference, or one marked not shown, gets no sheet and no reference: it is not excluded, its photos are
kept ones with nothing to judge, and its name and reason are printed (``identities_refused``) and written to
``refused_identities.json``. The truth schema is in ``exclusion_truth.py``; the validator resolves each ``pick`` to its box and detector
score from the stored extraction the manifest was made from (``--set``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import exclusion_truth as et, identity_references as refs
from scripts.bench._eval_api import refuse
from scripts.bench.library_eval_exclusion import verified_photos
from scripts.bench.library_eval_people import parse_set


CELL = 320  # px of one photo cell
COLUMNS = 5
PER_SHEET = 20
REF_TILE = 180
STRIP_FACES = 3  # reference faces under a suspect's cell
STRIP_HEIGHT = 120
STRIP_LABEL = 20
REF_NEIGHBOURS = 5
REF_MIN_SCORE = 0.7  # the person gate's detector score: a reference face must be a good one
KEPT_REF_COLUMNS = 8
PALETTE = (
    (230, 25, 75),
    (0, 130, 200),
    (60, 180, 75),
    (245, 130, 48),
    (145, 30, 180),
    (0, 128, 128),
)
REF_PAD = 0.25  # the share of a face box added around a reference crop
MATCH_TOLERANCE = 1e-4
PROBLEMS_SHOWN = 20
REFUSED_FILE = 'refused_identities.json'


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def slug(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_') or 'identity'


def photo_rows(path: Path, photos: list[dict[str, Any]]) -> dict[str, list[int]]:
    """The rows of the stored extraction's detected faces, per manifest photo.

    A manifest photo is its extraction image by the Commons ``path`` it records, and the identity must be the
    same; a manifest from another extraction (an unknown path or another identity) is refused."""
    z = np.load(path)
    files = [str(f) for f in z['files']]
    identity_of = {f: str(who) for f, who in zip(files, z['identity'], strict=True)}
    rows_of: dict[str, list[int]] = {f: [] for f in files}
    for row, image in enumerate(z['face_img']):
        rows_of[files[int(image)]].append(row)
    out: dict[str, list[int]] = {}
    for p in photos:
        source = p.get('path')
        if source not in rows_of or identity_of[source] != p['identity']:
            raise SystemExit('the manifest does not match the stored extraction (--set)')
        out[p['file']] = rows_of[source]
    return out


def candidate_faces(
    path: Path, photos: list[dict[str, Any]], rows: dict[str, list[int]] | None = None
) -> et.Candidates:
    """Every detected face of each manifest photo (box, detector score), from the stored extraction.

    ``rows`` is ``photo_rows`` when the caller already has it (reading the extraction is slow)."""
    z = np.load(path)
    box, score = z['box'], z['score']
    return {
        f: [(tuple(float(v) for v in box[r]), float(score[r])) for r in found]  # type: ignore[misc]
        for f, found in (rows or photo_rows(path, photos)).items()
    }


def faces_by_file(path: Path) -> dict[str, list[tuple[et.Box, float]]]:
    """Every detected face (box, detector score) of each image of a stored extraction, by its ``file``."""
    z = np.load(path)
    box, score = z['box'], z['score']
    found: dict[str, list[tuple[et.Box, float]]] = {str(f): [] for f in z['files']}
    for row, image in enumerate(z['face_img']):
        found[str(z['files'][int(image)])].append(
            (tuple(float(v) for v in box[row]), float(score[row]))  # type: ignore[arg-type]
        )
    return found


def _load(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.draft('RGB', (CELL * 2, CELL * 2))
        return ImageOps.exif_transpose(image).convert('RGB')


def photo_cell(path: Path, number: int, faces: list[tuple[et.Box, float]]) -> Image.Image:
    """One photo scaled into a ``CELL`` square, its number in the corner and every detected face drawn."""
    cell = Image.new('RGB', (CELL, CELL), (30, 30, 30))
    image = _load(path)
    scale = min(CELL / image.width, CELL / image.height)
    size = (max(round(image.width * scale), 1), max(round(image.height * scale), 1))
    left, top = (CELL - size[0]) // 2, (CELL - size[1]) // 2
    cell.paste(image.resize(size), (left, top))
    draw = ImageDraw.Draw(cell)
    small = _font(18)
    for n, (box, _) in enumerate(faces, start=1):
        colour = PALETTE[(n - 1) % len(PALETTE)]
        x1, y1, x2, y2 = (
            left + box[0] * size[0],
            top + box[1] * size[1],
            left + box[2] * size[0],
            top + box[3] * size[1],
        )
        draw.rectangle((x1, y1, x2, y2), outline=colour, width=2)
        draw.rectangle((x1, y1, x1 + 14, y1 + 20), fill=colour)
        draw.text((x1 + 2, y1), str(n), fill=(255, 255, 255), font=small)
    big = _font(30)
    draw.rectangle((0, 0, 44, 36), fill=(0, 0, 0))
    draw.text((4, 2), str(number), fill=(255, 255, 0), font=big)
    return cell


def with_references(cell: Image.Image, who: str, refs: list[Image.Image]) -> Image.Image:
    """``cell`` with a strip below it: the identity's name and its reference faces (``STRIP_FACES`` at most)."""
    out = Image.new('RGB', (cell.width, cell.height + STRIP_HEIGHT), (0, 0, 0))
    out.paste(cell, (0, 0))
    draw = ImageDraw.Draw(out)
    draw.text((4, cell.height + 2), f'excluded: {who}'[:40], fill=(255, 255, 0), font=_font(16))
    side = STRIP_HEIGHT - STRIP_LABEL
    for i, ref in enumerate(refs[:STRIP_FACES]):
        out.paste(ref.resize((side, side)), (4 + i * (side + 4), cell.height + STRIP_LABEL))
    if not refs:
        draw.text(
            (4, cell.height + STRIP_LABEL), 'no reference face', fill=(255, 80, 80), font=_font(16)
        )
    return out


def grid(cells: list[Image.Image], columns: int, tile: int, title: str) -> Image.Image:
    """The cells in rows of ``columns`` under a one-line ``title`` (cells may be taller than ``tile``)."""
    rows = -(-len(cells) // columns)
    head = 28
    tile_h = max(cell.height for cell in cells)
    sheet = Image.new('RGB', (columns * tile, rows * tile_h + head), (0, 0, 0))
    ImageDraw.Draw(sheet).text((6, 4), title, fill=(255, 255, 255), font=_font(18))
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % columns) * tile, head + (i // columns) * tile_h))
    return sheet


def write_pages(
    items: list[tuple[str, Path, list[tuple[et.Box, float]]]],
    out: Path,
    base: str,
    title: str,
    per_sheet: int,
    columns: int = COLUMNS,
    strips: dict[str, tuple[str, list[Image.Image]]] | None = None,
) -> dict[str, tuple[str, int]]:
    """Contact sheets ``<base>_p<k>.jpg`` of ``per_sheet`` numbered photos each; where every item landed.

    ``items`` are ``(key, photo path, faces to draw)``; the result maps each key to its sheet name and its
    number on that sheet. ``strips`` maps a key to ``(identity, reference faces)`` shown under its cell. The labelling steps of the exclusion and the memories evaluations share it."""
    placed: dict[str, tuple[str, int]] = {}
    for page, start in enumerate(range(0, len(items), per_sheet), start=1):
        chunk = items[start : start + per_sheet]
        cells = [photo_cell(path, n, faces) for n, (_, path, faces) in enumerate(chunk, start=1)]
        if strips is not None:
            cells = [
                with_references(cell, *strips[key]) if key in strips else cell
                for cell, (key, _, _) in zip(cells, chunk, strict=True)
            ]
        name = f'{base}_p{page}'
        grid(cells, columns, CELL, f'{title} page {page}').save(out / f'{name}.jpg', quality=85)
        placed.update({key: (name, n) for n, (key, _, _) in enumerate(chunk, start=1)})
    return placed


def _crop(path: Path, box: et.Box) -> Image.Image:
    image = _load(path)
    w, h = image.size
    padx, pady = (box[2] - box[0]) * REF_PAD, (box[3] - box[1]) * REF_PAD
    crop = image.crop(
        (
            max(round((box[0] - padx) * w), 0),
            max(round((box[1] - pady) * h), 0),
            min(round((box[2] + padx) * w), w),
            min(round((box[3] + pady) * h), h),
        )
    )
    return ImageOps.pad(crop, (REF_TILE, REF_TILE), color=(0, 0, 0))


def reference_crop(images: Path, who: str, references: dict[str, refs.Reference]) -> Image.Image:
    """The face of an excluded identity's curated reference, cropped from its photo under ``images``.

    The identity has to hold a verified reference with a face; otherwise the run stops."""
    found = references.get(who)
    if found is None or found.path is None or found.box is None:
        raise refs.ReferencesError(f'no verified reference for {who} in the curated file')
    return _crop(images / found.path, found.box)


def clearest_faces(
    work: Path,
    mine: list[dict[str, Any]],
    candidates: et.Candidates,
    limit: int,
    vectors: dict[str, np.ndarray],
) -> list[Image.Image]:
    """Crops of the identity's recorded main faces that look most alike (the modal person, so a bystander
    that sat at the centre in a few photos is outvoted), the most detectable first among equals.

    A face's agreement is the mean cosine to its ``REF_NEIGHBOURS`` nearest other main faces of the identity."""
    faces = []
    for p in mine:
        if p['file'] not in vectors:
            continue
        found = max(candidates[p['file']], key=lambda c: et.iou(c[0], p['main_box']))
        if found[1] >= REF_MIN_SCORE:
            faces.append((p['file'], found))
    if not faces:
        return []
    mat = np.stack([vectors[f] for f, _ in faces])
    sims = mat @ mat.T
    np.fill_diagonal(sims, -1.0)
    k = min(REF_NEIGHBOURS, len(faces) - 1)
    agreement = np.sort(sims, axis=1)[:, -k:].mean(axis=1) if k else np.zeros(len(faces))
    order = np.argsort(-agreement)[:limit]
    return [_crop(work / faces[i][0], faces[i][1][0]) for i in order]


def write_sheets(
    manifest: dict[str, Any],
    work: Path,
    candidates: et.Candidates,
    out: Path,
    per_sheet: int = PER_SHEET,
    kept_from: set[str] | None = None,
    *,
    references: dict[str, refs.Reference],
    images: Path,
) -> dict[str, int]:
    """Write the sheets and ``template.jsonl`` into ``out``; returns the counts of what was written.

    ``manifest`` is the one the scoring reads (``verified_photos``: an identity with no verified reference is no
    longer excluded). The reference faces are cropped from ``references`` (the curated file) in ``images``
    and from nowhere else; an excluded identity the file does not hold stops the run."""
    out.mkdir(parents=True, exist_ok=True)
    photos = manifest['photos']
    excluded = sorted({p['identity'] for p in photos if p['excluded']})
    sheet_of: dict[str, tuple[str, int]] = {}
    count = {'sheets': 0, 'excluded_photos': 0, 'kept_photos': 0}
    for index, who in enumerate(excluded, start=1):
        mine = [p for p in photos if p['identity'] == who]
        base = f'{index:02d}_{slug(who)}'
        crop = reference_crop(images, who, references)
        stamped = references[who]
        grid(
            [crop],
            4,
            REF_TILE,
            f'{who}: the verified reference face ({stamped.verified_by}, {stamped.verified_on})',
        ).save(out / f'{base}_ref.jpg', quality=88)
        count['sheets'] += 1
        written = write_pages(
            [(p['file'], work / p['file'], candidates[p['file']]) for p in mine],
            out,
            base,
            who,
            per_sheet,
        )
        sheet_of.update(written)
        count['sheets'] += len({sheet for sheet, _ in written.values()})
        count['excluded_photos'] += len(mine)
    if kept_from:
        count['kept_photos'], pages = _kept_sheets(
            photos, work, candidates, out, per_sheet, kept_from, sheet_of
        )
        count['sheets'] += pages + _excluded_refs(excluded, references, images, out)
    lines = []
    for p in photos:
        sheet, n = sheet_of.get(p['file'], (None, None))
        row: dict[str, Any] = {'file': p['file'], 'sheet': sheet, 'n': n}
        row.update(
            {'status': None, 'pick': None}
            if p['excluded']
            else {'status': et.KEPT, 'excluded_present': None}
        )
        lines.append(json.dumps(row))
    (out / 'template.jsonl').write_text('\n'.join(lines))
    return count


def _kept_sheets(
    photos: list[dict[str, Any]],
    work: Path,
    candidates: et.Candidates,
    out: Path,
    per_sheet: int,
    kept_from: set[str],
    sheet_of: dict[str, tuple[str, int]],
) -> tuple[int, int]:
    chosen = [p for p in photos if not p['excluded'] and p['file'] in kept_from]
    placed = write_pages(
        [(p['file'], work / p['file'], candidates[p['file']]) for p in chosen],
        out,
        'kept',
        'photos of other people',
        per_sheet,
    )
    sheet_of.update(placed)
    pages = len({sheet for sheet, _ in placed.values()})
    return len(chosen), pages


def _excluded_refs(
    excluded: list[str], references: dict[str, refs.Reference], images: Path, out: Path
) -> int:
    tiles = []
    for who in excluded:
        face = reference_crop(images, who, references)
        draw = ImageDraw.Draw(face)
        draw.rectangle((0, 0, REF_TILE, 22), fill=(0, 0, 0))
        draw.text((3, 2), who[:24], fill=(255, 255, 0), font=_font(16))
        tiles.append(face)
    if tiles:
        grid(tiles, KEPT_REF_COLUMNS, REF_TILE, 'the excluded identities').save(
            out / 'excluded_refs.jpg', quality=88
        )
    return 1 if tiles else 0


def validate(
    manifest: dict[str, Any],
    work: Path,
    candidates: et.Candidates,
    filled: Path,
    out: Path | None,
) -> int:
    """Check a filled template; write the truth file to ``out`` when it is valid. Returns the exit code."""
    photos = manifest['photos']
    truth, final, problems = et.check(
        et.read_lines(filled), photos, lambda f: et.oriented_size(work / f), candidates
    )
    if problems:
        print(f'{len(problems)} problems; first {PROBLEMS_SHOWN}:', file=sys.stderr)
        for line in problems[:PROBLEMS_SHOWN]:
            print(f'  {line}', file=sys.stderr)
        return 1
    tally: dict[str, int] = {}
    for t in truth.values():
        tally[t.status] = tally.get(t.status, 0) + 1
    judged = sum(t.excluded_present is not None for t in truth.values() if t.status == et.KEPT)
    print(json.dumps({'photos': len(truth), 'by_status': tally, 'kept_judged': judged}))
    if out:
        out.write_text('\n'.join(json.dumps(r) for r in final))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('sheets', 'validate'):
        p = sub.add_parser(name)
        p.add_argument('--work', type=Path, required=True)
        p.add_argument('--set', dest='stored', type=parse_set, required=True)
    sub.choices['sheets'].add_argument('--out', type=Path, required=True)
    sub.choices['sheets'].add_argument(
        '--images',
        type=Path,
        required=True,
        help='folder the stored extraction names its files under',
    )
    sub.choices['sheets'].add_argument(
        '--references', type=Path, required=True, help='identity_references.json'
    )
    sub.choices['sheets'].add_argument('--per-sheet', type=int, default=PER_SHEET)
    sub.choices['sheets'].add_argument('--kept-from', type=Path)
    sub.choices['validate'].add_argument('--filled', type=Path, required=True)
    sub.choices['validate'].add_argument('--out', type=Path)
    return ap


def _sheets_command(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    candidates: et.Candidates,
    refused: dict[str, str],
) -> int:
    try:
        refs.require_references_file(manifest, args.references)
        references = refs.load(args.references)
        kept_from = (
            {line for line in args.kept_from.read_text().splitlines() if line}
            if args.kept_from
            else None
        )
        counts = write_sheets(
            manifest,
            args.work,
            candidates,
            args.out,
            args.per_sheet,
            kept_from,
            references=references,
            images=args.images,
        )
    except refs.ReferencesError as bad:
        refuse(str(bad))
    (args.out / REFUSED_FILE).write_text(json.dumps(refused, indent=2) + '\n')
    print(json.dumps({**counts, 'identities_refused': refused}))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = json.loads((args.work / 'manifest.json').read_text())
    photos, refused = verified_photos(manifest)
    manifest = {**manifest, 'photos': photos}
    rows = photo_rows(args.stored[1], photos)
    candidates = candidate_faces(args.stored[1], photos, rows)
    if args.command == 'validate':
        try:
            return validate(manifest, args.work, candidates, args.filled, args.out)
        except et.TruthError as bad:
            print(bad.sentence(), file=sys.stderr)
            return 1
    return _sheets_command(args, manifest, candidates, refused)


if __name__ == '__main__':
    sys.exit(main())
