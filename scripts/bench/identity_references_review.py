#!/usr/bin/env python3
"""Review sheets and the validator of the curated identity references (``identity_references.py``).

The coordinator runs a Haiku judge over the sheets; nothing here opens a model.

    # review sheets for the identities the curated file does not hold yet: those of a prepared work folder
    # (--work), or every identity of the extraction without it; --batches N also splits the judge jobs
    python -I scripts/bench/identity_references_review.py sheets [--work <dir>] --faces <commons_faces.npz> \
        --images <commons_faces folder> --references <identity_references.json> --out <sheets dir> [--batches 6]

``sheets`` writes ``NN_<identity>.jpg`` per identity (the proposed REFERENCE face first, then the faces linked to it,
each under its Commons file title), ``template.jsonl`` (one line per identity: the proposed ``path`` and ``box``, the
evidence, ``verdict`` and ``override`` left null), ``rules.txt`` and ``judge_jobs.json`` (one job per sheet:
``identity``, ``sheet``, ``question``). A judge workflow like ``plan_hub/tools/setv_judge`` reads the jobs, looks at
each sheet and writes ``verdict`` (``verified``, ``mixed``, ``wrong_person`` or ``not_shown`` with a ``reason``) into that identity's
template line.

    python -I scripts/bench/identity_references_review.py validate --faces <commons_faces.npz> \
        --filled <sheets dir>/template.jsonl --images <commons_faces folder> \
        --references <identity_references.json> --verified-by "<who or which workflow judged>"

adds the ``verified`` lines to the curated file (created when absent). ``--judged <file.jsonl> ...`` lays judge
answers (``identity``, ``verdict``, ``reason``, ``override``) over the template first. A weak proposal (see
``identity_references.propose``) is added only when its line carries an ``override`` sentence that says why the face is
right anyway. ``not_shown`` (the photos do not show the person: buildings, artworks, memorabilia) is written with
its reason as a deliberate refusal: the gate lists the identity under ``identities_refused`` with that reason. Then stamp a prepared work folder (its manifests get the verified boxes and ``references``):

    python -I scripts/bench/identity_references_review.py apply --work <dir> --faces <commons_faces.npz> \
        --references <identity_references.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    exclusion_truth as et,
    exclusion_truth_sheets as sheets,
    identity_references as refs,
)


COLUMNS = 4
TITLE_CHARS = 28
PROBLEMS_SHOWN = 20
LABELS = 'labels.jsonl'
MANIFESTS = ('manifest.json', 'life_manifest.json')


def _tile(images: Path, path: str, box: list[float], label: str, mark: bool) -> Image.Image:
    tile = sheets._crop(images / path, et.corners(box))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, tile.width, 22), fill=(0, 0, 0))
    draw.text((3, 2), label, fill=(255, 255, 0) if mark else (255, 255, 255), font=sheets._font(16))
    return tile


def write_sheets(
    proposals: list[refs.Proposal], images: Path, out: Path, batches: int = 0
) -> dict[str, int]:
    """One sheet per proposal, ``template.jsonl``, ``rules.txt`` and ``judge_jobs.json`` in ``out``, and the
    jobs in ``batches`` ``batch_<k>.json`` files when asked."""
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    jobs: list[dict[str, str]] = []
    for number, p in enumerate(proposals, start=1):
        name = f'{number:02d}_{sheets.slug(p.identity)}.jpg'
        tiles = [
            _tile(
                images,
                path,
                box,
                ('REFERENCE ' if n == 0 else '') + title[:TITLE_CHARS],
                n == 0,
            )
            for n, (path, box, title) in enumerate(
                zip(p.linked_paths, p.linked_boxes, p.linked_titles, strict=True)
            )
            if n < refs.SHEET_FACES
        ]
        sheets.grid(tiles, COLUMNS, sheets.REF_TILE, p.identity).save(out / name, quality=88)
        lines.append(
            json.dumps(
                {
                    'identity': p.identity,
                    'path': p.path,
                    'box': p.box,
                    'sheet': name,
                    'linked': p.linked,
                    'with_faces': p.with_faces,
                    'photos': p.photos,
                    'title_support': p.title_support,
                    'weak': p.weak,
                    'verdict': None,
                    'override': None,
                    'reason': None,
                }
            )
        )
        jobs.append({'identity': p.identity, 'sheet': name, 'question': refs.QUESTION})
    (out / 'template.jsonl').write_text('\n'.join(lines))
    (out / 'judge_jobs.json').write_text(json.dumps(jobs, indent=2))
    if batches and jobs:
        write_batches(jobs, min(batches, len(jobs)), out)
    (out / 'rules.txt').write_text(
        f'verdict: {", ".join(refs.VERDICTS)}\n{refs.QUESTION}\n'
        'override: a sentence, only for a proposal marked weak that is right anyway\n'
        'reason: a sentence, required with not_shown (the identity is then refused with it)\n'
    )
    return {'sheets': len(proposals)}


def write_batches(jobs: list[dict[str, str]], batches: int, out: Path) -> None:
    """``batch_1.json`` .. ``batch_N.json``: the jobs in order, in parts that differ by at most one job."""
    size, extra = divmod(len(jobs), batches)
    start = 0
    for k in range(batches):
        end = start + size + (k < extra)
        (out / f'batch_{k + 1}.json').write_text(json.dumps(jobs[start:end], indent=2))
        start = end


def overlay(
    template: list[dict[str, Any]], judged: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """The template with each judged ``verdict``, ``reason`` and ``override`` laid over its identity's line."""
    by_identity = {row['identity']: row for row in template}
    problems = [
        f'judged identity {row.get("identity")} is not in the template'
        for row in judged
        if row.get('identity') not in by_identity
    ]
    laid = {row['identity']: dict(row) for row in template}
    for row in judged:
        if row.get('identity') in laid:
            laid[row['identity']].update(
                {k: row[k] for k in ('verdict', 'reason', 'override') if k in row}
            )
    return list(laid.values()), problems


def validate(
    faces: Path,
    filled: list[dict[str, Any]],
    existing: dict[str, refs.Reference],
    verified_by: str,
    today: date,
    titles: dict[str, str],
) -> tuple[dict[str, refs.Reference], list[str]]:
    """The curated references with the verified lines added, and every problem of the filled template.

    The evidence is computed again from the extraction, never read from the template."""
    problems: list[str] = []
    current = {
        p.identity: p
        for p in refs.propose(
            faces, [str(r['identity']) for r in filled if r.get('identity')], titles
        )
    }
    merged = dict(existing)
    for number, row in enumerate(filled, start=1):
        who, verdict = row.get('identity'), row.get('verdict')
        where = f'line {number} ({who})'
        if verdict not in refs.VERDICTS:
            problems.append(f'{where}: verdict must be one of {", ".join(refs.VERDICTS)}')
            continue
        if verdict == 'not_shown':
            reason = row.get('reason')
            if not (isinstance(reason, str) and reason.strip()):
                problems.append(f'{where}: not_shown needs a reason sentence')
            else:
                merged[str(who)] = refs.Reference(
                    str(who), None, None, verified_by, today.isoformat(), None, reason.strip()
                )
            continue
        if verdict != 'verified':
            continue
        p = current.get(str(who))
        if p is None:
            problems.append(f'{where}: the extraction has no usable face for it')
            continue
        if not _same(row, p):
            problems.append(f'{where}: the template is from another extraction')
            continue
        override = row.get('override')
        if p.weak and not (isinstance(override, str) and override.strip()):
            problems.append(f'{where}: weak proposal ({"; ".join(p.weak)}) needs an override')
            continue
        merged[p.identity] = refs.Reference(
            p.identity,
            p.path,
            (p.box[0], p.box[1], p.box[2], p.box[3]),
            verified_by,
            today.isoformat(),
            override.strip() if isinstance(override, str) and override.strip() else None,
        )
    return merged, problems


def _same(row: dict[str, Any], p: refs.Proposal) -> bool:
    box = row.get('box')
    return (
        row.get('path') == p.path
        and isinstance(box, list)
        and len(box) == 4
        and all(abs(a - b) < sheets.MATCH_TOLERANCE for a, b in zip(box, p.box, strict=True))
    )


def apply(work: Path, faces: Path, references_file: Path) -> dict[str, Any]:
    """Give every manifest of ``work`` the verified boxes and the ``references`` stamp; the stamp lists the
    identities with no usable reference."""
    curated = refs.load(references_file)
    summary: dict[str, Any] = {}
    for name in MANIFESTS:
        path = work / name
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        boxes, refused = refs.boxes_by_references(faces, manifest['photos'], curated)
        for p in manifest['photos']:
            if p['file'] in boxes:
                p['main_box'] = boxes[p['file']]
        refs.stamp(manifest, references_file, refused)
        path.write_text(json.dumps(manifest))
        summary[name] = {'refused': refused}
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('sheets', 'validate', 'apply'):
        p = sub.add_parser(name)
        p.add_argument('--faces', type=Path, required=True, help='the stored face extraction')
        p.add_argument('--references', type=Path, required=True, help='identity_references.json')
    sub.choices['sheets'].add_argument(
        '--work',
        type=Path,
        help='only the identities of this work folder (default: every identity)',
    )
    sub.choices['sheets'].add_argument(
        '--batches',
        type=int,
        default=0,
        help='also split the judge jobs into this many batch files',
    )
    sub.choices['sheets'].add_argument('--images', type=Path, required=True)
    sub.choices['sheets'].add_argument('--out', type=Path, required=True)
    sub.choices['validate'].add_argument('--filled', type=Path, required=True)
    sub.choices['validate'].add_argument('--images', type=Path, required=True)
    sub.choices['validate'].add_argument(
        '--judged',
        type=Path,
        nargs='*',
        default=[],
        help='JSONL files of judge answers (identity, verdict, reason, override) laid over --filled',
    )
    sub.choices['validate'].add_argument('--verified-by', required=True)
    sub.choices['apply'].add_argument('--work', type=Path, required=True)
    return ap


def _load_if_present(path: Path) -> dict[str, refs.Reference]:
    return refs.load(path) if path.is_file() else {}


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sheets_step(args: argparse.Namespace, existing: dict[str, refs.Reference]) -> int:
    if args.work:
        manifest = json.loads((args.work / 'manifest.json').read_text())
        everyone = {p['identity'] for p in manifest['photos'] if p.get('identity')}
    else:
        everyone = set(refs.read_extraction(args.faces).identity_of.values())
    wanted = everyone - set(existing)
    proposals = refs.propose(args.faces, wanted, refs.commons_titles(args.images / LABELS))
    counts: dict[str, Any] = write_sheets(proposals, args.images, args.out, args.batches)
    counts['identities_without_a_face'] = sorted(wanted - {p.identity for p in proposals})
    print(json.dumps(counts))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'apply':
            print(json.dumps(apply(args.work, args.faces, args.references)))
            return 0
        existing = _load_if_present(args.references)
        if args.command == 'sheets':
            return _sheets_step(args, existing)
        filled = _read_lines(args.filled)
        judged = [row for path in args.judged for row in _read_lines(path)]
        filled, laid_problems = overlay(filled, judged)
        merged, problems = validate(
            args.faces,
            filled,
            existing,
            args.verified_by,
            datetime.now(UTC).date(),
            refs.commons_titles(args.images / LABELS),
        )
        problems = laid_problems + problems
        if problems:
            print(f'{len(problems)} problems; first {PROBLEMS_SHOWN}:', file=sys.stderr)
            print('\n'.join(f'  {x}' for x in problems[:PROBLEMS_SHOWN]), file=sys.stderr)
            return 1
        refs.dump(merged.values(), args.references)
        print(json.dumps({'curated': len(merged), 'added': len(merged) - len(existing)}))
    except refs.ReferencesError as bad:
        print(bad, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
