#!/usr/bin/env python3
"""Judge the contact sheets of the UI acceptance run with a hosted model, in place of a person.

    judge_ui_sheets.py --run <ui-acceptance>/round3 --public-data [--env-file FILE] [--out DIR] [--compare DIR]

Reads ``pending/<id>.png`` and ``<id>.prompt.txt``, writes ``<out>/<id>.json`` (default ``<run>/verdicts``) for
every sheet without one, and prints tokens, time and errors as JSON. Only a verdict the apply stage will accept is
written; a sheet that failed is named and the exit code is 1, so a second call asks for those only. ``--compare``
counts the agreement with the verdicts of another folder.

``--public-data`` is the caller's word that the photos are public (COCO, Open Images): nothing is sent without
it. Face and plate sheets are refused whatever it says, by the subject the sheets were made for.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any


ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / 'frontend' / 'e2e' / 'live'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import anthropic
from ui_acceptance_sheets import VerdictError, class_slug, parse_verdict

from scripts.research.judge_anthropic import DEFAULT_MODEL, JudgeCredentialError, ask, make_client
from scripts.research.judge_protocol import PrivacyRefusalError, RawReply, assert_may_send


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

WORKERS = 8
SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {
        'class_name': {'type': 'string'},
        'outliers': {'type': 'array', 'items': {'type': 'integer'}},
        'split': {'type': 'boolean'},
    },
    'required': ['class_name', 'outliers', 'split'],
    'additionalProperties': False,
}


def assert_sheet_may_be_sent(manifest: Mapping[str, Any]) -> None:
    """The subject the sheet was made for, whole and word by word: "license plate" is a plate. A manifest
    without one was made before subjects were recorded, for the neutral "object"."""
    subject = class_slug(str(manifest.get('subject', 'object')))
    for word in (subject, *subject.split('_')):
        assert_may_send(word.removesuffix('s'), hosted=True)


def _judge(client: Any, run: Path, out: Path, sheet_id: str, model: str) -> dict[str, Any]:
    manifest = json.loads((run / 'manifests' / f'{sheet_id}.json').read_text())
    png = (run / 'pending' / f'{sheet_id}.png').read_bytes()
    prompt = (run / 'pending' / f'{sheet_id}.prompt.txt').read_text()
    row: dict[str, Any] = {'sheet_id': sheet_id, 'error': None}
    try:
        reply: RawReply = ask(client, png, prompt, SCHEMA, model=model)
        row |= {
            'input_tokens': reply.input_tokens,
            'output_tokens': reply.output_tokens,
            'seconds': round((reply.latency_ms or 0) / 1000, 2),
            'request_id': reply.request_id,
        }
        if reply.error:
            raise VerdictError(reply.error)
        parse_verdict(manifest, reply.text)
    except (VerdictError, anthropic.APIError) as exc:
        return {**row, 'error': f'{type(exc).__name__}: {exc}'}
    part = out / f'{sheet_id}.part'
    part.write_text(reply.text + '\n')
    part.replace(out / f'{sheet_id}.json')
    return row


def compare(run: Path, ours: Path, theirs: Path) -> dict[str, Any]:
    """Agreement over the sheets both folders judged: the class, the split and the outlier cells."""
    same_class = same_split = cells = same_cells = 0
    names: list[dict[str, str]] = []
    shared = sorted(p.stem for p in ours.glob('*.json') if (theirs / p.name).is_file())
    for sheet_id in shared:
        manifest = json.loads((run / 'manifests' / f'{sheet_id}.json').read_text())
        a, b = (
            parse_verdict(manifest, (d / f'{sheet_id}.json').read_text()) for d in (ours, theirs)
        )
        same_class += a.class_slug == b.class_slug
        same_split += a.split == b.split
        if a.class_slug != b.class_slug:
            names.append({'sheet_id': sheet_id, 'ours': a.class_name, 'theirs': b.class_name})
        n = len(manifest['cells'])
        cells += n
        same_cells += n - len(set(a.outlier_crop_ids) ^ set(b.outlier_crop_ids))
    return {
        'sheets': len(shared),
        'same_class': same_class,
        'same_split': same_split,
        'cells': cells,
        'same_cells': same_cells,
        'different_names': names,
    }


def judge_run(client: Any, run: Path, out: Path, model: str) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    sheets = sorted(p.stem for p in (run / 'pending').glob('*.png'))
    todo = [s for s in sheets if not (out / f'{s}.json').is_file()]
    for sheet_id in todo:  # all of them before the first is sent
        assert_sheet_may_be_sent(json.loads((run / 'manifests' / f'{sheet_id}.json').read_text()))
    started = time.monotonic()
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(lambda s: _judge(client, run, out, s, model), todo))
    return {
        'model': model,
        'sheets': len(sheets),
        'judged': sum(r['error'] is None for r in rows),
        'errors': [r for r in rows if r['error'] is not None],
        'input_tokens': sum(r.get('input_tokens') or 0 for r in rows),
        'output_tokens': sum(r.get('output_tokens') or 0 for r in rows),
        'seconds': round(time.monotonic() - started, 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--public-data', action='store_true')
    ap.add_argument('--env-file', type=Path, help='a file that holds ANTHROPIC_API_KEY')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--compare', type=Path)
    args = ap.parse_args(argv)
    if not args.public_data:
        ap.error('sheets go to a hosted model only from public photos: say so with --public-data')
    out = args.out or args.run / 'verdicts'
    try:
        report = judge_run(make_client(args.env_file), args.run, out, args.model)
    except (JudgeCredentialError, PrivacyRefusalError) as exc:
        print(f'judge_ui_sheets.py: {exc}', file=sys.stderr)
        return 3
    if args.compare:
        report['agreement'] = compare(args.run, out, args.compare)
    print(json.dumps(report, indent=1))
    return 1 if report['errors'] or not report['sheets'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
