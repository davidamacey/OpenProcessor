#!/usr/bin/env python3
"""Score the VLM detector hint on/off against an oracle (#61 item 2).

Two steps, run by hand around two labeling runs of the same crops (one with a
pack whose ``detector_hint_min_confidence_pct`` is 0, one with it set):

    # after each run, dump (crop, oracle name, VLM answer) of that run
    .venv/bin/python scripts/curation/bakeoff/vlm_hint_oracle.py dump \\
        --project <slug> --out off.jsonl

    .venv/bin/python scripts/curation/bakeoff/vlm_hint_oracle.py compare \\
        --off off.jsonl --on on.jsonl

``dump`` reads the project's items that hold an import's suggested class (the oracle name; import
the dataset as suggestions so nothing is locked) with the class the VLM matched for each, the latest run's (an item keeps one VLM opinion,
which the next run replaces), and writes ``{"crop_id", "truth", "answer"}`` per line;
``answer`` is the registry class name the VLM landed on, or ``""`` when it gave none
(unmatched, new class, empty). ``compare`` reports overall accuracy (an unanswered crop counts as wrong)
and accuracy when answered, for each run, over the crops both runs cover.
Class identity is the name throughout. Read-only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from src.db.engine import run_with_engine


_PAGE = 500
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def score(records: list[dict[str, str]]) -> dict[str, float | int]:
    """Overall accuracy, accuracy when answered, and the answered fraction."""
    total = len(records)
    answered = [r for r in records if r['answer']]
    correct = sum(1 for r in answered if r['answer'] == r['truth'])
    return {
        'n': total,
        'answered': len(answered),
        'overall_accuracy': correct / total if total else 0.0,
        'answered_accuracy': correct / len(answered) if answered else 0.0,
    }


def load_records(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[str(rec['crop_id'])] = {
            'truth': str(rec['truth']),
            'answer': str(rec.get('answer') or ''),
        }
    return out


def compare(off: dict[str, dict[str, str]], on: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Score both runs over the crops present in both; refuse when none are shared."""
    shared = sorted(off.keys() & on.keys())
    if not shared:
        raise ValueError('the two runs share no crop ids')
    mismatched = [c for c in shared if off[c]['truth'] != on[c]['truth']]
    if mismatched:
        raise ValueError(f'oracle names differ between runs for {len(mismatched)} crop(s)')
    off_s = score([off[c] for c in shared])
    on_s = score([on[c] for c in shared])
    return {
        'off': off_s,
        'on': on_s,
        'overall_accuracy_delta': float(on_s['overall_accuracy'])
        - float(off_s['overall_accuracy']),
        'dropped_not_in_both': len(off.keys() ^ on.keys()),
    }


async def _dump(args: argparse.Namespace) -> int:
    from src.config.project_context import current_project_id
    from src.db.repos.vlm_work import oracle_rows
    from src.db.session import async_session_factory, project_tx
    from src.services.projects.script_binding import abind_script_project

    await abind_script_project(args.project)
    project = current_project_id()
    written = 0
    after = 0
    with args.out.open('w') as fh:
        while True:
            async with async_session_factory()() as session, project_tx(session, project):
                page = await oracle_rows(session, project, after=after, limit=_PAGE)
            if not page:
                break
            for row in page:
                rec = {'crop_id': row.crop_id, 'truth': row.truth, 'answer': row.answer}
                fh.write(json.dumps(rec) + '\n')
            written += len(page)
            after = page[-1].item_key
    print(f'wrote {written} record(s) to {args.out}')
    return 0 if written else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump', help='write (crop, truth, answer) records for one run')
    d.add_argument('--project', required=True)
    d.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('compare', help='score an off run against an on run')
    c.add_argument('--off', type=Path, required=True)
    c.add_argument('--on', type=Path, required=True)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == 'dump':
        return asyncio.run(run_with_engine(_dump(args), 'op-vlm-hint-oracle'))
    try:
        result = compare(load_records(args.off), load_records(args.on))
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
