"""Row ``lookup`` of ``library_eval_understand``: RQ12's held-out photos as the library's input, and the files a
judge reads and writes.

RQ12 (``docs/research/lookup_eval.md``) judged each model's reply on 300 held-out photos of plants, landmarks and
birds against the set's label. The row asks the product the same question of the same photos (``--prepare`` copies
them into ``<work>/lookup`` and the build ingests them) and writes the product's answers as RQ12's blind judge
sheets; the coordinator starts the judges (RQ12's flow: two judges, the coordinator settles a disagreement) and
passes their files back to the row, which scores the verdicts against RQ12's right rate.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

from scripts.research.lookup import score as rq12


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

LOOKUP_DIR = 'lookup'
ANSWERS_FILE = 'lookup_answers.jsonl'
SHEETS_DIR = 'lookup_judge_sheets'
MODEL = 'product'  # the case ids hash (model, form, key); one product, one form
FORM = 'lookup'


def held_out_items(
    plantnet_manifest: Path,
    plantnet_root: Path,
    gldv2_manifest: Path,
    gldv2_root: Path,
    cub_root: Path,
) -> list[rq12.Item]:
    """RQ12's 300 held-out photos (its seeded, stratified split of the 400)."""
    items = rq12.load_items(plantnet_manifest, plantnet_root, gldv2_manifest, gldv2_root, cub_root)
    return rq12.stratified_split(items)[1]


def add_lookup_photos(manifest: dict[str, Any], work: Path, items: Sequence[rq12.Item]) -> int:
    """Copy ``items`` into ``<work>/lookup`` and list them in the manifest as photos of kind ``lookup`` (with the
    set and label the judge compares against); photos already listed are left alone. Returns the count added."""
    folder = work / LOOKUP_DIR
    folder.mkdir(parents=True, exist_ok=True)
    known = {p['file'] for p in manifest['photos']}
    added = 0
    for n, item in enumerate(sorted(items, key=lambda i: i.key)):
        name = f'{LOOKUP_DIR}/{item.set}_{n:03d}{item.path.suffix.lower()}'
        if name in known:
            continue
        shutil.copyfile(item.path, work / name)
        manifest['photos'].append(
            {
                'file': name,
                'kind': 'lookup',
                'identity': None,
                'main_box': None,
                'set': item.set,
                'label': item.label,
                'key': item.key,
            }
        )
        added += 1
    return added


def case_of(file: str) -> str:
    return rq12.case_id(MODEL, FORM, file)


def write_answers(work: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """``lookup_answers.jsonl`` (file, case, set, label, answer, state of each photo's look-up) and, for the
    judges, RQ12's blind sheets of ``case``, ``set``, ``label`` and ``answer`` in ``<work>/lookup_judge_sheets``."""
    answers = work / ANSWERS_FILE
    answers.write_text(''.join(json.dumps(dict(r)) + '\n' for r in rows))
    cases = [
        {
            'case': r['case'],
            'set': r['set'],
            'label': r['label'],
            'answer': r['answer'] or '',
            'scientific_name': '',
        }
        for r in rows
    ]
    rq12.write_judge_sheets(cases, work / SHEETS_DIR)
    return answers


def judged(
    files: Sequence[str], judges: Sequence[Path], settled: Path | None
) -> tuple[dict[str, bool], list[str]]:
    """The verdict of each photo (by its ``file``) from one judge file, or from two (agreeing verdicts stand, a
    disagreement takes the coordinator's ``settled`` file), and the files left with no verdict."""
    first = rq12.read_verdicts(judges[0])
    if len(judges) == 1:
        by_case = first
    else:
        by_case, _ = rq12.merge_judges(
            first, rq12.read_verdicts(judges[1]), rq12.read_verdicts(settled) if settled else None
        )
    verdicts = {f: by_case[case_of(f)] for f in files if case_of(f) in by_case}
    return verdicts, [f for f in files if f not in verdicts]
