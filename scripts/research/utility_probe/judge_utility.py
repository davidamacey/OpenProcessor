"""Hosted-judge inputs and merge for runs RQ8 (whiteboard, slide) and RQ10 (screenshot).

    judge_utility.py sheets --run rq8|rq10 --out DIR --key KEY.json [--seed N] [--per-sheet 16]
    judge_utility.py merge  --run rq8|rq10 --key KEY.json --judge-a A_DIR --judge-b B_DIR \
        [--settled S.json] --out OUT_DIR

``sheets`` writes numbered contact sheets (4 x 4 cells, built by ``src/services/labeling/contact_sheet.py``) in
the layout the hosted judges read (``scripts/research/judge_backends.SheetFileBackend``): ``DIR/pending/<id>.png``
and ``<id>.prompt.txt``, an empty ``DIR/verdicts/`` for the answers, and ``DIR/JUDGE_BRIEF.md``. Photos are seeded
and shuffled, so a sheet mixes labels; nothing on a sheet or in a prompt names a photo, a label or a source set.
``KEY.json`` (sheet and cell to photo id, path, task) is written to its own path and stays with the coordinator.
A photo whose file is missing or unreadable is listed under ``missing`` in the key and left off the sheets.

A judge answers one JSON object per sheet: ``{"sheet": id, "cells": {"1": word, ...}}``, saved as
``<judge dir>/verdicts/<id>.json`` (``merge`` also reads files placed directly in the judge dir).

``merge`` compares two judges per photo: equal words are agreed, anything else (a different word, a missing or
invalid answer) is a disagreement until the coordinator's ``--settled`` file ({photo id: word}) decides it. It
writes into ``OUT_DIR``: ``report.json`` (agreement, Cohen's kappa, problems), ``disagreements.json`` and the
files the run's ``rows`` command reads: RQ8 ``verdicts.json`` ({id: whiteboard|slide|contains|neither});
RQ10 ``verdicts.json`` ({id: ordinary|screenshot|unsure}, the hard negatives) and ``kinds.json``
({id: game|social|desktop|chat|web|phone}, the screenshot positives). Photos still unsettled are left out.

Data roots: ``UTILITY_PROBE_DATA`` and ``UTILITY_PROBE_TRUTH`` (see ``fit.default_path``) or the path arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.judge_stats import cohens_kappa
from scripts.research.utility_probe import fit, kinds_whiteboard_slide as kws
from src.services.labeling.contact_sheet import SheetMember, build_cluster_sheet


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

KEY_SCHEMA = 'judge-utility-key/1'
SALT = 'ch10-judge-utility'
GRID = (4, 4)
THUMB_PX = 224
SCREENSHOT_KINDS = ('game', 'social', 'desktop', 'chat', 'web', 'phone')


@dataclass(frozen=True)
class Task:
    """One question with its fixed answer set (word to one-line definition)."""

    name: str
    question: str
    words: dict[str, str]
    hint: str = ''


TASKS: dict[str, Task] = {
    'whiteboard_slide': Task(
        'whiteboard_slide',
        kws.JUDGE_QUESTION,
        {
            'whiteboard': 'the photo is of a whiteboard (the board fills the subject)',
            'slide': 'the photo is of a presentation slide or a screen showing one',
            'contains': (
                'a board, slide or screen is somewhere in the picture (a classroom, an office, a meeting '
                'room) but the photo is of something else'
            ),
            'neither': 'no board or slide at all',
        },
    ),
    'screenshot_negatives': Task(
        'screenshot_negatives',
        'Is this an ordinary photo, or a screenshot?',
        {
            'ordinary': (
                'a camera photo of a scene, a person or an object; a room, studio or arcade that has a TV, '
                'monitor, poster or game machine in it is still ordinary'
            ),
            'screenshot': (
                'the picture is itself a capture of what a screen shows (a game, an app, a web page, a '
                'desktop, a chat), not a photo of a scene'
            ),
            'unsure': 'you cannot tell',
        },
    ),
    'screenshot_kinds': Task(
        'screenshot_kinds',
        'These pictures are screenshots. What kind of screenshot is each?',
        {
            'game': 'a video-game screen: game graphics, a HUD, menus of a game',
            'social': 'a social-media post or feed: likes, comments, shares, a profile',
            'desktop': 'a computer desktop or application windows (an editor, a file manager, a spreadsheet)',
            'chat': 'a messaging conversation: bubbles, a message list',
            'web': 'a web page in a browser: an article, a shop, a search result',
            'phone': 'a phone screen that fits none of the above: a home screen, settings, a status bar',
            'other': 'a screenshot that fits none of the kinds above',
            'not_screenshot': 'the picture is not a screenshot (a camera photo, a drawing, a poster, a book cover)',
        },
        'Pick the most specific kind; use "phone" only when no other kind fits.',
    ),
}
RUN_TASKS = {
    'rq8': ('whiteboard_slide',),
    'rq10': ('screenshot_negatives', 'screenshot_kinds'),
}


@dataclass(frozen=True)
class Candidate:
    id: str
    path: Path
    task: str


# ------------------------------------------------------------------ candidates


def rq8_candidates(oi_pin: Path, oi_dir: Path) -> list[Candidate]:
    return [
        Candidate(c['id'], Path(c['path']), 'whiteboard_slide')
        for c in kws.candidates(oi_pin, oi_dir)
    ]


def rq10_candidates(
    oi_pin: Path, oi_dir: Path, judged_truth: Path, truth_oi_dir: Path
) -> list[Candidate]:
    """Hard negatives to judge ``ordinary`` or not, and the screenshot positives to give a kind.

    Mirrors ``fit.assemble_screenshot``: a pin photo that the chapter 7 truth calls a screenshot is a positive (its
    file is the truth's); a pin photo of a hard-negative label counts only when judged, and only without the
    ``Screenshot`` label.
    """
    truth = json.loads(judged_truth.read_text())['photos']
    truth_shots = {
        Path(p['file']).stem: truth_oi_dir / p['file']
        for p in truth
        if p['set'] != 'coco' and 'screenshot' in p['classes']
    }
    negatives: dict[str, Candidate] = {}
    positives: dict[str, Candidate] = {}
    for p in json.loads(oi_pin.read_text())['photos']:
        stem, labels = p['image_id'], set(p['labels'])
        path = oi_dir / f'{stem}.jpg'
        if 'Screenshot' in labels:
            positives[stem] = Candidate(stem, path, 'screenshot_kinds')
        elif labels & set(fit.HARD_NEGATIVE_LABELS) and stem not in truth_shots:
            negatives[stem] = Candidate(stem, path, 'screenshot_negatives')
    for stem, path in truth_shots.items():
        positives[stem] = Candidate(stem, path, 'screenshot_kinds')
    return [*negatives.values(), *positives.values()]


# ------------------------------------------------------------------ sheets


def _read_image(path: Path) -> bytes | None:
    """The file's bytes when it is a readable image, else None (the caller reports it)."""
    try:
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
    except (OSError, ValueError):
        return None
    return data


def sheet_id(run: str, seed: int, task: str, index: int) -> str:
    """An opaque id: a salted hash of position only, so it names no photo, label or source."""
    return 's' + hashlib.sha256(f'{SALT}|{run}|{seed}|{task}|{index}'.encode()).hexdigest()[:12]


def prompt(sid: str, task: Task, n_cells: int) -> str:
    words = '; '.join(f'"{w}": {d}' for w, d in task.words.items())
    example = ', '.join(f'"{i}": "<word>"' for i in range(1, n_cells + 1))
    hint = f' {task.hint}' if task.hint else ''
    return (
        f'This image is a contact sheet of {n_cells} photos, numbered 1 to {n_cells} (the number is in the '
        f'top-left corner of each cell). Question: {task.question} Answer for every cell with exactly one '
        f'word from this list. {words}.{hint} Judge only what is visible. Reply with only this JSON object '
        f'and nothing else: {{"sheet": "{sid}", "cells": {{{example}}}}}'
    )


def brief(run: str) -> str:
    lines = [
        f'# Judge brief ({run})',
        '',
        (
            'You get contact sheets in `pending/`: `<sheet>.png` and `<sheet>.prompt.txt`. Each sheet is a '
            'grid of numbered photos. Look at the picture, read the prompt, and answer for every numbered '
            'cell.'
        ),
        '',
        (
            "Rules: judge only what you can see; one word per cell from the fixed list in that sheet's "
            'prompt; never guess a word that is not on the list; answer every cell; work alone and do not '
            "look at any other judge's answers."
        ),
        '',
        'Reply format, saved as `verdicts/<sheet>.json` (one JSON object, nothing else):',
        '',
        '```json',
        '{"sheet": "<sheet id>", "cells": {"1": "<word>", "2": "<word>"}}',
        '```',
        '',
    ]
    for name in RUN_TASKS[run]:
        task = TASKS[name]
        lines += [f'## {task.question}', '']
        lines += [f'- `{w}`: {d}' for w, d in task.words.items()]
        if task.hint:
            lines += ['', task.hint]
        lines.append('')
    lines += [
        "Different sheets of a run may carry different questions; each sheet's prompt states its own.",
        '',
    ]
    return '\n'.join(lines)


def write_sheets(
    run: str,
    candidates: Sequence[Candidate],
    out: Path,
    key_path: Path,
    *,
    seed: int,
    per_sheet: int = GRID[0] * GRID[1],
) -> dict[str, Any]:
    """Sheets and prompts into ``out``; the key (cells to photo ids) alone to ``key_path``."""
    if key_path.resolve().is_relative_to(out.resolve()):
        raise ValueError(f'the key {key_path} must stay outside the judge folder {out}')
    pending = out / 'pending'
    pending.mkdir(parents=True, exist_ok=True)
    (out / 'verdicts').mkdir(exist_ok=True)
    sheets: dict[str, Any] = {}
    missing: list[dict[str, str]] = []
    for task_name in RUN_TASKS[run]:
        task = TASKS[task_name]
        mine = sorted((c for c in candidates if c.task == task_name), key=lambda c: c.id)
        random.Random(f'{seed}|{task_name}').shuffle(mine)
        members: list[tuple[Candidate, bytes]] = []
        for c in mine:
            data = _read_image(c.path)
            if data is None:
                missing.append({'id': c.id, 'path': str(c.path), 'task': task_name})
            else:
                members.append((c, data))
        for index, start in enumerate(range(0, len(members), per_sheet)):
            chunk = members[start : start + per_sheet]
            sid = sheet_id(run, seed, task_name, index)
            by_id = {c.id: c for c, _ in chunk}
            sheet = build_cluster_sheet(
                [SheetMember(c.id, data) for c, data in chunk],
                sheet_id=sid,
                seed=seed,
                kind=task_name,
                grid=GRID,
                thumb_px=THUMB_PX,
            )
            (pending / f'{sid}.png').write_bytes(sheet.png)
            (pending / f'{sid}.prompt.txt').write_text(prompt(sid, task, len(chunk)) + '\n')
            sheets[sid] = {
                'task': task_name,
                'png_sha256': sheet.manifest['png_sha256'],
                'cells': {
                    str(cell['cell']): {
                        'id': cell['item_id'],
                        'path': str(by_id[cell['item_id']].path),
                    }
                    for cell in sheet.manifest['cells']
                },
            }
    (out / 'JUDGE_BRIEF.md').write_text(brief(run))
    key = {'schema': KEY_SCHEMA, 'run': run, 'seed': seed, 'sheets': sheets, 'missing': missing}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=1, sort_keys=True))
    return key


# ------------------------------------------------------------------ merge


def _parse_answer(text: str) -> Any:
    body = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    return json.loads(body)


def read_judge(
    judge_dir: Path, key: Mapping[str, Any]
) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    """``{sheet: {cell: word}}`` of the valid answers and the problems found (never guessed away)."""
    root = judge_dir / 'verdicts' if (judge_dir / 'verdicts').is_dir() else judge_dir
    answers: dict[str, dict[str, str]] = {}
    problems: list[dict[str, str]] = []
    for sid, sheet in key['sheets'].items():
        words = TASKS[sheet['task']].words
        file = root / f'{sid}.json'
        if not file.is_file():
            problems.append({'sheet': sid, 'problem': 'no answer file'})
            continue
        try:
            doc = _parse_answer(file.read_text())
            cells = doc['cells']
            same_sheet = doc.get('sheet') == sid
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            problems.append({'sheet': sid, 'problem': 'answer is not {"sheet", "cells"} JSON'})
            continue
        if not same_sheet:
            problems.append({'sheet': sid, 'problem': 'answer names another sheet'})
            continue
        got: dict[str, str] = {}
        for cell in sheet['cells']:
            word = cells.get(cell) if isinstance(cells, dict) else None
            if word in words:
                got[cell] = word
            else:
                problems.append({'sheet': sid, 'cell': cell, 'problem': f'invalid word {word!r}'})
        answers[sid] = got
    return answers, problems


def _stats(a: Sequence[str], b: Sequence[str], total: int) -> dict[str, Any]:
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    return {
        'photos': total,
        'both_answered': len(a),
        'agreed': agree,
        'observed_agreement': agree / len(a) if a else None,
        'cohens_kappa': cohens_kappa(list(a), list(b)) if a else None,
    }


def merge(
    key: Mapping[str, Any],
    answers_a: Mapping[str, Mapping[str, str]],
    answers_b: Mapping[str, Mapping[str, str]],
    settled: Mapping[str, str],
) -> dict[str, Any]:
    """Per-photo outcome and agreement stats; an unanswered or differing photo waits for ``settled``."""
    known = {
        cell['id']: TASKS[s['task']] for s in key['sheets'].values() for cell in s['cells'].values()
    }
    for pid, word in settled.items():
        if pid not in known:
            raise ValueError(f'{pid}: settled, but not a photo of this run')
        if word not in known[pid].words:
            raise ValueError(
                f'{pid}: settled word {word!r} is not one of {sorted(known[pid].words)}'
            )
    final: dict[str, dict[str, str]] = {t: {} for t in RUN_TASKS[key['run']]}
    disagreements: list[dict[str, Any]] = []
    pairs: dict[str, tuple[list[str], list[str]]] = {t: ([], []) for t in final}
    totals = dict.fromkeys(final, 0)
    for sid, sheet in sorted(key['sheets'].items()):
        task = sheet['task']
        for cell, info in sorted(sheet['cells'].items(), key=lambda kv: int(kv[0])):
            pid = info['id']
            wa, wb = answers_a.get(sid, {}).get(cell), answers_b.get(sid, {}).get(cell)
            totals[task] += 1
            if wa is not None and wb is not None:
                pairs[task][0].append(wa)
                pairs[task][1].append(wb)
            if pid in settled:
                final[task][pid] = settled[pid]
            elif wa is not None and wa == wb:
                final[task][pid] = wa
            else:
                disagreements.append(
                    {'task': task, 'sheet': sid, 'cell': cell, 'id': pid, 'path': info['path'],
                     'judge_a': wa, 'judge_b': wb}
                )  # fmt: skip
    return {
        'final': final,
        'disagreements': disagreements,
        'stats': {t: {**_stats(*pairs[t], totals[t]), 'settled': sum(p in settled for p in final[t]),
                      'unsettled': sum(d['task'] == t for d in disagreements)} for t in final},
    }  # fmt: skip


def verdict_files(run: str, final: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """The JSON files the run's ``rows`` command reads, by file name."""
    if run == 'rq8':
        return {'verdicts.json': dict(final['whiteboard_slide'])}
    return {
        'verdicts.json': dict(final['screenshot_negatives']),
        'kinds.json': {
            pid: w for pid, w in final['screenshot_kinds'].items() if w in SCREENSHOT_KINDS
        },
        'excluded.json': sorted(
            pid for pid, w in final['screenshot_kinds'].items() if w == 'not_screenshot'
        ),
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _cmd_sheets(args: argparse.Namespace) -> int:
    if args.run == 'rq8':
        found = rq8_candidates(
            args.oi_pin or fit.default_path('oi_pin'), args.oi_dir or fit.default_path('oi_dir')
        )
    else:
        found = rq10_candidates(
            args.oi_pin or fit.default_path('oi_pin'),
            args.oi_dir or fit.default_path('oi_dir'),
            args.judged_truth or fit.default_path('judged_truth'),
            args.truth_oi_dir or fit.default_path('truth_oi_dir'),
        )
    key = write_sheets(
        args.run, found, args.out, args.key, seed=args.seed, per_sheet=args.per_sheet
    )
    per_task: dict[str, dict[str, int]] = {}
    for s in key['sheets'].values():
        t = per_task.setdefault(s['task'], {'sheets': 0, 'photos': 0, 'missing': 0})
        t['sheets'] += 1
        t['photos'] += len(s['cells'])
    for m in key['missing']:
        per_task.setdefault(m['task'], {'sheets': 0, 'photos': 0, 'missing': 0})['missing'] += 1
    sys.stdout.write(json.dumps(per_task, indent=1) + f'\nkey at {args.key}\n')
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    key = _read_json(args.key)
    if key.get('run') != args.run:
        raise SystemExit(f'{args.key} is the key of run {key.get("run")!r}, not {args.run!r}')
    answers_a, problems_a = read_judge(args.judge_a, key)
    answers_b, problems_b = read_judge(args.judge_b, key)
    settled = _read_json(args.settled) if args.settled else {}
    result = merge(key, answers_a, answers_b, settled)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, doc in verdict_files(args.run, result['final']).items():
        (args.out / name).write_text(json.dumps(doc, indent=1, sort_keys=True))
    (args.out / 'disagreements.json').write_text(json.dumps(result['disagreements'], indent=1))
    report = {
        'run': args.run,
        'stats': result['stats'],
        'problems': {'judge_a': problems_a, 'judge_b': problems_b},
        'missing_photos': key['missing'],
    }
    (args.out / 'report.json').write_text(json.dumps(report, indent=1))
    sys.stdout.write(json.dumps(report['stats'], indent=1) + '\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser(
        'sheets', help='write the contact sheets, prompts and brief, and the private key'
    )
    s.add_argument('--run', choices=sorted(RUN_TASKS), required=True)
    s.add_argument('--out', type=Path, required=True, help='what the judges are given')
    s.add_argument('--key', type=Path, required=True, help='keep it away from the judges')
    s.add_argument('--seed', type=int, default=fit.SEED)
    s.add_argument('--per-sheet', type=int, default=GRID[0] * GRID[1])
    for name in ('oi-pin', 'oi-dir', 'judged-truth', 'truth-oi-dir'):
        s.add_argument(f'--{name}', type=Path)
    s.set_defaults(func=_cmd_sheets)
    m = sub.add_parser('merge', help='two judges and the settlements to the verdict files')
    m.add_argument('--run', choices=sorted(RUN_TASKS), required=True)
    m.add_argument('--key', type=Path, required=True)
    m.add_argument('--judge-a', type=Path, required=True)
    m.add_argument('--judge-b', type=Path, required=True)
    m.add_argument('--settled', type=Path, help='JSON {photo id: word} from the coordinator')
    m.add_argument('--out', type=Path, required=True)
    m.set_defaults(func=_cmd_merge)
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
