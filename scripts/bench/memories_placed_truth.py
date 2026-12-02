"""Verified truth for the two leak rows of the memories evaluation (``library_eval_memories.py``).

A photo placed in a memory is only a SUSPECT, from the labels of the test library's manifest:

* ``excluded``: the photo is of an excluded identity (the main face box of the identity), or the product itself
  flags it (a covering rule, a face of an excluded person). It is a leak only when the excluded person's face is
  really in the photo;
* ``utility``: the photo carries an Open Images utility label (screenshot, document, receipt, whiteboard). Those
  labels only say the object appears somewhere in the scene, so they are not truth.

The run writes the placed suspects (``SUSPECTS_FILE`` in the work folder). ``suspects`` turns them into contact
sheets of ``PER_SHEET`` photos and ``template.jsonl``; a checker looks at each sheet and fills the template:

    excluded  ``status``: ``face`` (the excluded person's face is in the photo; ``pick`` may name the drawn face
              number), ``present_no_face`` (the person is there but no face shows: back turned, tiny) or
              ``absent`` (the person is not in the photo).
    utility   ``utility`` ``true`` or ``false`` by ``UTILITY_RULE``.

``validate`` checks the filled template against the placed suspects and writes the truth file the scoring reads
(``--placed-truth``). The statuses are the ones of ``exclusion_truth`` and the sheets are the pages of
``exclusion_truth_sheets``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.bench import exclusion_truth as et, exclusion_truth_sheets as sheets
from scripts.bench._eval_api import judge
from src.domain.person_identity import GROUPING_FLOOR


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from PIL import Image

    from scripts.bench._eval_api import Bar


EXCLUDED = 'excluded'
UTILITY = 'utility'
QUESTIONS = (EXCLUDED, UTILITY)
SUSPECTS_FILE = 'placed_suspects.json'
PER_SHEET = 6
SHEET_COLUMNS = 3
PROBLEMS_SHOWN = 20
UTILITY_RULE = (
    'utility true: the photo IS a screenshot, a screen capture, or a scanned or photographed document, '
    'receipt, form or whiteboard that fills most of the frame.\n'
    'utility false: an ordinary scene in which a screen or a sheet of paper only appears.\n'
)

Truth = dict[tuple[str, str], str | bool]  # (manifest file, question) -> status or utility


@dataclass(frozen=True)
class Suspect:
    """A placed photo a checker has to judge: ``placements`` is how many times memories placed it."""

    image_id: str
    file: str
    question: str
    placements: int


def write_suspects(work: Path, suspects: list[Suspect]) -> None:
    (work / SUSPECTS_FILE).write_text(json.dumps([asdict(s) for s in suspects]))


def read_suspects(work: Path) -> list[Suspect]:
    return [Suspect(**row) for row in json.loads((work / SUSPECTS_FILE).read_text())]


def _template_row(s: Suspect, sheet: str, number: int) -> dict[str, Any]:
    row: dict[str, Any] = {
        'file': s.file,
        'question': s.question,
        'sheet': sheet,
        'n': number,
        'placements': s.placements,
    }
    return row | ({'status': None, 'pick': None} if s.question == EXCLUDED else {'utility': None})


def _faces_of_photos(
    faces_file: Path, photos: list[dict[str, Any]]
) -> tuple[et.Candidates, dict[str, np.ndarray]]:
    """The detected faces and the unit main-face embedding of each manifest photo, found by its commons ``path``.

    A manifest of the held-out half holds only some images of an identity, so the extraction is read by path,
    not by the identity's image order."""
    z = np.load(faces_file)
    box, score, emb = z['box'], z['score'], z['emb'].astype(np.float32)
    files = [str(f) for f in z['files']]
    rows_of: dict[str, list[int]] = {}
    for row, image in enumerate(z['face_img']):
        rows_of.setdefault(files[int(image)], []).append(row)
    candidates: et.Candidates = {}
    vectors: dict[str, np.ndarray] = {}
    for p in photos:
        rows = rows_of.get(p.get('path') or '', [])
        candidates[p['file']] = [(tuple(float(v) for v in box[r]), float(score[r])) for r in rows]  # type: ignore[misc]
        if p.get('main_box') is not None and rows:
            best = max(rows, key=lambda r: et.iou(box[r], p['main_box']))
            vectors[p['file']] = emb[best] / (np.linalg.norm(emb[best]) or 1.0)
    return candidates, vectors


def reference_faces(
    suspects: list[Suspect], photos: list[dict[str, Any]], work: Path, faces_file: Path
) -> dict[str, tuple[str, list[Image.Image]]]:
    """Per excluded suspect: its identity (from the manifest) and ``STRIP_FACES`` clear faces of that identity.

    The faces are the ones ``exclusion_truth_sheets`` shows for its exclusion sheets (the identity's recorded main
    faces that look most alike), never from the suspect's own photo."""
    by_file = {p['file']: p for p in photos}
    wanted = [s for s in suspects if s.question == EXCLUDED and s.file in by_file]
    if not wanted:
        return {}
    candidates, vectors = _faces_of_photos(faces_file, photos)
    out: dict[str, tuple[str, list[Image.Image]]] = {}
    for s in wanted:
        who = by_file[s.file]['identity']
        mine = [p for p in photos if p['identity'] == who and p['file'] != s.file]
        out[s.file] = (
            who,
            sheets.clearest_faces(work, mine, candidates, sheets.STRIP_FACES, vectors),
        )
    return out


def _unit(emb: np.ndarray) -> np.ndarray:
    unit: np.ndarray = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return unit


def _reference_face(found: dict[str, list[int]], unit: np.ndarray, score: np.ndarray) -> int | None:
    """The detected face of the identity that most of its photos hold: the row whose embedding is linked
    (``GROUPING_FLOOR``) to a face of the most photos; the highest mean best match among equals. Only faces the
    reference sheets accept (``REF_MIN_SCORE``) can be it."""
    candidates = [r for rows in found.values() for r in rows if score[r] >= sheets.REF_MIN_SCORE]

    def fit(row: int) -> tuple[int, float]:
        best = [
            max((float(unit[row] @ unit[r]) for r in rows), default=-1.0) for rows in found.values()
        ]
        return sum(b >= GROUPING_FLOOR for b in best), sum(best) / len(best)

    return max(candidates, key=fit, default=None)


def identity_main_boxes(
    faces_file: Path, photos: list[dict[str, Any]]
) -> dict[str, list[float] | None]:
    """Per manifest photo, the box of its identity's own face, chosen by what the face looks like.

    The manifest's ``main_box`` is the detection nearest the photo's centre, which is a bystander's face in
    many photos. Here the identity's reference face is the face most of its photos hold (``_reference_face``,
    over every detection of the stored extraction, found by the photo's commons ``path``), and each photo's
    own face is the detection that looks most like it, at ``GROUPING_FLOOR`` or better. A photo with no such
    detection (a turned face, no ``path``, no detection) has ``None``: it has no face to vote with."""
    z = np.load(faces_file)
    unit, score, box = _unit(z['emb'].astype(np.float32)), z['score'], z['box']
    files = [str(f) for f in z['files']]
    rows_of: dict[str, list[int]] = {}
    for row, image in enumerate(z['face_img']):
        rows_of.setdefault(files[int(image)], []).append(row)
    out: dict[str, list[float] | None] = {}
    for who in sorted({p['identity'] for p in photos if p.get('identity')}):
        mine = [p for p in photos if p.get('identity') == who]
        found = {p['file']: rows_of.get(p.get('path') or '', []) for p in mine}
        reference = _reference_face(found, unit, score)
        for p in mine:
            fits = (
                [(float(unit[reference] @ unit[r]), r) for r in found[p['file']]]
                if reference is not None
                else []
            )
            top = max(fits, default=None)
            out[p['file']] = (
                [float(v) for v in box[top[1]]]
                if top is not None and top[0] >= GROUPING_FLOOR
                else None
            )
    return out


def write_sheets(
    suspects: list[Suspect],
    work: Path,
    faces: dict[str, list[tuple[et.Box, float]]],
    out: Path,
    per_sheet: int = PER_SHEET,
    references: dict[str, tuple[str, list[Image.Image]]] | None = None,
) -> dict[str, int]:
    """Write the sheets, ``template.jsonl`` and ``rules.txt`` into ``out``; the counts of what was written.

    ``faces`` are the detected faces to draw per manifest file (excluded suspects only; none for the rest).
    ``references`` maps an excluded suspect's file to its identity and that identity's reference faces, shown
    under its cell so the checker can tell whose face to look for."""
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    count = {'sheets': 0, EXCLUDED: 0, UTILITY: 0}
    for question in QUESTIONS:
        mine = [s for s in suspects if s.question == question]
        landed = sheets.write_pages(
            [(s.file, work / s.file, faces.get(s.file, [])) for s in mine],
            out,
            question,
            f'{question} suspects',
            per_sheet,
            SHEET_COLUMNS,
            strips={s.file: references[s.file] for s in mine if s.file in references}
            if question == EXCLUDED and references is not None
            else None,
        )
        count['sheets'] += len({sheet for sheet, _ in landed.values()})
        count[question] = len(mine)
        lines += [json.dumps(_template_row(s, *landed[s.file])) for s in mine]
    (out / 'template.jsonl').write_text('\n'.join(lines))
    (out / 'rules.txt').write_text(
        f"excluded status: {', '.join(et.EXCLUDED_STATUSES)} (face: the excluded person's own face is in the "
        'photo; pick = the number of that drawn face)\n' + UTILITY_RULE
    )
    return count


def _judge_excluded(row: dict[str, Any], where: str) -> tuple[str | None, str | None]:
    status, pick = row.get('status'), row.get('pick')
    if status not in et.EXCLUDED_STATUSES:
        return None, f'{where}: status must be one of {", ".join(et.EXCLUDED_STATUSES)}'
    if pick is not None and (
        status != et.FACE or isinstance(pick, bool) or not isinstance(pick, int) or pick < 1
    ):
        return None, f'{where}: pick is the number (1 or more) of the face, and only for a face'
    return str(status), None


def parse(lines: list[dict[str, Any]]) -> tuple[Truth, list[dict[str, Any]], list[str]]:
    """The judgements of filled template lines, the lines in their final form and every problem."""
    truth: Truth = {}
    final: list[dict[str, Any]] = []
    problems: list[str] = []
    for number, row in enumerate(lines, start=1):
        where = f'line {number}'
        name, question = row.get('file'), row.get('question')
        if not isinstance(name, str) or question not in QUESTIONS:
            problems.append(f'{where}: needs a file and a question ({" or ".join(QUESTIONS)})')
            continue
        if (name, question) in truth:
            problems.append(f'{where}: {name} is judged twice for {question}')
            continue
        value: str | bool | None
        if question == EXCLUDED:
            value, problem = _judge_excluded(row, where)
            kept: dict[str, Any] = {'status': value, 'pick': row.get('pick')}
        else:
            value = row.get('utility')
            problem = None if isinstance(value, bool) else f'{where}: utility must be true or false'
            kept = {'utility': value}
        if problem:
            problems.append(problem)
        elif value is not None:
            truth[(name, question)] = value
            final.append({'file': name, 'question': question, **kept})
    return truth, final, problems


def coverage_problems(truth: Truth, suspects: list[Suspect]) -> list[str]:
    """A suspect with no judgement, and a judgement of a photo that is no suspect."""
    wanted = {(s.file, s.question) for s in suspects}
    problems = [
        f'{s.file} ({s.question}) has no line'
        for s in suspects
        if (s.file, s.question) not in truth
    ]
    problems += [
        f'{f} ({q}) is not a placed suspect' for f, q in sorted(truth) if (f, q) not in wanted
    ]
    return problems


def load(path: Path) -> Truth:
    """The truth of a validated file; ``TruthError`` when a line is not valid."""
    truth, _, problems = parse(et.read_lines(path))
    if problems:
        raise et.TruthError(problems)
    return truth


def tally(suspects: list[Suspect], truth: Truth) -> dict[str, dict[str, int]]:
    """Per question: the suspects and how the checker judged them (``utility`` as ``true``/``false``)."""
    out: dict[str, dict[str, int]] = {EXCLUDED: {}, UTILITY: {}}
    for s in suspects:
        value = truth.get((s.file, s.question))
        if value is None:
            continue
        key = str(value).lower() if s.question == UTILITY else str(value)
        out[s.question][key] = out[s.question].get(key, 0) + 1
    for question in QUESTIONS:
        out[question]['suspects'] = sum(s.question == question for s in suspects)
    return out


def validate(work: Path, filled: Path, out: Path | None) -> tuple[int, list[str]]:
    """Check a filled template against the placed suspects; write the truth file to ``out`` when valid.

    Returns the exit code and the lines to print (the problems or the tally)."""
    suspects = read_suspects(work)
    truth, final, problems = parse(et.read_lines(filled))
    if not problems:  # a line that is not a judgement would show up again as a suspect with no line
        problems = coverage_problems(truth, suspects)
    if problems:
        shown = [f'{len(problems)} problems; first {PROBLEMS_SHOWN}:']
        return 1, shown + [f'  {p}' for p in problems[:PROBLEMS_SHOWN]]
    if out:
        out.write_text('\n'.join(json.dumps(r) for r in final))
    return 0, [json.dumps(tally(suspects, truth))]


def verified_row(
    bar: Bar,
    suspects: list[Suspect],
    truth: Truth | None,
    placed: int,
    memories: int,
    direct_hits: int,
    is_hit: Callable[[str | bool], bool],
) -> dict[str, Any]:
    """The bar's row from the suspects' verified truth.

    A leak counts only when ``is_hit`` says the judgement is one; ``direct_hits`` are placements of photos
    outside the manifest that the product itself flags (nobody can judge them, so they count). A suspect with
    no judgement makes the row ``unverified`` (no verdict, never a pass). Without suspects there is nothing to
    judge. The judged counts sit beside the row."""
    known = truth or {}
    missing = [s for s in suspects if (s.file, s.question) not in known]
    if missing:
        return {
            'bar': bar.name,
            'verdict': 'unverified',
            'reason': f'no verified truth for {len(missing)} suspects',
        }
    hits = direct_hits + sum(s.placements for s in suspects if is_hit(known[(s.file, s.question)]))
    row = judge(bar, hits, placed, memories)
    row['judged'] = tally(suspects, known)[suspects[0].question] if suspects else {'suspects': 0}
    return row
