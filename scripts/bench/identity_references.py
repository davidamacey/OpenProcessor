"""Verified reference faces of the Commons identities, for the memories evaluation kit.

The memories gate maps each excluded Commons identity to the person the product made of its face, and the
placed-suspect sheets show a judge that identity's face. Both rest on one question: which face in the identity's
Commons photos is the identity? A guess is wrong too often (a Commons folder can hold another person's photos, or
buildings and memorabilia with a bystander's face), so the kit never guesses silently:

* ``propose`` finds the face most of the identity's own photos hold (the majority face cluster, linked at
  ``GROUPING_FLOOR``) and checks it against evidence a reader can verify: at least ``MIN_TITLE_SUPPORT`` of the
  photos that hold it must have a Commons title (``labels.jsonl`` ``file_page``) that names the identity, and it must be in at least ``MIN_SHARE`` of
  the identity's photos that show a face. A proposal that fails either is ``weak``.
* a judge looks at the review sheet of each proposal (the reference face and the faces linked to it, each under its
  Commons title) and answers ``verified``, ``mixed`` (the crops are different people) or ``wrong_person``.
* ``validate`` writes the verified identities into the curated file (``identity_references.json``): identity, the
  stored extraction's photo ``path``, the face ``box``, who verified it and when. A weak proposal is written only
  with an ``override`` sentence saying why it is right anyway.
* the gate reads only that file (``boxes_by_references``). An identity with no entry, or whose entry matches no
  detected face, is refused by name: it is not excluded and its row is not scored.

The review sheets, the validator and the work-folder stamp are in ``identity_references_review.py`` (the commands and
the judge step are documented there).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import exclusion_truth as et
from src.domain.person_identity import GROUPING_FLOOR


if TYPE_CHECKING:
    from collections.abc import Iterable


REF_MIN_SCORE = 0.7  # the person gate's detector score: a reference face must be a good one
MIN_REF_IOU = 0.5  # a curated box must overlap a detected face this much
MIN_TITLE_SUPPORT = (
    1  # linked photos whose Commons title names the identity (a title often names nobody)
)
MIN_SHARE = 0.5  # share of the identity's photos with a face that hold the reference face
MIN_NAME_TOKEN = 3  # shorter parts of a name ("de", "da") are not evidence
# Words a title shares with other people of the same rank or office.
GENERIC_NAME_WORDS = frozenset(
    [
        'queen',
        'king',
        'prince',
        'princess',
        'crown',
        'president',
        'prime',
        'minister',
        'saint',
        'sir',
        'dame',
        'lord',
        'lady',
        'the',
        'and',
        'von',
        'van',
        'der',
        'den',
        'del',
        'jr',
        'sr',
    ]
)
SHEET_FACES = 8  # crops on a review sheet: the reference and the linked faces most like it
VERDICTS = ('verified', 'mixed', 'wrong_person', 'not_shown')
QUESTION = (
    'The first crop (REFERENCE) is the proposed face of the identity; the others are faces linked to it. '
    'verified: every crop shows one and the same person, clearly. mixed: the crops show different people. '
    'wrong_person: the reference is not a face, or is a different person from most of the crops. '
    "not_shown: the identity's photos do not show the person at all (buildings, artworks, memorabilia, "
    'another person throughout); then also write a one-sentence reason.'
)
CURATED_VERSION = 1


class ReferencesError(ValueError):
    """The curated file or a reference in it cannot be used; the message says which and why."""


@dataclass(frozen=True)
class Reference:
    """One verified reference face: ``path`` is the photo's ``file`` in the stored extraction.

    An identity whose photos do not show the person has ``not_shown`` (the reason) and no face: it is refused
    on purpose, with that reason."""

    identity: str
    path: str | None
    box: tuple[float, float, float, float] | None
    verified_by: str
    verified_on: str
    note: str | None = None
    not_shown: str | None = None


@dataclass
class Proposal:
    """The majority face of an identity and the evidence for or against it."""

    identity: str
    path: str
    box: list[float]
    linked: int
    with_faces: int
    photos: int
    title_support: int
    weak: list[str] = field(default_factory=list)
    linked_paths: list[str] = field(default_factory=list)
    linked_boxes: list[list[float]] = field(default_factory=list)
    linked_titles: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ the curated file


def _box_problem(box: Any) -> str | None:
    if (
        not isinstance(box, list)
        or len(box) != 4
        or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in box)
        or not (0.0 <= box[0] < box[2] <= 1.0 and 0.0 <= box[1] < box[3] <= 1.0)
    ):
        return 'box must be [x1, y1, x2, y2] inside 0..1, left of right and top of bottom'
    return None


def _entry_head(entry: Any, number: int) -> tuple[tuple[str, str, str, str] | None, str | None]:
    """(identity, verified_by, verified_on, where) of an entry, or the problem with its common fields."""
    where = f'entry {number}'
    if not isinstance(entry, dict):
        return None, f'{where}: not an object'
    who, by = entry.get('identity'), entry.get('verified_by')
    if not isinstance(who, str) or not who.strip():
        return None, f'{where}: identity is missing'
    where = f'{where} ({who})'
    if not isinstance(by, str) or not by.strip():
        return None, f'{where}: verified_by is missing; nobody vouched for this entry'
    try:
        date.fromisoformat(str(entry.get('verified_on')))
    except ValueError:
        return None, f'{where}: verified_on must be a date (YYYY-MM-DD)'
    return (who, by, str(entry['verified_on']), where), None


def _problem(entry: Any, number: int) -> tuple[Reference | None, str | None]:
    head, problem = _entry_head(entry, number)
    if head is None:
        return None, problem
    who, by, on, where = head
    note, path, box = entry.get('note'), entry.get('path'), entry.get('box')
    if 'not_shown' in entry:
        reason = entry['not_shown']
        if not isinstance(reason, str) or not reason.strip():
            return None, f'{where}: not_shown needs a reason sentence'
        if path or box:
            return None, f'{where}: an identity that is not shown has no path or box'
        return Reference(who, None, None, by, on, note, reason.strip()), None
    if not isinstance(path, str) or not path:
        return None, f'{where}: path (the photo in the stored extraction) is missing'
    if (problem := _box_problem(box)) or not isinstance(box, list):
        return None, f'{where}: {problem}'
    return Reference(who, path, (box[0], box[1], box[2], box[3]), by, on, note), None


def load(path: Path) -> dict[str, Reference]:
    """The curated references by identity; every problem of the file in one error."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as bad:
        raise ReferencesError(f'{path}: cannot be read as the curated references ({bad})') from bad
    entries = doc.get('references') if isinstance(doc, dict) else None
    if not isinstance(entries, list):
        raise ReferencesError(f'{path}: needs a "references" list')
    found: dict[str, Reference] = {}
    problems: list[str] = []
    for number, entry in enumerate(entries, start=1):
        ref, problem = _problem(entry, number)
        if problem:
            problems.append(problem)
        elif ref is not None and ref.identity in found:
            problems.append(f'{ref.identity} is listed twice')
        elif ref is not None:
            found[ref.identity] = ref
    if problems:
        raise ReferencesError(f'{path}: ' + '; '.join(problems))
    return found


def dump(references: Iterable[Reference], path: Path) -> None:
    rows = [
        {
            'identity': r.identity,
            **(
                {'not_shown': r.not_shown}
                if r.not_shown
                else {'path': r.path, 'box': list(r.box or ())}
            ),
            'verified_by': r.verified_by,
            'verified_on': r.verified_on,
            **({'note': r.note} if r.note else {}),
        }
        for r in sorted(references, key=lambda r: r.identity)
    ]
    path.write_text(json.dumps({'version': CURATED_VERSION, 'references': rows}, indent=2) + '\n')


# ------------------------------------------------------------------ the stored extraction


@dataclass
class Extraction:
    unit: np.ndarray
    score: np.ndarray
    box: np.ndarray
    rows_of: dict[str, list[int]]
    identity_of: dict[str, str]


def read_extraction(faces_file: Path) -> Extraction:
    z = np.load(faces_file)
    emb = z['emb'].astype(np.float32)
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    files = [str(f) for f in z['files']]
    rows_of: dict[str, list[int]] = {f: [] for f in files}
    for row, image in enumerate(z['face_img']):
        rows_of[files[int(image)]].append(row)
    identity_of = {f: str(who) for f, who in zip(files, z['identity'], strict=True)}
    return Extraction(unit, z['score'], z['box'], rows_of, identity_of)


def majority_face(found: dict[str, list[int]], ext: Extraction) -> int | None:
    """The detected face of the identity that most of its photos hold: the row whose embedding is linked
    (``GROUPING_FLOOR``) to a face of the most photos; the highest mean best match among equals. Only faces
    a reference may be (``REF_MIN_SCORE``) can be it."""
    candidates = [r for rows in found.values() for r in rows if ext.score[r] >= REF_MIN_SCORE]

    def fit(row: int) -> tuple[int, float]:
        best = [
            max((float(ext.unit[row] @ ext.unit[r]) for r in rows), default=-1.0)
            for rows in found.values()
        ]
        return sum(b >= GROUPING_FLOOR for b in best), sum(best) / len(best)

    return max(candidates, key=fit, default=None)


def _tokens(text: str) -> list[str]:
    plain = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    return re.findall(r'[a-z0-9]+', plain.lower())


def title_names(title: str, identity: str) -> bool:
    """Whether a Commons file title holds a distinctive part of the identity's name (not a rank or an office)."""
    wanted = {
        t for t in _tokens(identity) if len(t) >= MIN_NAME_TOKEN and t not in GENERIC_NAME_WORDS
    }
    return bool(wanted & set(_tokens(title)))


def commons_titles(labels_file: Path) -> dict[str, str]:
    """The Commons file title of each photo by its ``path``, from ``labels.jsonl``'s ``file_page`` URL.

    The stored file names are numbers and the folder is the identity's own category, so neither is evidence of
    who is in the photo; the title the uploader gave the file is."""
    out: dict[str, str] = {}
    for line in labels_file.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        page = row.get('file_page') or ''
        name = unquote(page.rsplit('/wiki/File:', 1)[1]) if '/wiki/File:' in page else ''
        out[row['path']] = re.sub(r'\.[A-Za-z0-9]+$', '', name).replace('_', ' ')
    return out


def _best_match(ext: Extraction, row: int, rows: list[int]) -> tuple[float, int | None]:
    fits = [(float(ext.unit[row] @ ext.unit[r]), r) for r in rows]
    return max(fits, default=(-1.0, None))


def propose(faces_file: Path, identities: Iterable[str], titles: dict[str, str]) -> list[Proposal]:
    """The majority face of each identity, over all of its photos in the extraction, with its evidence.

    ``titles`` are the Commons titles by photo path (``commons_titles``); a photo with none names nobody."""
    ext = read_extraction(faces_file)
    out: list[Proposal] = []
    for who in sorted(set(identities)):
        found = {f: rows for f, rows in ext.rows_of.items() if ext.identity_of[f] == who}
        row = majority_face(found, ext)
        if row is None:
            continue
        mine = {f: _best_match(ext, row, rows) for f, rows in found.items()}
        linked = sorted(f for f, (sim, _) in mine.items() if sim >= GROUPING_FLOOR)
        home = next(f for f in linked if row in found[f])
        ordered = [home, *(f for f in linked if f != home)]
        with_faces = sum(bool(rows) for rows in found.values())
        support = sum(title_names(titles.get(f, ''), who) for f in linked)
        weak: list[str] = []
        if support < MIN_TITLE_SUPPORT:
            weak.append(
                f'no Commons title of the {len(linked)} photos that hold this face names {who}'
            )
        if with_faces and len(linked) / with_faces < MIN_SHARE:
            weak.append(
                f'the face is in {len(linked)} of the {with_faces} photos with a face '
                f'(under {MIN_SHARE:.0%})'
            )
        out.append(
            Proposal(
                who,
                home,
                [float(v) for v in ext.box[row]],
                len(linked),
                with_faces,
                len(found),
                support,
                weak,
                ordered,
                [[float(v) for v in ext.box[row if f == home else mine[f][1]]] for f in ordered],
                [titles.get(f, '') for f in ordered],
            )
        )
    return out


# ------------------------------------------------------------------ the gate: curated references only


def _reference_row(ext: Extraction, ref: Reference) -> tuple[int | None, str | None]:
    if ref.not_shown:
        return None, f'not shown: {ref.not_shown}'
    path, box = ref.path, ref.box
    if path is None or box is None:
        return None, f'the reference of {ref.identity} has no face'
    rows = ext.rows_of.get(path)
    if rows is None:
        return None, f'the reference photo {path} is not in the stored extraction'
    best = max(rows, key=lambda r: et.iou(ext.box[r].tolist(), box), default=None)
    if best is None or et.iou(ext.box[best].tolist(), box) < MIN_REF_IOU:
        return None, f'the reference box matches no detected face in {path}'
    if ext.score[best] < REF_MIN_SCORE:
        return None, f'the reference face in {path} is below the detector score {REF_MIN_SCORE}'
    return best, None


def boxes_by_references(
    faces_file: Path, photos: list[dict[str, Any]], references: dict[str, Reference]
) -> tuple[dict[str, list[float] | None], dict[str, str]]:
    """Per manifest photo the box of its identity's own face, and the identities refused with the reason.

    The identity's face is the one of its curated reference; each photo's own face is the detection that looks
    most like it at ``GROUPING_FLOOR`` or better, ``None`` for a photo with no such detection (a turned face, no
    ``path``, no detection). An identity with no verified reference, or one that matches no detected face, is
    refused: all its boxes are ``None`` so nothing is mapped or scored from a guess."""
    ext = read_extraction(faces_file)
    out: dict[str, list[float] | None] = {}
    refused: dict[str, str] = {}
    for who in sorted({p['identity'] for p in photos if p.get('identity')}):
        mine = [p for p in photos if p.get('identity') == who]
        ref = references.get(who)
        row, why = (
            _reference_row(ext, ref)
            if ref is not None
            else (None, f'no verified reference for {who} in the curated file')
        )
        if why is not None:
            refused[who] = why
        for p in mine:
            fits = (
                [_best_match(ext, row, ext.rows_of.get(p.get('path') or '', []))]
                if row is not None
                else []
            )
            sim, found = max(fits, default=(-1.0, None))
            out[p['file']] = (
                [float(v) for v in ext.box[found]]
                if found is not None and sim >= GROUPING_FLOOR
                else None
            )
    return out, refused


# ------------------------------------------------------------------ what a prepared work folder carries


def stamp(manifest: dict[str, Any], references_file: Path, refused: dict[str, str]) -> None:
    """Record in ``manifest`` which curated file its main boxes came from and the identities it refused."""
    manifest['references'] = {
        'file': references_file.name,
        'sha256': hashlib.sha256(references_file.read_bytes()).hexdigest(),
        'refused': refused,
    }


def require_stamp(manifest: dict[str, Any]) -> dict[str, str]:
    """The refused identities of a manifest whose main boxes came from the curated references; a manifest
    with no such stamp (its boxes are the centre faces or a guess) is refused."""
    found = manifest.get('references')
    if not isinstance(found, dict) or not isinstance(found.get('refused'), dict):
        raise ReferencesError(
            'the manifest was not made from verified references: run identity_references_review.py '
            'apply (or --prepare with --references) before scoring'
        )
    return {str(who): str(why) for who, why in found['refused'].items()}


def require_references_file(manifest: dict[str, Any], references_file: Path) -> None:
    """Refuse a manifest stamped from another version of the curated file than ``references_file``: its
    refused list and boxes would not be the ones the file now holds."""
    found = manifest.get('references')
    wanted = hashlib.sha256(references_file.read_bytes()).hexdigest()
    if not isinstance(found, dict) or found.get('sha256') != wanted:
        raise ReferencesError(
            f'the manifest was made from another version of {references_file.name}: run '
            'identity_references_review.py apply (or --prepare) again before this step'
        )


def without_refused(photos: list[dict[str, Any]], refused: dict[str, str]) -> list[dict[str, Any]]:
    """The photos with an identity that has no verified reference no longer excluded: its row is not scored."""
    return [{**p, 'excluded': False} if p.get('identity') in refused else p for p in photos]
