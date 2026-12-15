#!/usr/bin/env python3
"""Exclusion evaluation of the photo library (phase P2b, lane L-B4): recall, false exclusion, the fit.

Three modes (spec: ``20_p2b_curate.md`` section 11):

    # CPU only, no project: fit t_exclude, t_strict and the context-link margin on training identities,
    # with detections of a set that holds none of them (WIDER Face) as junk negatives
    python -I scripts/bench/library_eval_exclusion.py --fit --face-model <name> \
        --set lfw=<lfw.npz> --junk <widerface.npz> [--seed 0]

    # write the test library: copies of held-out identities with capture times, into --work
    python -I scripts/bench/library_eval_exclusion.py --prepare --work <dir> --images <commons dir> \
        --set commons=<commons_faces.npz> --references <identity_references.json> [--seed 0]

    # score against a running API (ingests the copies first when the manifest has no image ids)
    python -I scripts/bench/library_eval_exclusion.py --project <slug> --work <dir> --truth <truth.jsonl> \
        [--api http://localhost:4603] [--ingest-root <path of --work seen by the API>]

Each ``--set`` is the stored answer of ``POST /faces/recognize`` for a labelled set (see
``library_eval_people.py``). Identities are split by the people evaluation's own rule
(``heldout.fit_mask``, same seed): the fit reads the fit half only; ``--prepare`` and the scoring use
the other half, whose identities the fit never saw. Half of the held-out identities are excluded
(``POST {L}/exclusions``, a ``person`` rule at ``block``); the photos of the others are the control
that measures false exclusion.

``--prepare`` records, per photo, its Commons ``path`` and the face of its identity's curated reference
(``identity_references.py``) as ``main_box``, never the face nearest the centre, and stamps the manifest with
the references file's hash and the identities it refused (no verified reference, or the photos do not show the
person). Scoring refuses a manifest without the stamp (exit 8); a refused identity is not excluded and its
photos are scored as ordinary kept photos; its name and reason are in ``identities_refused``.

Known limit: the eligibility cut (``identity_eligibility``) still reads the face nearest the centre
(``photo_records``). That only changes which identities enter the sample, never a score; scoring and the
reference strips read the curated references only.

Scoring needs the truth file (``--truth``, schema in ``exclusion_truth.py``, made with
``exclusion_truth_sheets.py``): what each photo really shows. Without it the run is refused (exit 8): the
face nearest the photo centre is not the identity's face, so it is no basis for a bar. The person of an
identity is every person its own face is linked to at least ``MIN_PERSON_FACES`` times (the served face at
the truth face box votes; bystanders never do, so a bystander's cluster cannot qualify): one identity that
appears as two clusters gets a rule for each, as a user would exclude both in People. An identity with no
such person cannot be excluded by anyone: it gets no rule, is listed with its votes
(``identities_not_grouped``) and its photos count as ordinary kept photos. Fewer than
``MIN_EXCLUDED_SCORED`` identities with a person refuses the run (exit 8, a sentence naming both counts).
The result reports per identity how its faces split (``identity_persons``) and its number of rules
(``rules_per_identity``), because the sweep must recover the identity's faces outside the persons. Recall counts only photos whose truth is ``face``: the
clear-face class is the identity's own face passing the person gate (``passes_gate``, at least 40 px), the
visible class every ``face`` photo; ``present_no_face`` photos go to ``recall_no_visible_face`` and
``absent`` photos are left out and counted. A photo of a kept identity that an excluded identity truly
appears in is no false exclusion by that identity's rule. False exclusion is reported over all rules (the
bar) and per rule (mean and maximum; the maximum is its own bar, ``FALSE_EXCLUSION_PER_RULE``). A manifest
without main face boxes is refused: re-run ``--prepare``. Only counts and rates are printed, never a file
name or an id; the file names of hidden photos of kept identities go to ``<work>/hidden_kept.txt``.

Registered before any score (bars are never moved). Every bar passes only when the point estimate and
the one-sided 95 % Clopper-Pearson bound both pass (``_eval_stats``). A sample below its minimum
stops the run (exit 3); a missed bar exits 1.

Lane L-B5's bar (body link, merges only if it passes): false candidates among the photos it adds at
most 1 in 10 (point and one-sided 95 % bound), on at least 100 added photos. The card names no number
for the added recall, so it is reported (``recall_no_visible_face``), not judged. The scoring of the
body link is the scoring command's ``--body-link``: it turns the library setting on, sweeps, reads each
rule's candidates and judges the photos whose only evidence is ``body``; the added recall is reported.
The body link needs a fitted cut first (``library_fit_body_cut.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.bench._exclusion_fit as fit
import scripts.bench.identity_references as refs
import scripts.bench.library_eval_people as people
import scripts.research.face_grouping.heldout as ho
from scripts.bench._eval_api import (
    Api,
    Bar,
    HttpApi,
    Reader,
    exit_code,
    group_people,
    ingest,
    judge,
    paged,
    refuse,
    report_ingest_failures,
    wait_job,
    write_exif_time,
)
from scripts.bench._eval_stats import rate, wilson
from scripts.bench.exclusion_truth import (
    ABSENT,
    FACE,
    PRESENT_NO_FACE,
    Truth,
    TruthError,
    iou,
    load_truth,
    oriented_size,
)
from scripts.lib import api_auth
from scripts.research.face_grouping import face_table as ft
from src.domain.exclusion_person_score import person_centre
from src.domain.person_identity import GROUPING_FLOOR, MIN_PERSON_FACES, passes_gate


# The clear-face class is the identity's own face passing the person gate (``passes_gate``: score and at
# least 40 px on the longest side), judged on the truth file's face, not on the face nearest the centre.
RECALL_CLEAR_FACE = Bar('recall_face_side_40px', 0.99, 0.98, 'lower', 500, 20)
RECALL_ANY_FACE = Bar('recall_any_visible_face', 0.95, 0.935, 'lower', 1_000)
FALSE_EXCLUSION = Bar('false_exclusion_other_photos', 0.05, 0.06, 'upper', 2_000)
# One person at a time (the owner's single-exclusion case): the worst rule's false rate over the photos of
# kept identities. PROPOSED, to be confirmed: the measured worst rule is 0.0346 (a person whose own faces
# are masked), the mean 0.0022; 0.01 is 5,000 photos hidden for one person in a library of 500,000.
FALSE_EXCLUSION_PER_RULE = Bar('false_exclusion_per_rule_max', 0.01, 0.02, 'upper', 1_000)
# Lane L-B5 (body link, merges only if it passes): of the photos only the body link proposed, at most
# 1 in 10 is not a photo of the rule's own identity; point and one-sided 95 % bound, at least 100 photos.
BODY_FALSE_CANDIDATES = Bar('body_link_false_candidates', 0.10, 0.10, 'upper', 100)
# Excluded-identity photos in created outputs: 0 of every seeded photo; measured by the memories
# evaluation (lane L-C5), not here.

# The fit (``fit_thresholds``): cosines tried for t_exclude, the cosines t_strict is picked from, the
# context margin (kept: its cost needs real shared events to measure) and the number of person rules a
# photo is hidden by in the false-exclusion count (the 26 Nov gate row had 34 rules).
EXCLUDE_GRID = tuple(round(0.20 + 0.01 * i, 2) for i in range(41))
STRICT_GRID = tuple(round(0.30 + 0.01 * i, 2) for i in range(61))
CONTEXT_MARGIN = 0.04
FIT_RULES = 34
EVENT_SIZE = 8  # photos of one identity written into one made-up event
EVENT_GAP_MINUTES = 3  # minutes between the photos of an event
EVENT_SPACING_DAYS = 2  # days between events
FIRST_EVENT = '2019-01-05 10:00:00'
# A kept identity's photos are taken in the same events as an excluded identity's, this long after its
# photo of the same slot: the exclusion's context link (a photo within 10 minutes of one of the person's own)
# is only measured when other people's photos sit in those windows, as at a real party.
SHARED_EVENT_OFFSET_SECONDS = 60

# An identity can become a person only with enough gated faces to leave room for losses (twice the
# group size) and a linked group of at least the group size; the rest cannot be scored as a person.
MIN_GATED_FACES = 2 * MIN_PERSON_FACES
# The person of an identity is the one its main faces vote for (a photo votes with the served face that
# matches the identity's main face; bystanders never vote), with at least MIN_PERSON_FACES votes and a
# runner-up under this share of the winner's votes: a near-tie is a guess, not a person. A split or
# unassigned share of the main faces is what the sweep must recover; the recall bars score it.
MAX_RUNNER_UP_SHARE = 0.9
# Excluded identities that must have a person for the run to be scored. An identity with no person after a
# full grouping run is not excluded (nobody could exclude it) and is listed, not scored; grouping quality is
# measured by the people rows. The Wilson upper bound of "no excluded photo leaks" at this many identities
# is printed with the result (``identities_scored_wilson_upper95_at_zero``).
MIN_EXCLUDED_SCORED = 25
# A served face is the identity's main face when its box overlaps the recorded main box at least this much.
MIN_MAIN_FACE_IOU = 0.5

EXIT_NO_FIT = 2


# ------------------------------------------------------------------ the fit


def fit_half(f: people.Faces, seed: int) -> people.Faces:
    return people.take(f, ho.fit_mask(f.identity, seed))


def _false_row(
    lib: fit.Library, junk: fit.Junk, scores: tuple[np.ndarray, np.ndarray], t: float
) -> dict[str, Any]:
    """False exclusion per photo at cosine ``t``: the photos of the junk set and the one-face photos of
    other identities hidden by a union of ``FIT_RULES`` persons, as the gate counts it."""
    persons = len(lib.centres)
    hits = np.concatenate([fit.junk_hits(junk, scores[0], t), fit.library_hits(lib, scores[1], t)])
    expected = fit.expected_false_photos(hits, persons, FIT_RULES)
    return judge(FALSE_EXCLUSION, round(expected), len(hits), 0)


def _strict_cosine(
    junk: fit.Junk, junk_scores: np.ndarray, t_exclude: float
) -> tuple[float | None, float | None]:
    """``t_strict`` and the ceiling it clears: the first grid cosine above the score of every
    unrecognisable junk face to any person (none of them is evidence at it), and not below
    ``t_exclude``; ``None`` when no grid cosine clears the ceiling."""
    bad = ~junk.recognisable
    if not bad.any():
        return t_exclude, None
    ceiling = float(junk_scores[bad].max())
    above = next((g for g in STRICT_GRID if g > ceiling), None)
    return (None if above is None else max(t_exclude, above)), ceiling


def fit_thresholds(
    f: people.Faces, seed: int, face_model: str, junk: fit.Junk
) -> tuple[dict[str, Any], int]:
    """``t_exclude``, ``t_strict`` and the context margin, from the fit half of the pooled sets and the
    junk detections.

    A face counts with its cosine to the centroid of a person's faces (the product's score). The floor
    of the band (``t_exclude`` less the margin) is the lowest cosine at which the false exclusion per
    photo still meets its bar, so ``t_exclude`` is that cosine plus the margin; the margin is kept at
    ``CONTEXT_MARGIN`` because the cost of the band cannot be measured without real shared events. The
    recall bar must hold at ``t_exclude`` on the fit half. ``t_strict`` is the first grid cosine above
    every unrecognisable junk face's score to any person."""
    fit_f = fit_half(f, seed)
    result: dict[str, Any] = {
        'face_model': face_model,
        'seed': seed,
        'faces_fit': len(fit_f.emb),
        'identities_fit': len(np.unique(fit_f.identity)),
        'junk_faces': len(junk.emb),
        'junk_photos': junk.n_photos,
    }
    auto = people.fit_auto(fit_f, seed)['fitted_auto_cosine']
    if auto is None:
        result['verdict'] = 'no accept cosine meets the precision bar on the fit half'
        return result, EXIT_NO_FIT
    lib = fit.library_of(fit_f, seed, auto)
    if lib is None:
        result['verdict'] = 'the fit half holds no person'
        return result, EXIT_NO_FIT
    scores = (fit.scores_of(lib.centres, junk.emb), fit.scores_of(lib.centres, lib.new_emb))
    result.update({'persons': len(lib.centres), 'accept_cosine': auto, 'fit_rules': FIT_RULES})
    t_exclude = None
    for t in EXCLUDE_GRID:
        row = _false_row(lib, junk, scores, round(t - CONTEXT_MARGIN, 2))
        if row['verdict'] == 'pass':
            t_exclude = t
            result['false_exclusion_at_floor'] = row
            break
    if t_exclude is None:
        result['verdict'] = 'no cosine on the grid meets the false-exclusion bar'
        return result, EXIT_NO_FIT
    own = lib.new_identity[:, None] == lib.person_identity[None, :]
    eligible = own.any(axis=1)
    found = (scores[1] >= t_exclude) & own
    recall = judge(RECALL_ANY_FACE, int(found.any(axis=1)[eligible].sum()), int(eligible.sum()), 0)
    result['recall_at_t_exclude'] = recall
    if recall['rate'] < RECALL_ANY_FACE.point or recall['lower95'] < RECALL_ANY_FACE.bound:
        result['verdict'] = 'the recall bar is missed at the cosine the false-exclusion bar needs'
        return result, EXIT_NO_FIT
    t_strict, ceiling = _strict_cosine(junk, scores[0], t_exclude)
    result['unrecognisable_junk_ceiling'] = ceiling
    if t_strict is None:
        result['verdict'] = 'an unrecognisable junk face scores above every grid cosine'
        return result, EXIT_NO_FIT
    if not junk.low_det.any():
        result['verdict'] = 'the junk set holds no low-detection face to centre the warning on'
        return result, EXIT_NO_FIT
    centre = person_centre(junk.emb[junk.low_det])
    result['identity_limit'] = fit.identity_limit(lib, centre)
    result['identity_centre'] = [round(float(x), 5) for x in centre]
    result.update(
        {
            't_exclude': t_exclude,
            'context_margin': CONTEXT_MARGIN,
            't_strict': t_strict,
            'verdict': 'fitted',
        }
    )
    return result, 0


# ------------------------------------------------------------------ the test library


def photo_records(path: Path) -> list[dict[str, Any]]:
    """Every image of a stored extraction: file, identity, the side in px of its main face and its box
    normalized to the photo (both null: no face)."""
    z = np.load(path)
    n = len(z['files'])
    row, _ = ft.main_face(z['face_img'], z['box'], n)
    out = []
    for i in range(n):
        side = None
        main_box = None
        if row[i] >= 0:
            box = z['box'][row[i]]
            main_box = [float(v) for v in box]
            side = float(
                np.sqrt(
                    max((box[2] - box[0]) * z['width'][i], 0)
                    * max((box[3] - box[1]) * z['height'][i], 0)
                )
            )
        out.append(
            {
                'file': str(z['files'][i]),
                'identity': str(z['identity'][i]),
                'face_side_px': side,
                'main_box': main_box,
            }
        )
    return out


def identity_eligibility(path: Path) -> dict[str, str | None]:
    """Per identity of a stored extraction: ``None`` when it can become a person, else why not.

    Eligible means at least ``MIN_GATED_FACES`` main faces through the person gate and a group of at
    least ``MIN_PERSON_FACES`` of them linked at ``GROUPING_FLOOR`` (connected components, one face
    per photo, as the product groups).

    Known limit: the faces counted are the ones nearest the photo centre, not the curated references' faces.
    That only changes which identities enter the sample (a bystander-led identity may pass or fail wrongly);
    it never changes a score, and the strips and scoring read the curated references only."""
    z = np.load(path)
    n = len(z['files'])
    row, _ = ft.main_face(z['face_img'], z['box'], n)
    out: dict[str, str | None] = {}
    for who in sorted({str(x) for x in z['identity']}):
        gated = []
        for i in np.flatnonzero(z['identity'] == who):
            if row[i] < 0:
                continue
            box = z['box'][row[i]]
            side = max((box[2] - box[0]) * z['width'][i], (box[3] - box[1]) * z['height'][i])
            if passes_gate(float(z['score'][row[i]]), int(side)):
                gated.append(int(row[i]))
        if len(gated) < MIN_GATED_FACES:
            out[who] = 'too_few_gated_faces'
            continue
        emb = z['emb'][gated].astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        out[who] = (
            None
            if _largest_group(emb @ emb.T >= GROUPING_FLOOR) >= MIN_PERSON_FACES
            else ('no_linked_group')
        )
    return out


def _largest_group(linked: np.ndarray) -> int:
    """Size of the largest connected component of a boolean adjacency matrix."""
    seen = np.zeros(len(linked), dtype=bool)
    best = 0
    for start in range(len(linked)):
        if seen[start]:
            continue
        seen[start] = True
        stack, size = [start], 0
        while stack:
            at = stack.pop()
            size += 1
            for nxt in np.flatnonzero(linked[at] & ~seen):
                seen[nxt] = True
                stack.append(int(nxt))
        best = max(best, size)
    return best


def split_identities(identities: list[str], seed: int) -> tuple[list[str], list[str]]:
    """Held-out identities (never in the fit half), then the ones whose person is excluded among them."""
    ids = np.array(sorted(set(identities)))
    held = ids[~ho.fit_mask(ids, seed)]
    order = np.random.default_rng(seed + 1).permutation(len(held))
    cut = len(held) // 2
    return [str(x) for x in held[order[:cut]]], [str(x) for x in held[order[cut:]]]


def event_seconds(n_photos: int, first_event: int) -> list[float]:
    """Capture times (epoch seconds) of one identity: events of ``EVENT_SIZE`` a few minutes apart, days apart."""
    start = time.mktime(time.strptime(FIRST_EVENT, '%Y-%m-%d %H:%M:%S'))
    out = []
    for i in range(n_photos):
        event, slot = divmod(i, EVENT_SIZE)
        out.append(
            start
            + (first_event + event) * EVENT_SPACING_DAYS * 86400
            + slot * EVENT_GAP_MINUTES * 60
        )
    return out


def _exif_time(seconds: float) -> str:
    return time.strftime('%Y:%m:%d %H:%M:%S', time.localtime(seconds))


def shared_event_seconds(
    own: list[float], partner: list[float], turn: int = 0
) -> tuple[list[float], int]:
    """A kept identity's times moved into the events of its excluded partner where the partner has them.

    The photo of event ``e``, slot ``s`` is taken ``SHARED_EVENT_OFFSET_SECONDS`` (times ``turn`` + 1, so two
    kept identities of one partner never share a second) after the partner's photo of that slot (the partner's last photo of the event when it has fewer); events the partner has no photo for
    keep their own times. Returns the times and how many photos moved."""
    out = list(own)
    moved = 0
    for i in range(len(own)):
        event, slot = divmod(i, EVENT_SIZE)
        if event * EVENT_SIZE < len(partner):
            partner_photo = min(event * EVENT_SIZE + slot, len(partner) - 1)
            out[i] = partner[partner_photo] + SHARED_EVENT_OFFSET_SECONDS * (turn + 1)
            moved += 1
    return out, moved


def prepare(
    records: list[dict[str, Any]],
    images: Path,
    work: Path,
    seed: int,
    writer: Any = write_exif_time,
    eligibility: dict[str, str | None] | None = None,
    *,
    main_boxes: dict[str, list[float] | None],
) -> dict[str, Any]:
    """Copy the held-out identities' photos into ``work`` with capture times; write ``manifest.json``.

    Each photo records its Commons ``path`` and its ``main_box``: the identity's own face of its curated
    reference (``main_boxes`` by that path, ``identity_references.boxes_by_references``), never the face nearest
    the centre. A photo with no such face has ``None``.

    An identity ``eligibility`` marks ineligible is dropped after the seeded cut (the fit half and the
    cut of the others do not move); the manifest counts the dropped per reason. The kept identities' photos
    are taken in the excluded identities' events (``shared_event_seconds``), counted in the manifest."""
    import shutil

    excluded, kept = split_identities([r['identity'] for r in records], seed)
    reasons = eligibility or {}
    dropped: dict[str, int] = {}
    for who in excluded + kept:
        why = reasons.get(who)
        if why:
            dropped[why] = dropped.get(why, 0) + 1
    excluded = [w for w in excluded if not reasons.get(w)]
    kept = [w for w in kept if not reasons.get(w)]
    work.mkdir(parents=True, exist_ok=True)
    mine = {who: [r for r in records if r['identity'] == who] for who in sorted(excluded + kept)}
    seconds: dict[str, list[float]] = {}
    event_base = 0
    for who, photos_of in mine.items():
        seconds[who] = event_seconds(len(photos_of), event_base)
        event_base += len(photos_of) // EVENT_SIZE + 1
    shared = 0
    for i, who in enumerate(sorted(kept) if excluded else []):
        partner = sorted(excluded)[i % len(excluded)]
        seconds[who], moved = shared_event_seconds(
            seconds[who], seconds[partner], i // len(excluded)
        )
        shared += moved
    photos: list[dict[str, Any]] = []
    for who, photos_of in mine.items():
        for r, taken in zip(photos_of, seconds[who], strict=True):
            name = f'{len(photos):06d}{Path(r["file"]).suffix}'
            shutil.copyfile(images / r['file'], work / name)
            writer(work / name, _exif_time(taken))
            photos.append(
                {
                    **r,
                    'file': name,
                    'path': r['file'],
                    'main_box': main_boxes.get(r['file']),
                    'excluded': who in excluded,
                }
            )
    manifest = {
        'seed': seed,
        'identities_dropped': dropped,
        'kept_photos_in_excluded_events': shared,
        'photos': photos,
    }
    (work / 'manifest.json').write_text(json.dumps(manifest))
    return manifest


def prepare_from_references(
    faces: Path,
    images: Path,
    work: Path,
    seed: int,
    references_file: Path,
    writer: Any = write_exif_time,
) -> tuple[dict[str, Any], dict[str, str]]:
    """``prepare`` with the main boxes of the curated references (``identity_references``), and the stamp.

    Returns the manifest (already written, with its ``references`` stamp) and the identities refused for want
    of a usable reference, each with the reason: their photos get no box and are not excluded."""
    curated = refs.load(references_file)
    records = photo_records(faces)
    main_boxes, refused = refs.boxes_by_references(
        faces, [{**r, 'path': r['file']} for r in records], curated
    )
    manifest = prepare(
        records,
        images,
        work,
        seed,
        writer,
        identity_eligibility(faces),
        main_boxes=main_boxes,
    )
    refs.stamp(manifest, references_file, refused)
    (work / 'manifest.json').write_text(json.dumps(manifest))
    return manifest, refused


def verified_photos(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The manifest photos with an identity that has no verified reference no longer excluded, and the
    refused identities; a manifest not made from the curated references stops the run."""
    try:
        refused = refs.require_stamp(manifest)
    except refs.ReferencesError as bad:
        refuse(str(bad))
    return refs.without_refused(manifest['photos'], refused), refused


# ------------------------------------------------------------------ scoring against the API


def face_votes(api: Reader, photos: list[dict[str, Any]]) -> tuple[dict[str, int], int, int]:
    """How the faces at the photos' ``main_box`` are linked: the votes per person, the faces with no person
    and the photos with no served face at the box.

    Each photo with a ``main_box`` votes with the served face that overlaps it best (``MIN_MAIN_FACE_IOU``
    at least); a bystander's face never votes."""
    votes: dict[str, int] = {}
    unassigned = unmatched = 0
    for p in photos:
        if p['main_box'] is None:
            continue
        faces = api.get(f'/library/photos/{p["image_id"]}')['faces']
        best = max(faces, key=lambda f: iou(f['box'], p['main_box']), default=None)
        if best is None or iou(best['box'], p['main_box']) < MIN_MAIN_FACE_IOU:
            unmatched += 1
        elif best['person_id'] is None:
            unassigned += 1
        else:
            votes[best['person_id']] = votes.get(best['person_id'], 0) + 1
    return votes, unassigned, unmatched


def main_face_person(
    api: Reader, photos: list[dict[str, Any]]
) -> tuple[str | None, dict[str, Any]]:
    """The person the identity's own face is linked to, and how the identity's main faces split.

    The person (``face_votes``) needs ``MIN_PERSON_FACES`` votes and a runner-up under
    ``MAX_RUNNER_UP_SHARE`` of its votes. The report holds the winner's votes, the runner-up's, the main
    faces with no person and the photos with no served face at the main box."""
    votes, unassigned, unmatched = face_votes(api, photos)
    ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
    top = ranked[0][1] if ranked else 0
    runner = ranked[1][1] if len(ranked) > 1 else 0
    chosen = (
        ranked[0][0] if top >= MIN_PERSON_FACES and runner <= MAX_RUNNER_UP_SHARE * top else None
    )
    return chosen, {
        'person_votes': top,
        'runner_up_votes': runner,
        'unassigned_main_faces': unassigned,
        'photos_without_matching_face': unmatched,
    }


def require_main_boxes(photos: list[dict[str, Any]]) -> None:
    """Refuse a manifest written before ``main_box`` was recorded."""
    if any('main_box' not in p for p in photos):
        refuse('the manifest has no main face boxes: re-run --prepare')


def require_truth(photos: list[dict[str, Any]]) -> None:
    """Refuse to score photos with no truth: the gate must not run on the centre-face heuristic."""
    if any('truth' not in p for p in photos):
        refuse(
            'no scoring without the truth file of the photos: pass --truth (exclusion_truth_sheets.py)'
        )


def attach_truth(photos: list[dict[str, Any]], truth: dict[str, Truth]) -> list[dict[str, Any]]:
    """The manifest photos, each with its ``truth`` (the manifest itself is never written with it)."""
    return [{**p, 'truth': truth[p['file']]} for p in photos]


def identity_faces(photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The photos with ``main_box`` set to the identity's own face of the truth (None: no face to vote with)."""
    return [
        {**p, 'main_box': list(p['truth'].box) if p['truth'].status == FACE else None}
        for p in photos
    ]


def exclude_identities(
    api: Api,
    photos: list[dict[str, Any]],
    timeout: float,
    rule_ids: dict[str, list[str]],
    *,
    strict: bool = False,
    min_scored: int | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """One ``person`` rule at ``block`` per person the identity's own faces (the truth boxes) are linked to
    at least ``MIN_PERSON_FACES`` times, for every excluded identity that has one.

    An identity with no such person cannot be excluded by anyone: it gets no rule and is returned in the
    second set. Fewer than ``MIN_EXCLUDED_SCORED`` identities with a person refuses the run before any
    rule is written; ``min_scored`` replaces that floor for a caller whose registered set is smaller and that
    scores counts, not a recall bar (the event keep-out run). ``rule_ids`` receives each identity's rule ids (a
    person that already has an enabled ``block`` rule, left by an earlier run in the project, gets no second rule:
    its id is recorded instead); ``strict`` stops the run when a sweep
    does not complete: the body link's scoring is void when its sweep failed (for example
    ``body_cut_missing``). Returns per identity how its faces split over persons."""
    identities = sorted({p['identity'] for p in photos if p['excluded']})
    report: dict[str, dict[str, Any]] = {}
    persons: dict[str, list[str]] = {}
    for who in identities:
        votes, unassigned, unmatched = face_votes(
            api, identity_faces([p for p in photos if p['identity'] == who])
        )
        ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        persons[who] = [person for person, n in ranked if n >= MIN_PERSON_FACES]
        report[who] = {
            'votes_per_person': [n for _, n in ranked],
            'unassigned_main_faces': unassigned,
            'photos_without_matching_face': unmatched,
        }
    grouped = {who: ps for who, ps in persons.items() if ps}
    floor = MIN_EXCLUDED_SCORED if min_scored is None else min_scored
    if len(grouped) < floor:
        refuse(
            f'only {len(grouped)} of {len(identities)} excluded identities have a person in the library '
            f'after a full grouping run; at least {floor} are needed, so nothing is scored'
        )
    ruled = {
        r['subject'].get('person_id'): r['rule_id']
        for r in api.get('/library/exclusions')['rules']
        if r['subject_kind'] == 'person' and r['level'] == 'block' and r['enabled']
    }
    for who, people_of in grouped.items():
        for person in people_of:
            if person in ruled:
                rule_ids.setdefault(who, []).append(ruled[person])
                continue
            rule = api.post(
                '/library/exclusions',
                {'subject_kind': 'person', 'subject': {'person_id': person}, 'level': 'block'},
            )
            if rule.get('sweep_job_id'):
                status = wait_job(api, rule['sweep_job_id'], timeout)
                if strict and status != 'completed':
                    raise SystemExit(
                        f'the sweep of a rule ended {status}: no scoring of its candidates'
                    )
            rule_ids.setdefault(who, []).append(rule['rule']['rule_id'])
    return report, set(identities) - set(grouped)


def covering_rules(api: Api, image_id: str) -> set[str]:
    """The ids of the rules that hide the photo (``excluded_by`` of its detail)."""
    return {e['rule_id'] for e in api.get(f'/library/photos/{image_id}').get('excluded_by', [])}


def false_by_rule(
    kept: list[dict[str, Any]], covered: dict[str, set[str]], who_of: dict[str, str]
) -> dict[str, tuple[int, int]]:
    """Per rule: kept photos it hides although its identity is not in them, and the kept photos its
    identity is not in. A photo not judged counts as having no excluded identity in it."""
    out = {}
    for rule_id, who in sorted(who_of.items()):
        eligible = [p for p in kept if who not in (p['truth'].excluded_present or ())]
        out[rule_id] = (sum(rule_id in covered[p['image_id']] for p in eligible), len(eligible))
    return out


def per_rule_report(
    by_rule: dict[str, tuple[int, int]], who_of: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mean and maximum of the per-rule false rates, and the bar row on the worst rule."""
    rates = {rule_id: k / n if n else 0.0 for rule_id, (k, n) in by_rule.items()}
    worst = max(rates, key=lambda rule_id: rates[rule_id])
    k, n = by_rule[worst]
    report = {
        'rules': len(rates),
        'mean': sum(rates.values()) / len(rates),
        'max': rates[worst],
        'worst_identity': who_of[worst],
    }
    return report, judge(FALSE_EXCLUSION_PER_RULE, k, n, len(rates))


def score(
    api: Api,
    photos: list[dict[str, Any]],
    sweep_timeout: float,
    rule_ids: dict[str, list[str]] | None = None,
    hidden_kept: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Exclude the seeded identities, then read every photo's state; the result document and exit code.

    Every photo carries its ``truth``. An excluded identity with no person is scored as a kept one.
    ``hidden_kept`` (when given) receives the file names of the kept identities' photos that a rule hides
    although no hiding rule's identity is truly in them."""
    require_truth(photos)
    ids = rule_ids if rule_ids is not None else {}
    split, not_grouped = exclude_identities(
        api, photos, sweep_timeout, ids, strict=rule_ids is not None
    )
    photos = [{**p, 'excluded': False} if p['identity'] in not_grouped else p for p in photos]
    covered = {p['image_id']: covering_rules(api, p['image_id']) for p in photos}
    who_of = {rule_id: who for who, rule_list in ids.items() for rule_id in rule_list}
    mine = [p for p in photos if p['excluded']]
    other = [p for p in photos if not p['excluded']]
    false_photos = [
        p
        for p in other
        if any(
            who_of.get(r) not in (p['truth'].excluded_present or ()) for r in covered[p['image_id']]
        )
    ]
    if hidden_kept is not None:
        hidden_kept.extend(sorted(p['file'] for p in other if covered[p['image_id']]))

    def hits(group: list[dict[str, Any]]) -> tuple[int, int, int]:
        return (
            sum(bool(covered[p['image_id']]) for p in group),
            len(group),
            len({p['identity'] for p in group}),
        )

    status = {
        s: [p for p in mine if p['truth'].status == s] for s in (FACE, PRESENT_NO_FACE, ABSENT)
    }
    clear = [
        p
        for p in status[FACE]
        if passes_gate(p['truth'].det_score or 0.0, int(p['truth'].side_px or 0))
    ]
    k_false = len(false_photos)
    per_rule, per_rule_row = per_rule_report(false_by_rule(other, covered, who_of), who_of)
    rows = [
        judge(RECALL_CLEAR_FACE, *hits(clear)),
        judge(RECALL_ANY_FACE, *hits(status[FACE])),
        judge(FALSE_EXCLUSION, k_false, len(other), len({p['identity'] for p in other})),
        per_rule_row,
    ]
    k, n, who = hits(status[PRESENT_NO_FACE])
    scored = len(ids)
    result = {
        'bars': rows,
        'identity_persons': split,
        'identities_not_grouped': {who: split[who] for who in sorted(not_grouped)},
        'identities_scored': scored,
        'identities_scored_wilson_upper95_at_zero': wilson(0, scored)[1],
        'rules_per_identity': {who: len(rule_list) for who, rule_list in sorted(ids.items())},
        'recall_no_visible_face': {
            **rate(k, n),
            'identities': who,
            'note': 'photos where the identity is there with no usable face; reported, a bar only if lane L-B5 ships',
        },
        'photos_identity_absent': len(status[ABSENT]),
        'false_exclusion_per_rule': per_rule,
        'kept_photos_not_judged': sum(p['truth'].excluded_present is None for p in other),
        'output_leak': 'not measured (memories evaluation, lane L-C5)',
    }
    return result, exit_code(rows)


# ------------------------------------------------------------------ the body link (lane L-B5)


class SettingsApi(Api, Protocol):
    def patch(self, path: str, body: dict[str, Any]) -> Any: ...


def set_body_link(api: SettingsApi, on: bool) -> None:
    """Turn the library setting ``body_link`` on or off (it is read by the next sweep)."""
    current = api.get('/library/settings')
    if current['body_link'] != on:
        api.patch('/library/settings', {'body_link': on, 'expected_revision': current['revision']})


def body_added(
    api: Api, photos: list[dict[str, Any]], rule_ids: dict[str, list[str]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The photos only the body link proposed, per rule: a photo whose every evidence is ``body``.

    Returns the false-candidate row (an added photo that is not a photo of the rule's own identity,
    whether it is another seeded identity's or one of the library's) and the added recall: the
    excluded identities' photos where the identity is present with no usable face (truth) that the body
    link alone proposed."""
    by_id = {p['image_id']: p for p in photos}
    added = false = 0
    linked: set[str] = set()
    rules_with_added = 0
    for who, rule_list in sorted(rule_ids.items()):
        for rule_id in rule_list:
            mine = 0
            for tile in paged(api, f'/library/exclusions/{rule_id}/candidates', 'photos'):
                if {e['kind'] for e in tile['evidence']} != {'body'}:
                    continue
                added += 1
                mine += 1
                owner = by_id.get(tile['image_id'])
                if owner is None or owner['identity'] != who:
                    false += 1
                else:
                    linked.add(tile['image_id'])
            rules_with_added += mine > 0
    faceless = [
        p for p in photos if p['identity'] in rule_ids and p['truth'].status == PRESENT_NO_FACE
    ]
    gained = sum(p['image_id'] in linked for p in faceless)
    return (
        judge(BODY_FALSE_CANDIDATES, false, added, rules_with_added),
        {
            **rate(gained, len(faceless)),
            'note': 'faceless photos of excluded identities the body link proposed',
        },
    )


def score_body_link(
    api: SettingsApi,
    photos: list[dict[str, Any]],
    sweep_timeout: float,
    hidden_kept: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """The standard bars with the switch on (the body link must not break them), and the body link's own
    bar. The switch is put back off at the end."""
    set_body_link(api, True)
    try:
        rule_ids: dict[str, list[str]] = {}
        result, _ = score(api, photos, sweep_timeout, rule_ids, hidden_kept)
        row, recall = body_added(api, photos, rule_ids)
    finally:
        set_body_link(api, False)
    result['bars'].append(row)
    result['recall_added_by_body_link'] = recall
    return result, exit_code(result['bars'])


# ------------------------------------------------------------------ command line


def parse_set(arg: str) -> tuple[str, Path]:
    return people.parse_set(arg)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--fit', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    ap.add_argument('--set', dest='sets', type=parse_set, action='append', default=[])
    ap.add_argument('--face-model')
    ap.add_argument(
        '--junk',
        type=Path,
        help='stored extraction of the junk detections the fit counts as negatives',
    )
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument(
        '--images', type=Path, help='folder the stored extraction names its files under'
    )
    ap.add_argument('--work', type=Path)
    ap.add_argument(
        '--references',
        type=Path,
        help='identity_references.json: the verified face of each identity (--prepare needs it)',
    )
    ap.add_argument(
        '--truth',
        type=Path,
        help='the per-photo truth file (JSONL, schema in exclusion_truth.py); scoring needs it',
    )
    ap.add_argument('--project')
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--ingest-root', help='the path of --work as the API container sees it')
    ap.add_argument('--sweep-timeout', type=float, default=1800.0)
    ap.add_argument(
        '--body-link',
        action='store_true',
        help="score with the library setting body_link on: the body link's own bar (lane L-B5)",
    )
    return ap


def main(argv: list[str] | None = None, api: Api | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.fit:
        if not args.sets or not args.face_model or not args.junk:
            ap.error('--fit needs --set, --junk and --face-model')
        faces = people.pool({name: people.load_set(path) for name, path in args.sets})
        result, code = fit_thresholds(faces, args.seed, args.face_model, fit.load_junk(args.junk))
        print(json.dumps(result, indent=1, default=float))
        return code
    if args.prepare:
        if len(args.sets) != 1 or not args.images or not args.work or not args.references:
            ap.error('--prepare needs one --set, --images, --work and --references')
        try:
            manifest, refused = prepare_from_references(
                args.sets[0][1], args.images, args.work, args.seed, args.references
            )
        except refs.ReferencesError as bad:
            refuse(str(bad))
        print(
            json.dumps(
                {
                    'photos': len(manifest['photos']),
                    'identities_dropped': manifest['identities_dropped'],
                    'kept_photos_in_excluded_events': manifest['kept_photos_in_excluded_events'],
                    'identities_refused': refused,
                }
            )
        )
        return 0
    if not args.project or not args.work:
        ap.error('scoring needs --project and --work')
    client = api or HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    manifest = json.loads((args.work / 'manifest.json').read_text())
    require_main_boxes(manifest['photos'])
    photos, refused = verified_photos(manifest)
    if not args.truth:
        refuse(
            'no scoring without the truth file of the photos: pass --truth (exclusion_truth_sheets.py)'
        )
    try:
        truth = load_truth(args.truth, photos, lambda f: oriented_size(args.work / f))
    except TruthError as bad:
        refuse(bad.sentence())
    if args.ingest_root:
        failed = ingest(client, manifest['photos'], args.ingest_root, 'library_eval_exclusion')
        (args.work / 'manifest.json').write_text(json.dumps(manifest))
        if failed:
            print('not scored: run again with --ingest-root to retry the failed photos')
            return report_ingest_failures(failed, len(manifest['photos']))
    if any(not p.get('image_id') for p in manifest['photos']):
        ap.error('the manifest has photos with no image id: pass --ingest-root')
    group_people(client, args.sweep_timeout)
    hidden_kept: list[str] = []
    scored = attach_truth(verified_photos(manifest)[0], truth)
    if args.body_link:
        result, code = score_body_link(
            cast('SettingsApi', client), scored, args.sweep_timeout, hidden_kept
        )
    else:
        result, code = score(client, scored, args.sweep_timeout, hidden_kept=hidden_kept)
    (args.work / 'hidden_kept.txt').write_text('\n'.join(hidden_kept))
    result['identities_dropped'] = manifest.get('identities_dropped', {})
    result['identities_refused'] = refused
    for row in result['bars']:
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {row["rate"]}, '
            f'lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f}, identities {row["identities"]})'
        )
    print(json.dumps({k: v for k, v in result.items() if k != 'bars'}, default=float))
    return code


if __name__ == '__main__':
    sys.exit(main())
