#!/usr/bin/env python3
"""Exclusion evaluation of the photo library (phase P2b, lane L-B4): recall, false exclusion, the fit.

Three modes (spec: ``20_p2b_curate.md`` section 11):

    # CPU only, no project: fit t_exclude, t_strict and the context-link margin on training identities,
    # with detections of a set that holds none of them (WIDER Face) as junk negatives
    python -I scripts/bench/library_eval_exclusion.py --fit --face-model <name> \
        --set lfw=<lfw.npz> --junk <widerface.npz> [--seed 0]

    # write the test library: copies of held-out identities with capture times, into --work
    python -I scripts/bench/library_eval_exclusion.py --prepare --work <dir> --images <commons dir> \
        --set commons=<commons_faces.npz> [--seed 0]

    # score against a running API (ingests the copies first when the manifest has no image ids)
    python -I scripts/bench/library_eval_exclusion.py --project <slug> --work <dir> \
        [--api http://localhost:4603] [--ingest-root <path of --work seen by the API>]

Each ``--set`` is the stored answer of ``POST /faces/recognize`` for a labelled set (see
``library_eval_people.py``). Identities are split by the people evaluation's own rule
(``heldout.fit_mask``, same seed): the fit reads the fit half only; ``--prepare`` and the scoring use
the other half, whose identities the fit never saw. Half of the held-out identities are excluded
(``POST {L}/exclusions``, a ``person`` rule at ``block``); the photos of the others are the control
that measures false exclusion. The person of an identity is the one its own face is linked to (the served
face at the photo's recorded main face box votes; bystanders never do); the result reports per
identity how its main faces split, because the sweep must recover the identity's faces outside the person.
A manifest without those boxes is refused: re-run ``--prepare``. Only counts and rates are printed, never a file name or an id.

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
from typing import Any, Protocol

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.bench._exclusion_fit as fit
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
    require_persons,
    wait_job,
    write_exif_time,
)
from scripts.bench._eval_stats import rate
from scripts.research.face_grouping import face_table as ft
from src.domain.exclusion_person_score import person_centre
from src.domain.person_identity import GROUPING_FLOOR, MIN_PERSON_FACES, passes_gate


MIN_FACE_SIDE_PX = 40  # a face this side or larger counts for the recall bar of clear faces
RECALL_CLEAR_FACE = Bar('recall_face_side_40px', 0.99, 0.98, 'lower', 500, 20)
RECALL_ANY_FACE = Bar('recall_any_visible_face', 0.95, 0.935, 'lower', 1_000)
FALSE_EXCLUSION = Bar('false_exclusion_other_photos', 0.05, 0.06, 'upper', 2_000)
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

# An identity can become a person only with enough gated faces to leave room for losses (twice the
# group size) and a linked group of at least the group size; the rest cannot be scored as a person.
MIN_GATED_FACES = 2 * MIN_PERSON_FACES
# The person of an identity is the one its main faces vote for (a photo votes with the served face that
# matches the identity's main face; bystanders never vote), with at least MIN_PERSON_FACES votes and a
# runner-up under this share of the winner's votes: a near-tie is a guess, not a person. A split or
# unassigned share of the main faces is what the sweep must recover; the recall bars score it.
MAX_RUNNER_UP_SHARE = 0.9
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
    per photo, as the product groups)."""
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


def capture_times(n_photos: int, first_event: int) -> list[str]:
    """EXIF times for the photos of one identity: events of ``EVENT_SIZE`` a few minutes apart, days apart."""
    start = time.mktime(time.strptime(FIRST_EVENT, '%Y-%m-%d %H:%M:%S'))
    out = []
    for i in range(n_photos):
        event, slot = divmod(i, EVENT_SIZE)
        t = (
            start
            + (first_event + event) * EVENT_SPACING_DAYS * 86400
            + slot * EVENT_GAP_MINUTES * 60
        )
        out.append(time.strftime('%Y:%m:%d %H:%M:%S', time.localtime(t)))
    return out


def prepare(
    records: list[dict[str, Any]],
    images: Path,
    work: Path,
    seed: int,
    writer: Any = write_exif_time,
    eligibility: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Copy the held-out identities' photos into ``work`` with capture times; write ``manifest.json``.

    An identity ``eligibility`` marks ineligible is dropped after the seeded cut (the fit half and the
    cut of the others do not move); the manifest counts the dropped per reason."""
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
    photos: list[dict[str, Any]] = []
    event_base = 0
    for who in sorted(excluded + kept):
        mine = [r for r in records if r['identity'] == who]
        for r, taken in zip(mine, capture_times(len(mine), event_base), strict=True):
            name = f'{len(photos):06d}{Path(r["file"]).suffix}'
            shutil.copyfile(images / r['file'], work / name)
            writer(work / name, taken)
            photos.append({**r, 'file': name, 'excluded': who in excluded})
        event_base += len(mine) // EVENT_SIZE + 1
    manifest = {'seed': seed, 'identities_dropped': dropped, 'photos': photos}
    (work / 'manifest.json').write_text(json.dumps(manifest))
    return manifest


# ------------------------------------------------------------------ scoring against the API


def _iou(a: list[float], b: list[float]) -> float:
    wide = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    high = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    both = wide * high
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / union if union > 0 else 0.0


def main_face_person(
    api: Reader, photos: list[dict[str, Any]]
) -> tuple[str | None, dict[str, Any]]:
    """The person the identity's own face is linked to, and how the identity's main faces split.

    Each photo with a ``main_box`` votes with the served face that overlaps it best (``MIN_MAIN_FACE_IOU``
    at least); a bystander's face never votes. The person needs ``MIN_PERSON_FACES`` votes and a runner-up
    under ``MAX_RUNNER_UP_SHARE`` of its votes. The report holds the winner's votes, the runner-up's,
    the main faces with no person and the photos with no served face at the main box."""
    votes: dict[str, int] = {}
    unassigned = unmatched = 0
    for p in photos:
        if p['main_box'] is None:
            continue
        faces = api.get(f'/library/photos/{p["image_id"]}')['faces']
        best = max(faces, key=lambda f: _iou(f['box'], p['main_box']), default=None)
        if best is None or _iou(best['box'], p['main_box']) < MIN_MAIN_FACE_IOU:
            unmatched += 1
        elif best['person_id'] is None:
            unassigned += 1
        else:
            votes[best['person_id']] = votes.get(best['person_id'], 0) + 1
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


def exclude_identities(
    api: Api,
    photos: list[dict[str, Any]],
    timeout: float,
    rule_ids: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """One ``person`` rule at ``block`` per excluded identity; an identity with no person refuses the run
    (``require_persons``: its exclusion would be void, so no bar is scored on it).
    ``rule_ids`` (when given) receives each identity's rule id, and a sweep that does not complete stops
    the run: the body link's scoring is void when its sweep failed (for example ``body_cut_missing``).
    Returns per identity how its main faces split over persons (``main_face_person``)."""
    identities = sorted({p['identity'] for p in photos if p['excluded']})
    found = {
        who: main_face_person(api, [p for p in photos if p['identity'] == who])
        for who in identities
    }
    persons = {who: person for who, (person, _) in found.items()}
    require_persons(sum(person is None for person in persons.values()))
    for who, person in persons.items():
        rule = api.post(
            '/library/exclusions',
            {'subject_kind': 'person', 'subject': {'person_id': person}, 'level': 'block'},
        )
        if rule.get('sweep_job_id'):
            status = wait_job(api, rule['sweep_job_id'], timeout)
            if rule_ids is not None and status != 'completed':
                raise SystemExit(
                    f'the sweep of a rule ended {status}: no scoring of its candidates'
                )
        if rule_ids is not None:
            rule_ids[who] = rule['rule']['rule_id']
    return {who: report for who, (_, report) in found.items()}


def is_excluded(api: Api, image_id: str) -> bool:
    return bool(api.get(f'/library/photos/{image_id}').get('excluded_by'))


def score(
    api: Api,
    photos: list[dict[str, Any]],
    sweep_timeout: float,
    rule_ids: dict[str, str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Exclude the seeded identities, then read every photo's state; the result document and exit code."""
    split = exclude_identities(api, photos, sweep_timeout, rule_ids)
    state = {p['image_id']: is_excluded(api, p['image_id']) for p in photos}
    mine = [p for p in photos if p['excluded']]
    other = [p for p in photos if not p['excluded']]

    def hits(group: list[dict[str, Any]]) -> tuple[int, int, int]:
        return (
            sum(state[p['image_id']] for p in group),
            len(group),
            len({p['identity'] for p in group}),
        )

    clear = [p for p in mine if (p['face_side_px'] or 0) >= MIN_FACE_SIDE_PX]
    visible = [p for p in mine if p['face_side_px'] is not None]
    faceless = [p for p in mine if p['face_side_px'] is None]
    rows = [
        judge(RECALL_CLEAR_FACE, *hits(clear)),
        judge(RECALL_ANY_FACE, *hits(visible)),
        judge(FALSE_EXCLUSION, *hits(other)),
    ]
    k, n, who = hits(faceless)
    result = {
        'bars': rows,
        'identity_persons': split,
        'recall_no_visible_face': {
            **rate(k, n),
            'identities': who,
            'note': 'reported; a bar only if lane L-B5 ships',
        },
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
    api: Api, photos: list[dict[str, Any]], rule_ids: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The photos only the body link proposed, per rule: a photo whose every evidence is ``body``.

    Returns the false-candidate row (an added photo that is not a photo of the rule's own identity,
    whether it is another seeded identity's or one of the library's) and the added recall: the
    excluded identities' photos with no visible face that the body link alone proposed."""
    by_id = {p['image_id']: p for p in photos}
    added = false = 0
    linked: set[str] = set()
    rules_with_added = 0
    for who, rule_id in sorted(rule_ids.items()):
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
    faceless = [p for p in photos if p['excluded'] and p['face_side_px'] is None]
    gained = sum(p['image_id'] in linked for p in faceless)
    return (
        judge(BODY_FALSE_CANDIDATES, false, added, rules_with_added),
        {
            **rate(gained, len(faceless)),
            'note': 'faceless photos of excluded identities the body link proposed',
        },
    )


def score_body_link(
    api: SettingsApi, photos: list[dict[str, Any]], sweep_timeout: float
) -> tuple[dict[str, Any], int]:
    """The standard bars with the switch on (the body link must not break them), and the body link's own
    bar. The switch is put back off at the end."""
    set_body_link(api, True)
    try:
        rule_ids: dict[str, str] = {}
        result, _ = score(api, photos, sweep_timeout, rule_ids)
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
    ap.add_argument('--project')
    ap.add_argument('--api', default='http://localhost:4603')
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
        if len(args.sets) != 1 or not args.images or not args.work:
            ap.error('--prepare needs one --set, --images and --work')
        path = args.sets[0][1]
        manifest = prepare(
            photo_records(path),
            args.images,
            args.work,
            args.seed,
            eligibility=identity_eligibility(path),
        )
        print(
            json.dumps(
                {
                    'photos': len(manifest['photos']),
                    'identities_dropped': manifest['identities_dropped'],
                }
            )
        )
        return 0
    if not args.project or not args.work:
        ap.error('scoring needs --project and --work')
    client = api or HttpApi(args.api, args.project)
    manifest = json.loads((args.work / 'manifest.json').read_text())
    require_main_boxes(manifest['photos'])
    if args.ingest_root:
        failed = ingest(client, manifest['photos'], args.ingest_root, 'library_eval_exclusion')
        (args.work / 'manifest.json').write_text(json.dumps(manifest))
        if failed:
            print('not scored: run again with --ingest-root to retry the failed photos')
            return report_ingest_failures(failed, len(manifest['photos']))
    if any(not p.get('image_id') for p in manifest['photos']):
        ap.error('the manifest has photos with no image id: pass --ingest-root')
    group_people(client, args.sweep_timeout)
    run = score_body_link if args.body_link else score
    result, code = run(client, manifest['photos'], args.sweep_timeout)  # type: ignore[arg-type]
    result['identities_dropped'] = manifest.get('identities_dropped', {})
    for row in result['bars']:
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {row["rate"]}, '
            f'lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f}, identities {row["identities"]})'
        )
    print(json.dumps({k: v for k, v in result.items() if k != 'bars'}, default=float))
    return code


if __name__ == '__main__':
    sys.exit(main())
