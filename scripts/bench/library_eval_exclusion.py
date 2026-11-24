#!/usr/bin/env python3
"""Exclusion evaluation of the photo library (phase P2b, lane L-B4): recall, false exclusion, the fit.

Three modes (spec: ``20_p2b_curate.md`` section 11):

    # CPU only, no project: fit t_exclude and the context-link margin on training identities
    python -I scripts/bench/library_eval_exclusion.py --fit --face-model <name> \
        --set lfw=<lfw.npz> --set commons=<commons_faces.npz> [--seed 0]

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
that measures false exclusion. Only counts and rates are printed, never a file name or an id.

Registered before any score (bars are never moved). Every bar passes only when the point estimate and
the one-sided 95 % Clopper-Pearson bound both pass (``_eval_stats``). A sample below its minimum
stops the run (exit 3); a missed bar exits 1.

Lane L-B5's bar (body link, merges only if it passes): false candidates among the photos it adds at
most 1 in 10 (point and one-sided 95 % bound), on at least 100 added photos. The card names no number
for the added recall, so it is reported (``recall_no_visible_face``), not judged. The scoring of the
body link needs the candidates' evidence and is run by the lane's own gate row.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.bench.library_eval_people as people
import scripts.research.face_grouping.heldout as ho
from scripts.bench._eval_stats import rate
from scripts.research.face_grouping import face_table as ft


@dataclass(frozen=True)
class Bar:
    """One registered bar: a rate on at least ``min_photos`` photos over at least ``min_identities``."""

    name: str
    point: float
    bound: float
    side: str  # 'lower': rate >= point and lower95 >= bound; 'upper': rate <= point and upper95 <= bound
    min_photos: int
    min_identities: int = 0


MIN_FACE_SIDE_PX = 40  # a face this side or larger counts for the recall bar of clear faces
RECALL_CLEAR_FACE = Bar('recall_face_side_40px', 0.99, 0.98, 'lower', 500, 20)
RECALL_ANY_FACE = Bar('recall_any_visible_face', 0.95, 0.935, 'lower', 1_000)
FALSE_EXCLUSION = Bar('false_exclusion_other_photos', 0.05, 0.06, 'upper', 2_000)
# Excluded-identity photos in created outputs: 0 of every seeded photo; measured by the memories
# evaluation (lane L-C5), not here.

# The fit: t_exclude is the highest grid cosine at or below the review threshold that still meets
# RECALL_ANY_FACE on the fit half; the context margin is the widest step below it that keeps the rate of
# faces linked to a wrong person within FALSE_EXCLUSION.
MARGIN_GRID = (0.02, 0.04, 0.06, 0.08, 0.10)
EVENT_SIZE = 8  # photos of one identity written into one made-up event
EVENT_GAP_MINUTES = 3  # minutes between the photos of an event
EVENT_SPACING_DAYS = 2  # days between events
FIRST_EVENT = '2019-01-05 10:00:00'
SWEEP_POLL_SECONDS = 2.0
TERMINAL = {'completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'}

EXIT_BARS_MISSED = 1
EXIT_NO_FIT = 2
EXIT_TOO_FEW = 3


class Reader(Protocol):
    def get(self, path: str, **params: Any) -> Any: ...


class Api(Reader, Protocol):
    def post(self, path: str, body: dict[str, Any]) -> Any: ...


class HttpApi:
    """The project's routes over HTTP; every call has a timeout and a failed status raises."""

    def __init__(self, base_url: str, project: str, timeout: float = 60.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)
        self._prefix = f'/curation/projects/{project}'

    def get(self, path: str, **params: Any) -> Any:
        r = self._client.get(self._prefix + path, params=params or None)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, body: dict[str, Any]) -> Any:
        r = self._client.post(self._prefix + path, json=body)
        r.raise_for_status()
        return r.json()


# ------------------------------------------------------------------ bars


def judge(bar: Bar, k: int, n: int, identities: int) -> dict[str, Any]:
    """The rate of ``k`` in ``n`` against ``bar``: ``verdict`` is pass, fail or too_few."""
    row = rate(k, n)
    row['bar'] = bar.name
    row['identities'] = identities
    if n < bar.min_photos or identities < bar.min_identities:
        row['verdict'] = 'too_few'
    elif bar.side == 'lower':
        ok = row['rate'] >= bar.point and row['lower95'] >= bar.bound
        row['verdict'] = 'pass' if ok else 'fail'
    else:
        ok = row['rate'] <= bar.point and row['upper95'] <= bar.bound
        row['verdict'] = 'pass' if ok else 'fail'
    return row


def exit_code(rows: list[dict[str, Any]]) -> int:
    verdicts = {r['verdict'] for r in rows}
    if 'fail' in verdicts:
        return EXIT_BARS_MISSED
    return EXIT_TOO_FEW if 'too_few' in verdicts else 0


# ------------------------------------------------------------------ the fit


def fit_half(f: people.Faces, seed: int) -> people.Faces:
    return people.take(f, ho.fit_mask(f.identity, seed))


def new_face_links(
    f: people.Faces, seed: int, auto: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best-person cosine, whether that person is the face's identity and whether its identity has a
    library person, for every new face (the split of ``people.assign``)."""
    codes = np.unique(f.identity, return_inverse=True)[1].astype(np.int64)
    perm = np.random.default_rng(seed).permutation(len(codes))
    cut = int(len(codes) * people.LIBRARY_SHARE)
    lib, new = np.sort(perm[:cut]), np.sort(perm[cut:])
    persons = ho.library_persons(f.emb[lib], codes[lib], auto)
    if not persons.members:
        return np.empty(0, np.float32), np.empty(0, bool), np.empty(0, bool)
    who, score = ho.best_person(f.emb[new], f.emb[lib], persons, people.REFERENCE_LIMIT)
    return score, codes[new] == persons.identity[who], np.isin(codes[new], persons.identity)


def fit_thresholds(f: people.Faces, seed: int, face_model: str) -> tuple[dict[str, Any], int]:
    """``t_exclude`` and the context margin, from the fit half of the pooled sets only."""
    fit = fit_half(f, seed)
    result: dict[str, Any] = {
        'face_model': face_model,
        'seed': seed,
        'faces_fit': len(fit.emb),
        'identities_fit': len(np.unique(fit.identity)),
    }
    auto = people.fit_auto(fit, seed)['fitted_auto_cosine']
    if auto is None:
        result['verdict'] = 'no accept cosine meets the precision bar on the fit half'
        return result, EXIT_NO_FIT
    score, correct, eligible = new_face_links(fit, seed, auto)
    ceiling = min(people.REVIEW, auto)
    t_exclude = None
    for t in sorted((c for c in people.AUTO_GRID if c <= ceiling), reverse=True):
        row = judge(
            RECALL_ANY_FACE, int((eligible & correct & (score >= t)).sum()), int(eligible.sum()), 0
        )
        if (
            row['rate'] is not None
            and row['rate'] >= RECALL_ANY_FACE.point
            and row['lower95'] >= RECALL_ANY_FACE.bound
        ):
            t_exclude = float(t)
            break
    if t_exclude is None:
        result['verdict'] = 'no cosine at or below the review threshold meets the recall bar'
        return result, EXIT_NO_FIT
    margin = 0.0
    for step in MARGIN_GRID:
        wrong = int(((score >= t_exclude - step) & ~correct).sum())
        row = rate(wrong, len(score))
        if row['rate'] > FALSE_EXCLUSION.point or row['upper95'] > FALSE_EXCLUSION.bound:
            break
        margin = step
    result.update(
        {
            't_exclude': t_exclude,
            'context_margin': margin,
            'accept_cosine': auto,
            'verdict': 'fitted',
        }
    )
    return result, 0


# ------------------------------------------------------------------ the test library


def photo_records(path: Path) -> list[dict[str, Any]]:
    """Every image of a stored extraction: file, identity and the side in px of its main face (null: no face)."""
    z = np.load(path)
    n = len(z['files'])
    row, _ = ft.main_face(z['face_img'], z['box'], n)
    out = []
    for i in range(n):
        side = None
        if row[i] >= 0:
            box = z['box'][row[i]]
            side = float(
                np.sqrt(
                    max((box[2] - box[0]) * z['width'][i], 0)
                    * max((box[3] - box[1]) * z['height'][i], 0)
                )
            )
        out.append(
            {'file': str(z['files'][i]), 'identity': str(z['identity'][i]), 'face_side_px': side}
        )
    return out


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


def write_exif_time(path: Path, taken: str) -> None:
    from exiftool import ExifToolHelper

    with ExifToolHelper() as et:
        et.set_tags(
            str(path), {'EXIF:DateTimeOriginal': taken}, params=['-overwrite_original', '-n']
        )


def prepare(
    records: list[dict[str, Any]],
    images: Path,
    work: Path,
    seed: int,
    writer: Any = write_exif_time,
) -> dict[str, Any]:
    """Copy the held-out identities' photos into ``work`` with capture times; write ``manifest.json``."""
    import shutil

    excluded, kept = split_identities([r['identity'] for r in records], seed)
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
    manifest = {'seed': seed, 'photos': photos}
    (work / 'manifest.json').write_text(json.dumps(manifest))
    return manifest


# ------------------------------------------------------------------ scoring against the API


def ingest(api: Api, photos: list[dict[str, Any]], root: str) -> None:
    for p in photos:
        if not p.get('image_id'):
            body = api.post(
                '/ingest/image', {'path': f'{root}/{p["file"]}', 'source': 'library_eval_exclusion'}
            )
            if body.get('status') != 'success':
                raise SystemExit(f'ingest of a photo failed: status {body.get("status")}')
            p['image_id'] = body['image_id']


def person_of(api: Api, image_ids: list[str]) -> str | None:
    """The person most of the identity's photos hold a face of, or ``None``."""
    votes: dict[str, int] = {}
    for image_id in image_ids:
        for person in api.get(f'/library/photos/{image_id}')['people']:
            votes[person['person_id']] = votes.get(person['person_id'], 0) + 1
    return max(votes, key=lambda p: votes[p]) if votes else None


def wait_sweep(api: Api, job_id: str, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = api.get(f'/jobs/{job_id}')['status']
        if status in TERMINAL:
            return str(status)
        time.sleep(SWEEP_POLL_SECONDS)
    raise SystemExit(f'sweep job did not finish within {timeout:.0f} s')


def exclude_identities(api: Api, photos: list[dict[str, Any]], timeout: float) -> int:
    """One ``person`` rule at ``block`` per excluded identity; returns the identities with no person."""
    no_person = 0
    for who in sorted({p['identity'] for p in photos if p['excluded']}):
        person = person_of(api, [p['image_id'] for p in photos if p['identity'] == who])
        if person is None:
            no_person += 1
            continue
        rule = api.post(
            '/library/exclusions', {'subject_kind': 'person', 'subject': person, 'level': 'block'}
        )
        if rule.get('sweep_job_id'):
            wait_sweep(api, rule['sweep_job_id'], timeout)
    return no_person


def is_excluded(api: Api, image_id: str) -> bool:
    return bool(api.get(f'/library/photos/{image_id}').get('excluded_by'))


def score(
    api: Api, photos: list[dict[str, Any]], sweep_timeout: float
) -> tuple[dict[str, Any], int]:
    """Exclude the seeded identities, then read every photo's state; the result document and exit code."""
    no_person = exclude_identities(api, photos, sweep_timeout)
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
        'recall_no_visible_face': {
            **rate(k, n),
            'identities': who,
            'note': 'reported; a bar only if lane L-B5 ships',
        },
        'identities_without_person': no_person,
        'output_leak': 'not measured (memories evaluation, lane L-C5)',
    }
    return result, exit_code(rows)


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
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument(
        '--images', type=Path, help='folder the stored extraction names its files under'
    )
    ap.add_argument('--work', type=Path)
    ap.add_argument('--project')
    ap.add_argument('--api', default='http://localhost:4603')
    ap.add_argument('--ingest-root', help='the path of --work as the API container sees it')
    ap.add_argument('--sweep-timeout', type=float, default=1800.0)
    return ap


def main(argv: list[str] | None = None, api: Api | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.fit:
        if not args.sets or not args.face_model:
            ap.error('--fit needs --set and --face-model')
        faces = people.pool({name: people.load_set(name, path) for name, path in args.sets})
        result, code = fit_thresholds(faces, args.seed, args.face_model)
        print(json.dumps(result, indent=1, default=float))
        return code
    if args.prepare:
        if len(args.sets) != 1 or not args.images or not args.work:
            ap.error('--prepare needs one --set, --images and --work')
        manifest = prepare(photo_records(args.sets[0][1]), args.images, args.work, args.seed)
        print(json.dumps({'photos': len(manifest['photos'])}))
        return 0
    if not args.project or not args.work:
        ap.error('scoring needs --project and --work')
    client = api or HttpApi(args.api, args.project)
    manifest = json.loads((args.work / 'manifest.json').read_text())
    if args.ingest_root:
        ingest(client, manifest['photos'], args.ingest_root)
        (args.work / 'manifest.json').write_text(json.dumps(manifest))
    if any(not p.get('image_id') for p in manifest['photos']):
        ap.error('the manifest has photos with no image id: pass --ingest-root')
    result, code = score(client, manifest['photos'], args.sweep_timeout)
    for row in result['bars']:
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {row["rate"]}, '
            f'lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f}, identities {row["identities"]})'
        )
    print(json.dumps({k: v for k, v in result.items() if k != 'bars'}, default=float))
    return code


if __name__ == '__main__':
    sys.exit(main())
