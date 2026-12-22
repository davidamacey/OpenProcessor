#!/usr/bin/env python3
"""Text-on-an-object evaluation through the running product (chapter 5, lane PT-E).

    python -I scripts/bench/library_eval_plate_text.py [--project <workspace slug>] \
        --profile <region profile file> --work <empty dir> --data <set dir> \
        [--ingest-root <--work as the API sees it>] [--data-api-root <--data as the API sees it>] \
        [--api http://127.0.0.1:4603] [--out <file>]

The project must be a workspace (default ``plate-text-eval``): the text routes refuse a library. When the
API runs in a container, the import reads the COCO file and the photos by their container paths, so give
``--ingest-root`` and ``--data-api-root`` (the same shape as the other library evaluation scripts).

Run R7 (``docs/research/plate_reading_eval.md``) measured two readers on the public OpenALPR end-to-end set
(444 photos, one text file each). This script measures the same set again through the product: it sets the
library's text mode to ``raw``, saves and activates the given region profile with ``plate_text`` on and
the recogniser of one reader (a profile revision per reader), pauses the project's region stage (so a profile
detector cannot replace the hand boxes before they are checked), imports the set's rectangles as suggestions
(``label_trust`` ``suggestion``: stored ``proposed`` boxes), accepts them through ``POST regions/batch_box_state``
as the stand-in for the person who checked the truth boxes (the set becomes person-validated and locked),
resumes the stage, re-reads them (``POST region_text/reread``, whose answer is a job reference) and scores each reader with the
metrics of R7's ``score.py``. Only the boxes the import brought are scored, and a re-read whose own run
(``GET region_text/runs``, found by the job's id) read fewer boxes than matched the truth is refused. The bars are not moved: the script reports what R7's rules give and whether each reader's exact
match falls inside the 95 % Wilson interval of R7's row for that reader.

Registered before any score (the constants below; never moved, a missed expectation is recorded with its cause):

- exact match per region and overall, each with k, n and a Wilson interval (``score.wilson``);
- a reader passes when its exact match, overall and per region, lies inside the Wilson interval of R7's row;
- the confident tier is "not shown": the test half has 222 boxes and the bound needs 1,227 agreed boxes
  (368 clean confident readings at 30 % coverage), reported with its k and n;
- the vote is "not measured": it needs at least 30 groups of at least 3 photos with the same text.

Output: counts, rates and identifiers only; no reading is printed or written. Needs the stack; the statistics
and the matching are offline code with unit tests (``tests/scripts/test_plate_text_eval.py``).

Exit codes: 0 every reader passes, 1 a reader falls outside R7's interval or a registered status differs,
2 the registered constants are inconsistent, 3 the policy was refused, 4 boxes do not match the truth,
5 a job failed or timed out or the re-read read too few boxes, 6 another route refused (its answer body is
printed; a batch accept that answers a conflict or an invalid target is one), 7 the project is missing or is a
library, 8 the profile names no detector and the stack has no ready one (``_eval_api.EXIT_PRECONDITION``).
"""

from __future__ import annotations

import argparse
import json
import posixpath
import sys
from pathlib import Path
from typing import Any, NamedTuple

import httpx
from PIL import Image


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import HttpApi, paged, refuse, wait_job
from scripts.lib import api_auth
from scripts.research.plates import score
from scripts.research.plates.read_plates import photo_path
from src.domain.region_text import normalize


TEXT_ROUTE = '/region_text'
STAGE_ROUTE = '/region_stage'
EXIT_OK = 0
EXIT_MISSED = 1
EXIT_UNREGISTERED = 2
EXIT_POLICY = 3
EXIT_MATCH = 4
EXIT_JOB = 5
EXIT_ROUTE = 6
EXIT_PROJECT = 7
DEFAULT_PROJECT = 'plate-text-eval'
EVAL_NAME_SUFFIX = '_text_eval'
# The row ``GET /models/status`` serves for the ingest detector (``src/services/training/promoted_models.py``)
DETECTOR_FRIENDLY_NAME = 'Primary Item Proposer'
DETECTOR_MODEL_TYPE = 'TensorRT detection'
ERROR_BODY_CHARS = 500
# The ``detector`` of a box an import wrote (``region_labels.py``); a region-stage box has a model's name.
IMPORT_DETECTOR = 'import'

REGIONS = ('us', 'eu', 'br')
ALL = 'all'
TODAYS = 'todays'
LINE_READER = 'line_reader'  # the value of the profile field ``text_recognizer`` that lane T1 added
DEFAULT_API = 'http://127.0.0.1:4603'
DEFAULT_ROW = 'cct-s-v2-global-model'  # the R7 row that the line reader is held to
MATCH_TOLERANCE = 0.002  # normalised box edge, covers the rounding of a stored box
JOB_TIMEOUT_S = 3600.0
PAGE_LIMIT = 500
IMAGE_PAGE_LIMIT = 200  # the images list serves at most 200 a page
JOB_DONE = frozenset({'completed', 'completed_with_errors'})

# R7's rows: (exact, n) on all 444 photos and per region (results table and "By region" of
# docs/research/plate_reading_eval.md; region counts are the reported rates times the region sizes).
R7_ROWS: dict[str, dict[str, tuple[int, int]]] = {
    TODAYS: {ALL: (338, 444), 'us': (146, 222), 'eu': (86, 108), 'br': (106, 114)},
    'cct-s-v2-global-model': {
        ALL: (401, 444),
        'us': (190, 222),
        'eu': (100, 108),
        'br': (111, 114),
    },
    'cct-xs-v2-global-model': {
        ALL: (394, 444),
        'us': (188, 222),
        'eu': (100, 108),
        'br': (106, 114),
    },
}
# The registered statuses of the two parts that cannot be shown on this set.
EXPECTED_TIER = 'not_shown'
EXPECTED_VOTE = 'not_measured'
TIER_MIN_BOXES = score.TIER_MIN_BOXES  # 1,227: 368 clean confident readings at 30 % coverage
VOTE_MIN_GROUPS = score.MIN_GROUPS_MEASURED  # groups of at least score.MIN_GROUP photos


# ------------------------------------------------------------------ registered rules


def require_registered() -> None:
    """Refuse to score when the registered constants do not hold together (exit 2)."""
    for reader, row in R7_ROWS.items():
        total_k = sum(row[r][0] for r in REGIONS)
        total_n = sum(row[r][1] for r in REGIONS)
        if (total_k, total_n) != row[ALL]:
            raise ValueError(
                f'registered row {reader}: regions {total_k}/{total_n} differ from {row[ALL]}'
            )
    if TIER_MIN_BOXES != 1227 or VOTE_MIN_GROUPS != 30 or score.MIN_GROUP != 3:
        raise ValueError('the registered tier and vote minimums of score.py changed')


# ------------------------------------------------------------------ the truth


class Truth(NamedTuple):
    id: str
    region: str
    text: str  # the product's normalised text; compared, never printed
    box: tuple[float, float, float, float]  # normalised x1, y1, x2, y2
    file_name: str  # relative to ``<data>/endtoend``
    width: int
    height: int
    rect: tuple[int, int, int, int]  # x, y, w, h in pixels


def load_truth(root: Path) -> list[Truth]:
    """One row per photo of ``<root>/endtoend/<region>/*.txt`` (name, x, y, w, h, text, tab separated)."""
    rows: list[Truth] = []
    for region in REGIONS:
        folder = root / 'endtoend' / region
        for txt in sorted(folder.glob('*.txt')):
            name, x, y, w, h, text = txt.read_text().strip().split('\t')
            photo = photo_path(folder, name)
            with Image.open(photo) as img:
                width, height = img.size
            x0, y0, rw, rh = max(int(x), 0), max(int(y), 0), int(w), int(h)
            box = (
                x0 / width,
                y0 / height,
                min(x0 + rw, width) / width,
                min(y0 + rh, height) / height,
            )
            rows.append(
                Truth(
                    f'{region}/{txt.stem}',
                    region,
                    normalize(text),
                    box,
                    f'{region}/{photo.name}',
                    width,
                    height,
                    (x0, y0, rw, rh),
                )
            )
    return rows


def build_coco(truth: list[Truth], class_name: str) -> dict[str, Any]:
    """The rectangles as one COCO file (image paths relative to ``<data>/endtoend``)."""
    images, annotations = [], []
    for i, row in enumerate(truth, start=1):
        images.append(
            {'id': i, 'file_name': row.file_name, 'width': row.width, 'height': row.height}
        )
        annotations.append(
            {
                'id': i,
                'image_id': i,
                'category_id': 1,
                'bbox': list(row.rect),
                'area': row.rect[2] * row.rect[3],
                'iscrowd': 0,
            }
        )
    return {
        'images': images,
        'annotations': annotations,
        'categories': [{'id': 1, 'name': class_name}],
    }


def class_name_of(profile: dict[str, Any]) -> str:
    """The marked class, read from the profile file (never written in this script)."""
    name = profile.get('region_class_name')
    if not isinstance(name, str) or not name:
        raise ValueError('the region profile file names no region_class_name')
    return name


# ------------------------------------------------------------------ the product's answer


def box_matches(box_norm: list[float], truth: list[Truth]) -> list[Truth]:
    """The truth rows whose rectangle equals ``box_norm`` within ``MATCH_TOLERANCE``."""
    return [
        t
        for t in truth
        if len(box_norm) == 4
        and max(abs(a - b) for a, b in zip(box_norm, t.box, strict=True)) <= MATCH_TOLERANCE
    ]


def match_crops(
    crops: list[dict[str, Any]], truth: list[Truth], names: dict[str, str]
) -> dict[str, tuple[str, str]]:
    """``truth id -> (crop id, box id)``. A box is compared only with the truth rows of its own
    picture (``names``: image id -> the stored file name, which is the photo's base name); a box that
    matches no row or several rows is left out, and so is a box the import did not bring (a region-stage
    box on the same photo can never stand in for a truth box). Two frames of one plate share a box, not a picture."""
    by_name: dict[str, list[Truth]] = {}
    for t in truth:
        by_name.setdefault(posixpath.basename(t.file_name), []).append(t)
    found: dict[str, tuple[str, str]] = {}
    for crop in crops:
        own = by_name.get(names.get(crop.get('image_id') or '', ''), [])
        for box in crop.get('region_boxes') or []:
            if box.get('detector') != IMPORT_DETECTOR:
                continue
            hits = box_matches(box.get('bbox_norm') or [], own)
            if len(hits) == 1 and hits[0].id not in found:
                found[hits[0].id] = (crop['crop_id'], box['box_id'])
    return found


def read_texts(
    crops: list[dict[str, Any]], matched: dict[str, tuple[str, str]]
) -> dict[str, tuple[str, str | None]]:
    """``truth id -> (normalised text or '', text_tier)`` of the matched boxes."""
    by_ref = {
        (crop['crop_id'], box['box_id']): box
        for crop in crops
        for box in crop.get('region_boxes') or []
    }
    out: dict[str, tuple[str, str | None]] = {}
    for truth_id, ref in matched.items():
        box = by_ref.get(ref, {})
        out[truth_id] = (normalize(box.get('text') or ''), box.get('text_tier'))
    return out


# ------------------------------------------------------------------ scoring


def rate_row(k: int, n: int) -> dict[str, Any]:
    low, high = score.wilson(k, n) if n else (0.0, 1.0)
    return {'k': k, 'n': n, 'rate': k / n if n else 0.0, 'wilson_low': low, 'wilson_high': high}


def exact_rows(
    truth: list[Truth], texts: dict[str, tuple[str, str | None]]
) -> dict[str, dict[str, Any]]:
    """Exact match overall and per region, plus the confusable-folded rate."""
    out: dict[str, dict[str, Any]] = {}
    for key in (ALL, *REGIONS):
        part = [t for t in truth if key in (ALL, t.region)]
        k = sum(score.exact(texts[t.id][0], t.text) for t in part)
        folded = sum(score.exact(texts[t.id][0], t.text, folded=True) for t in part)
        out[key] = {**rate_row(k, len(part)), 'folded_k': folded}
    return out


def judge(
    rows: dict[str, dict[str, Any]], registered: dict[str, tuple[int, int]]
) -> dict[str, str]:
    """``within`` when the rate lies inside the Wilson interval of R7's row for the same part."""
    verdict: dict[str, str] = {}
    for key, (k, n) in registered.items():
        low, high = score.wilson(k, n)
        verdict[key] = 'within' if low <= rows[key]['rate'] <= high else 'outside'
    return verdict


def paired(
    truth: list[Truth], a: dict[str, tuple[str, str | None]], b: dict[str, tuple[str, str | None]]
) -> dict[str, Any]:
    right_a = [float(score.exact(a[t.id][0], t.text)) for t in truth]
    right_b = [float(score.exact(b[t.id][0], t.text)) for t in truth]
    only_a = sum(x > y for x, y in zip(right_a, right_b, strict=True))
    only_b = sum(y > x for x, y in zip(right_a, right_b, strict=True))
    diff, low, high = score.paired_bootstrap(right_a, right_b)
    return {
        'n': len(truth),
        'difference': diff,
        'ci_low': low,
        'ci_high': high,
        'only_first': only_a,
        'only_second': only_b,
        'mcnemar_p': score.mcnemar_exact(only_a, only_b),
    }


def tier_part(truth: list[Truth], texts: dict[str, tuple[str, str | None]]) -> dict[str, Any]:
    """The confident tier: counts only; the bar needs ``TIER_MIN_BOXES`` agreed boxes."""
    k = sum(texts[t.id][1] == score.TIER_CONFIDENT for t in truth)
    return {
        'status': score.tier_status(len(truth), False),
        'k': k,
        'n': len(truth),
        'min_boxes': TIER_MIN_BOXES,
    }


def vote_part(truth: list[Truth]) -> dict[str, Any]:
    groups = score.same_plate_groups({t.id: t.text for t in truth})
    measured = score.vote_measurable(len(groups))
    return {
        'status': 'measured' if measured else 'not_measured',
        'groups': len(groups),
        'min_groups': VOTE_MIN_GROUPS,
    }


def score_run(
    truth: list[Truth], reads: dict[str, dict[str, tuple[str, str | None]]], rows: dict[str, str]
) -> dict[str, Any]:
    """The report for the readers in ``reads`` (name -> texts); ``rows`` maps a reader to its R7 row."""
    report: dict[str, Any] = {'readers': {}}
    for name, texts in reads.items():
        exact = exact_rows(truth, texts)
        report['readers'][name] = {
            'exact': exact,
            'r7_row': rows[name],
            'verdict': judge(exact, R7_ROWS[rows[name]]),
            'tier': tier_part(truth, texts),
        }
    names = list(reads)
    if len(names) == 2:
        report['paired'] = paired(truth, reads[names[0]], reads[names[1]])
    report['vote'] = vote_part(truth)
    return report


def passed(report: dict[str, Any]) -> bool:
    """Every reader inside R7's intervals, the tier and the vote at their registered statuses."""
    inside = all(v == 'within' for r in report['readers'].values() for v in r['verdict'].values())
    tier = all(r['tier']['status'] == EXPECTED_TIER for r in report['readers'].values())
    return inside and tier and report['vote']['status'] == EXPECTED_VOTE


# ------------------------------------------------------------------ the product's routes


def _status(exc: httpx.HTTPStatusError) -> int:
    return exc.response.status_code


def wait_for(api: HttpApi, job_id: str) -> None:
    """Wait for a job with the shared client's ``wait_job``; a job that ended badly raises
    ``RuntimeError`` and one that outlived ``JOB_TIMEOUT_S`` raises ``TimeoutError``."""
    try:
        status = wait_job(api, job_id, JOB_TIMEOUT_S)
    except SystemExit as exc:
        raise TimeoutError(str(exc)) from exc
    if status not in JOB_DONE:
        raise RuntimeError(f'job {job_id} ended {status}')


def set_policy_raw(api: HttpApi) -> None:
    """``PUT privacy`` to plate mode ``raw``, keeping the display actions the row has (the first PUT creates the
    row: its revision reads 0 before; ``off`` reads nothing)."""
    current = api.get('/privacy')
    api.put(
        '/privacy',
        {
            'plate_mode': 'raw',
            'faces': current['faces'],
            'plates': current['plates'],
            'expected_revision': current['revision'],
        },
    )


def ready_detector(api: HttpApi) -> str:
    """The name of the stack's ingest detector when the frame engine reports it ``ready``; refuses when there is none."""
    ready = [
        str(row['name'])
        for row in api.get('/models/status')['models']
        if row.get('kind') == 'frame_engine'
        and row.get('status') == 'ready'
        and row.get('friendly_name') == DETECTOR_FRIENDLY_NAME
        and row.get('model_type') == DETECTOR_MODEL_TYPE
    ]
    if not ready:
        refuse(
            'the profile names no detector and the stack reports no ready detector, so it can never '
            'produce a box and the product refuses it (no_candidate_source): start a detector or the '
            'segmenter (OP_SEGMENTER_URL)'
        )
    return ready[0]


def save_profile(api: HttpApi, profile: dict[str, Any], recogniser: dict[str, Any]) -> None:
    """Save the profile with ``plate_text`` on and the recogniser of one reader, and activate it.
    Each reader is its own profile revision: ``text_recognizer`` is a profile field, not a request.
    A file with no ``detector_model`` is segmenter-only, and a stack without a segmenter refuses it (422
    ``no_candidate_source``: it could never produce a box). The evaluation imports the rectangles and
    never detects, so the stack's ready detector is named as the candidate source: R7's readers were
    measured on hand-made boxes too, and the text read does not depend on which leg found the box.
    The name is the file's plus ``EVAL_NAME_SUFFIX``: the example files under ``examples/region_profiles/``
    are also the read-only templates of their name (revision ``null``), which no route overwrites."""
    name = f'{profile["name"]}{EVAL_NAME_SUFFIX}'
    body = {k: v for k, v in profile.items() if k != 'name' and not k.startswith('_')}
    body.update(recogniser)
    body['plate_text'] = True
    if not body.get('detector_model'):
        body['detector_model'] = ready_detector(api)
    try:
        doc = api.post('/region_profiles', {'name': name, 'description': '', 'body': body})
    except httpx.HTTPStatusError as exc:
        if _status(exc) != 409:
            raise
        current = api.get(f'/region_profiles/{name}')
        doc = api.put(
            f'/region_profiles/{name}',
            {'expected_revision': current['revision'], 'body': body},
        )
    api.post(
        f'/region_profiles/{name}/activate',
        {'revision': doc.get('revision'), 'expected_active': active_profile(api)},
    )


def active_profile(api: HttpApi) -> dict[str, Any] | None:
    """What is active now, as the activation's optimistic check wants it: the stored ``{name, revision}``,
    or null while no profile was ever activated through the store (a re-run, or the second reader, finds
    the previous activation and would otherwise be refused 409 ``active_conflict``)."""
    current = api.get('/region_profiles/active')
    return current['active'] if current.get('source') == 'stored' else None


def require_workspace(api: HttpApi) -> None:
    """The text routes refuse a library (409 ``project_is_library``), so refuse before any write."""
    try:
        row = api.get('')
    except httpx.HTTPStatusError as exc:
        if _status(exc) == 404:
            raise ProjectRefusedError(
                'the project does not exist: create it as a workspace'
            ) from exc
        raise
    if row.get('kind') != 'workspace':
        raise ProjectRefusedError(
            f'the project is a {row.get("kind")}: plate text is a workspace setting'
        )


def import_rectangles(
    api: HttpApi, args: argparse.Namespace, coco: dict[str, Any], class_name: str
) -> None:
    """Write the COCO file under ``--work`` and import it. The API reads the files itself, so it is
    given the paths as it sees them (``--ingest-root`` for ``--work``, ``--data-api-root`` for ``--data``)
    when it runs in a container."""
    work: Path = args.work
    work.mkdir(parents=True, exist_ok=True)
    annotations = work / 'annotations.json'
    annotations.write_text(json.dumps(coco))
    api_work = Path(args.ingest_root) if args.ingest_root else work
    api_data = Path(args.data_api_root) if args.data_api_root else args.data
    request = {
        'source': {
            'path': str(api_work),
            'format': 'coco',
            'coco_annotations': [
                {
                    'path': str(api_work / 'annotations.json'),
                    'images_dir': str(api_data / 'endtoend'),
                }
            ],
        },
        'mapping': [{'dataset_class': class_name, 'action': 'region'}],
        'options': {'source_tag': 'plate_text_eval', 'label_trust': 'suggestion'},
    }
    job = api.post('/datasets/imports', request)
    if not job.get('reused') and job.get('job_id'):
        wait_for(api, job['job_id'])


def list_crops(api: HttpApi) -> list[dict[str, Any]]:
    return list(paged(api, '/crops', 'crops', limit=PAGE_LIMIT))


def image_names(api: HttpApi) -> dict[str, str]:
    """``image id -> stored file name`` of every image of the project (the crop wire names only the id)."""
    return {
        row['image_id']: row['file_name']
        for row in paged(api, '/images', 'items', limit=IMAGE_PAGE_LIMIT)
    }


def box_write_limit(api: HttpApi) -> int:
    """The most boxes one ``batch_box_state`` call may name, as ``GET regions/vocabulary`` serves it
    (``region_profile.limits.max_boxes_per_write``; ``region_profile`` is null while no profile is active)."""
    profile = api.get('/regions/vocabulary')['region_profile']
    if profile is None:
        raise RouteRefusedError('regions/vocabulary names no active region profile')
    return int(profile['limits']['max_boxes_per_write'])


def accept_boxes(api: HttpApi, matched: dict[str, tuple[str, str]]) -> None:
    """Accept the matched import boxes as the person who checked the truth (human route, so each box
    gets a ``box_state_set`` claim and its set becomes locked). Any ``conflicts`` or ``invalid`` answer
    is a refusal."""
    targets = [{'crop_id': crop, 'box_id': box} for crop, box in matched.values()]
    size = box_write_limit(api)
    for start in range(0, len(targets), size):
        answer = api.post(
            '/regions/batch_box_state',
            {'targets': targets[start : start + size], 'state': 'accepted'},
        )
        if answer.get('conflicts') or answer.get('invalid'):
            raise RouteRefusedError(
                f'batch_box_state refused: {len(answer.get("conflicts") or [])} conflicts, '
                f'{len(answer.get("invalid") or [])} invalid'
            )


def run_of_job(api: HttpApi, job_id: str) -> dict[str, Any]:
    """The ``reread`` run that belongs to ``job_id`` (the newest run may be a vote or a region pass)."""
    for run_row in paged(api, f'{TEXT_ROUTE}/runs', 'runs', limit=PAGE_LIMIT):
        if run_row.get('job_id') == job_id and run_row.get('trigger') == 'reread':
            return run_row
    raise ReadRefusedError(f'job {job_id} left no re-read run')


def reread(api: HttpApi, expected: int) -> None:
    """``POST region_text/reread`` over every item with the profile's own recogniser; it answers a
    ``JobRefWire``, whose ``id`` is the job to wait on. The job's own run must have read at least
    ``expected`` boxes: a run that read none is a refusal, never a score of empty texts."""
    job = api.post(f'{TEXT_ROUTE}/reread', {'filter': None})
    wait_for(api, job['id'])
    counts = run_of_job(api, job['id']).get('counts') or {}
    read = int(counts.get('boxes_read') or 0)
    if read < expected:
        raise ReadRefusedError(
            f'the re-read read {read} of {expected} boxes (counts: '
            f'{json.dumps(counts, sort_keys=True)})'
        )


def reader_recognisers(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The profile fields of each reader the file offers: today's recogniser always, and the line
    reader when the file names its model and version."""
    out: dict[str, dict[str, Any]] = {TODAYS: {'text_recognizer': 'ocr'}}
    model, version = profile.get('text_line_reader_model'), profile.get('text_line_reader_version')
    if model and version:
        out[LINE_READER] = {
            'text_recognizer': LINE_READER,
            'text_line_reader_model': model,
            'text_line_reader_version': version,
        }
    return out


def run(args: argparse.Namespace, api: HttpApi) -> dict[str, Any]:
    """Set up through the routes, read with each reader the profile offers, score. Raises on a refusal."""
    profile = json.loads(Path(args.profile).read_text())
    class_name = class_name_of(profile)
    truth = load_truth(args.data)
    require_workspace(api)
    try:
        set_policy_raw(api)
    except httpx.HTTPStatusError as exc:
        if _status(exc) == 422:
            raise PolicyRefusedError(_status(exc)) from exc
        raise
    reads: dict[str, dict[str, tuple[str, str | None]]] = {}
    matched: dict[str, tuple[str, str]] | None = None
    for reader, recogniser in reader_recognisers(profile).items():
        save_profile(api, profile, recogniser)
        if matched is None:
            matched = import_and_accept(api, args, truth, class_name)
        reread(api, len(matched))
        crops = list_crops(api)
        reads[reader] = read_texts(crops, matched)
    rows = {TODAYS: TODAYS, LINE_READER: args.reader_row}
    return score_run(truth, reads, {r: rows[r] for r in reads})


def import_and_accept(
    api: HttpApi, args: argparse.Namespace, truth: list[Truth], class_name: str
) -> dict[str, tuple[str, str]]:
    """Import the rectangles, match them and accept them with the project's region stage paused.

    A profile that names a detector (the shipped plate profile does) runs the region stage on the imported
    vehicles, and its newer generation of machine boxes hides the import's ``proposed`` boxes before they can be
    matched. Paused (``POST region_stage/pause``: the stage fetches nothing for the project and loses nothing),
    the hand boxes are accepted first; after the resume the stage still runs, but a box set a person closed
    keeps the generation it saw (``src/domain/fold_boxes.py``). The stage is resumed on every way out."""
    api.post(STAGE_ROUTE + '/pause', {})
    try:
        import_rectangles(api, args, build_coco(truth, class_name), class_name)
        matched = match_crops(list_crops(api), truth, image_names(api))
        if len(matched) != len(truth):
            raise MatchRefusedError(len(matched), len(truth))
        accept_boxes(api, matched)
    finally:
        api.post(STAGE_ROUTE + '/resume', {})
    return matched


class RouteRefusedError(Exception):
    """A route answered 200 but refused part of the write (exit 6)."""


class ReadRefusedError(RuntimeError):
    """The re-read read fewer boxes than the truth names, or left no run (exit 5)."""


class PolicyRefusedError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f'the policy PUT answered {status}: OP_PLATE_TEXT_MAX_MODE must allow raw')
        self.status = status


class ProjectRefusedError(Exception):
    """The project is missing or is a library (exit 7): nothing was written."""


class MatchRefusedError(Exception):
    def __init__(self, matched: int, expected: int) -> None:
        super().__init__(f'{matched} of {expected} boxes matched the truth uniquely')


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        '--project',
        default=DEFAULT_PROJECT,
        help=f'a workspace project that exists (default {DEFAULT_PROJECT}); a library is refused',
    )
    p.add_argument(
        '--profile',
        required=True,
        type=Path,
        help='region profile file (JSON) with region_class_name',
    )
    p.add_argument(
        '--work', required=True, type=Path, help='folder for the COCO file (outside the tree)'
    )
    p.add_argument('--api', default=DEFAULT_API)
    api_auth.add_api_key_argument(p)
    p.add_argument(
        '--data', required=True, type=Path, help='the public set folder that holds endtoend/'
    )
    p.add_argument(
        '--ingest-root',
        help='the path of --work as the API container sees it (default: --work itself)',
    )
    p.add_argument(
        '--data-api-root',
        help='the path of --data as the API container sees it (default: --data itself)',
    )
    p.add_argument('--reader-row', default=DEFAULT_ROW, choices=[r for r in R7_ROWS if r != TODAYS])
    p.add_argument(
        '--out', type=Path, default=None, help='aggregates file under artifacts_local/research/R7'
    )
    return p


def error_line(exc: httpx.HTTPError) -> str:
    """The error text, with the refusing route's answer body when there is one (its reason codes)."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f'{exc}: {exc.response.text[:ERROR_BODY_CHARS]}'
    return str(exc)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_registered()
    except ValueError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return EXIT_UNREGISTERED
    try:
        report = run(
            args, HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
        )
    except ProjectRefusedError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return EXIT_PROJECT
    except PolicyRefusedError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_POLICY
    except RouteRefusedError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ROUTE
    except MatchRefusedError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_MATCH
    except (TimeoutError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_JOB
    except httpx.HTTPError as exc:
        print(error_line(exc), file=sys.stderr)
        return EXIT_ROUTE
    if args.out:
        score.write_aggregates(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return EXIT_OK if passed(report) else EXIT_MISSED


if __name__ == '__main__':
    sys.exit(main())
