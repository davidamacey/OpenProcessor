#!/usr/bin/env python3
"""Text-on-an-object evaluation through the running product (chapter 5, lane PT-E).

    python -I scripts/bench/library_eval_identity_text.py --project <slug> --profile <region profile file> \
        --work <empty dir> --data <set dir> [--api http://127.0.0.1:4603] [--out <file>]

Run R7 (``docs/research/identity_text_eval.md``) measured two readers on the public OpenALPR end-to-end set
(444 photos, one text file each). This script measures the same set again through the product: it sets the
library's text mode to ``raw``, saves and activates the given region profile with ``identity_text`` on,
imports the set's rectangles as region boxes, re-reads them and scores each reader with the metrics of R7's
``score.py``. The bars are not moved: the script reports what R7's rules give and whether each reader's exact
match falls inside the 95 % Wilson interval of R7's row for that reader.

Registered before any score (the constants below; never moved, a missed expectation is recorded with its cause):

- exact match per region and overall, each with k, n and a Wilson interval (``score.wilson``);
- a reader passes when its exact match, overall and per region, lies inside the Wilson interval of R7's row;
- the confident tier is "not shown": the test half has 222 boxes and the bound needs 1,227 agreed boxes
  (368 clean confident readings at 30 % coverage), reported with its k and n;
- the vote is "not measured": it needs at least 30 groups of at least 3 photos with the same text.

Output: counts, rates and identifiers only; no reading is printed or written. Needs the stack; the statistics
and the matching are offline code with unit tests (``tests/scripts/test_identity_text_eval.py``).

Exit codes: 0 every reader passes, 1 a reader falls outside R7's interval or a registered status differs,
2 the registered constants are inconsistent, 3 the policy was refused, 4 boxes do not match the truth,
5 a job failed or timed out, 6 another route refused.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import httpx
from PIL import Image


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.identity_text import score
from scripts.research.identity_text.read_plates import photo_path
from src.domain.region_text import normalize


API_PREFIX = os.environ.get('OP_API_PREFIX', '/curation')
EXIT_OK = 0
EXIT_MISSED = 1
EXIT_UNREGISTERED = 2
EXIT_POLICY = 3
EXIT_MATCH = 4
EXIT_JOB = 5
EXIT_ROUTE = 6

REGIONS = ('us', 'eu', 'br')
ALL = 'all'
TODAYS = 'todays'
LINE_READER = 'line_reader'  # the value of the profile field ``text_recognizer`` that lane T1 adds
DEFAULT_API = 'http://127.0.0.1:4603'
DEFAULT_ROW = 'cct-s-v2-global-model'  # the R7 row that the line reader is held to
MATCH_TOLERANCE = 0.002  # normalised box edge, covers the rounding of a stored box
JOB_TIMEOUT_S = 3600.0
JOB_POLL_S = 5.0
HTTP_TIMEOUT_S = 60.0
PAGE_LIMIT = 500
JOB_DONE = frozenset({'completed', 'completed_with_errors'})
JOB_FAILED = frozenset({'failed', 'cancelled', 'interrupted'})

# R7's rows: (exact, n) on all 444 photos and per region (results table and "By region" of
# docs/research/identity_text_eval.md; region counts are the reported rates times the region sizes).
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


def match_crops(crops: list[dict[str, Any]], truth: list[Truth]) -> dict[str, tuple[str, str]]:
    """``truth id -> (crop id, box id)``; a box that matches no row or several rows is left out."""
    found: dict[str, tuple[str, str]] = {}
    for crop in crops:
        for box in crop.get('region_boxes') or []:
            hits = box_matches(box.get('bbox_norm') or [], truth)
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


class RouteError(Exception):
    def __init__(self, status: int, route: str) -> None:
        super().__init__(f'{route} answered {status}')
        self.status = status
        self.route = route


class Api:
    """The project's routes over one HTTP client; tests replace ``request``."""

    def __init__(self, base: str, project: str, client: httpx.Client | None = None) -> None:
        self.prefix = f'{API_PREFIX}/projects/{project}'
        self.client = client or httpx.Client(base_url=base, timeout=HTTP_TIMEOUT_S)

    def request(
        self, method: str, path: str, body: Any = None, params: dict[str, Any] | None = None
    ) -> Any:
        resp = self.client.request(method, f'{self.prefix}{path}', json=body, params=params)
        if resp.status_code >= 400:
            raise RouteError(resp.status_code, f'{method} {path}')
        return resp.json()


def wait_job(
    api: Api,
    job_id: str,
    *,
    timeout: float = JOB_TIMEOUT_S,
    poll: float = JOB_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Poll ``GET /jobs/{id}`` until it ends; ``TimeoutError`` after ``timeout`` seconds."""
    deadline = clock() + timeout
    while True:
        job = api.request('GET', f'/jobs/{job_id}')
        if job['status'] in JOB_DONE:
            return
        if job['status'] in JOB_FAILED:
            raise RuntimeError(f'job {job_id} ended {job["status"]}')
        if clock() >= deadline:
            raise TimeoutError(f'job {job_id} did not finish in {timeout:.0f} s')
        sleep(poll)


def set_policy_raw(api: Api) -> None:
    """``PUT identity_text/policy`` to ``raw`` (the first PUT creates the row; ``off`` reads nothing)."""
    current = api.request('GET', '/identity_text/policy')
    api.request(
        'PUT',
        '/identity_text/policy',
        {'mode': 'raw', 'expected_revision': current.get('revision')},
    )


def save_profile(api: Api, profile: dict[str, Any]) -> str:
    """Save the profile with ``identity_text`` on and activate it; returns its name."""
    name: str = profile['name']
    body = {k: v for k, v in profile.items() if k != 'name' and not k.startswith('_')}
    body['identity_text'] = True
    try:
        doc = api.request(
            'POST', '/region_profiles', {'name': name, 'description': '', 'body': body}
        )
    except RouteError as exc:
        if exc.status != 409:
            raise
        current = api.request('GET', f'/region_profiles/{name}')
        doc = api.request(
            'PUT',
            f'/region_profiles/{name}',
            {'expected_revision': current['revision'], 'body': body},
        )
    api.request('POST', f'/region_profiles/{name}/activate', {'revision': doc.get('revision')})
    return name


def import_rectangles(
    api: Api, work: Path, data: Path, coco: dict[str, Any], class_name: str
) -> None:
    work.mkdir(parents=True, exist_ok=True)
    annotations = work / 'annotations.json'
    annotations.write_text(json.dumps(coco))
    request = {
        'source': {
            'path': str(work),
            'format': 'coco',
            'coco_annotations': [{'path': str(annotations), 'images_dir': str(data / 'endtoend')}],
        },
        'mapping': [{'dataset_class': class_name, 'action': 'region'}],
        'options': {'source_tag': 'identity_text_eval'},
    }
    job = api.request('POST', '/datasets/imports', request)
    if not job.get('reused') and job.get('job_id'):
        wait_job(api, job['job_id'])


def list_crops(api: Api) -> list[dict[str, Any]]:
    crops: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {'limit': PAGE_LIMIT}
        if cursor:
            params['cursor'] = cursor
        page = api.request('GET', '/crops', params=params)
        crops.extend(page['crops'])
        cursor = page.get('next_cursor')
        if not cursor:
            return crops


def reread(api: Api, reader: str | None) -> None:
    """``POST region_text/reread``; ``reader`` is the profile's ``text_recognizer`` override or None."""
    body = {'text_recognizer': reader} if reader else {}
    job = api.request('POST', '/region_text/reread', body)
    wait_job(api, job['job_id'])


def run(args: argparse.Namespace, api: Api) -> dict[str, Any]:
    """Set up through the routes, read with each reader the profile offers, score. Raises on a refusal."""
    profile = json.loads(Path(args.profile).read_text())
    class_name = class_name_of(profile)
    truth = load_truth(args.data)
    try:
        set_policy_raw(api)
    except RouteError as exc:
        if exc.status == 422:
            raise PolicyRefusedError(exc.status) from exc
        raise
    save_profile(api, profile)
    import_rectangles(api, args.work, args.data, build_coco(truth, class_name), class_name)
    readers: list[tuple[str, str | None]] = [(TODAYS, None)]
    if 'text_recognizer' in profile:
        readers.append((LINE_READER, LINE_READER))
    reads: dict[str, dict[str, tuple[str, str | None]]] = {}
    matched: dict[str, tuple[str, str]] | None = None
    for reader, override in readers:
        reread(api, override)
        crops = list_crops(api)
        matched = matched or match_crops(crops, truth)
        if len(matched) != len(truth):
            raise MatchRefusedError(len(matched), len(truth))
        reads[reader] = read_texts(crops, matched)
    rows = {TODAYS: TODAYS, LINE_READER: args.reader_row}
    return score_run(truth, reads, {r: rows[r] for r in reads})


class PolicyRefusedError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(
            f'the policy PUT answered {status}: OP_IDENTITY_TEXT_MAX_MODE must allow raw'
        )
        self.status = status


class MatchRefusedError(Exception):
    def __init__(self, matched: int, expected: int) -> None:
        super().__init__(f'{matched} of {expected} boxes matched the truth uniquely')


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--project', required=True)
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
    p.add_argument(
        '--data', required=True, type=Path, help='the public set folder that holds endtoend/'
    )
    p.add_argument('--reader-row', default=DEFAULT_ROW, choices=[r for r in R7_ROWS if r != TODAYS])
    p.add_argument(
        '--out', type=Path, default=None, help='aggregates file under artifacts_local/research/R7'
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_registered()
    except ValueError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return EXIT_UNREGISTERED
    try:
        report = run(args, Api(args.api, args.project))
    except PolicyRefusedError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_POLICY
    except MatchRefusedError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_MATCH
    except (TimeoutError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_JOB
    except (RouteError, httpx.HTTPError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ROUTE
    if args.out:
        score.write_aggregates(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return EXIT_OK if passed(report) else EXIT_MISSED


if __name__ == '__main__':
    sys.exit(main())
