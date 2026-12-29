#!/usr/bin/env python3
"""Gate 2 integration run of the Rust segmenter (``op-segmenter``), plan phase S, card S4.

A coordinator script for the scratch stack of Gate 2: it needs a running segmenter (a GPU) and is
never run in a lane or in the offline suite. Three steps, each exit 0 green and 1 red, 2 a usage error:

``cascade``     the region cascade's leg: ``GET /health`` keys, then ``POST /segment`` on one crop with
                one prompt, through the API's own client; the reply must be what the cascade reads
                (ordered boxes inside the frame, scores in order and above the floor, at most the
                asked-for count, polygons of 3 to 256 points).
``open-vocab``  the open-vocabulary pass: ``POST /segment/prompts`` through the API's own client
                (``segment_image_prompts_http``) with several prompts, two of them absent from the
                picture, in ONE call; one answer per prompt in order, and each prompt's candidates
                equal the single-prompt ``POST /segment`` answer within the score tolerance.
``parity``      the quality bars against the frozen arm-B reference (``segmenter_parity.py``): every
                image of the reference through ``POST /segment/prompts``, compared per prompt.

Usage (from the repository root, with the project interpreter):

    OP_SEGMENTER_URL=http://127.0.0.1:8000 .venv/bin/python scripts/validation/segmenter_gate2.py \\
        cascade --image crop.jpg --prompt wheel
    ... open-vocab --image street.jpg --prompts "traffic cone,wheel" --absent "unicorn,submarine"
    ... parity --images DIR [--reference FILE] [--ap-measured 41.2]
    ... parity --images DIR --write-reference --reference-url URL --prompts "wheel,traffic cone" \\
        [--absent "unicorn"] [--coco-mask-ap 41.2] [--force]

The reference is the answer of the arm-B service (the Python segmenter, run from a build of the
commit before its deletion, ``c0e8353357^``) to the same public inputs: ``--write-reference`` sends
every image of ``--images`` (public COCO photos only), in file-name order, with the same prompts and
floors, to ``--reference-url`` and writes the answers with sorted keys and rounded numbers, so the
same service and inputs give the same bytes. It refuses to overwrite a file without ``--force``.
The default file is ``artifacts_local/segmenter/arm_b_reference.json`` (git-ignored: up to 5 MB of
polygons next to COCO photos whose licences are per image). Without the file ``parity`` fails and
says how to write it.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


ROOT: Final = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import segmenter_parity as parity

from src.services.detection.segmenter_http import (
    SegmenterCallError,
    SegmentPrompt,
    segment_image_prompts_http,
    segment_once,
    segment_prompts_once,
)
from src.services.detection.segmenter_state import health_status, takes_work


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.detection.segmenter_http import SegmentCandidateData

HEALTH_KEYS: Final = (
    'status',
    'reason',
    'model',
    'device',
    'loaded',
    'instances',
    'max_candidates',
    'default_min_score',
)
MAX_POLYGON_POINTS: Final = 256
DEFAULT_REFERENCE: Final = ROOT / 'artifacts_local' / 'segmenter' / 'arm_b_reference.json'
IMAGE_SUFFIXES: Final = frozenset({'.jpg', '.jpeg'})
REFERENCE_DECIMALS: Final = 6
REFERENCE_MAX_CANDIDATES: Final = 20
REFERENCE_MIN_SCORE: Final = 0.5
SCORE_TOLERANCE: Final = 1e-3
"""Two answers of one prompt (alone and inside a call with other prompts) must agree this closely:
the image is encoded once either way, and the card's determinism row asks for the same numbers."""


def check_health(body: dict[str, Any]) -> list[str]:
    """What is wrong with a ``GET /health`` body; empty when it is the contract's and it takes work
    (one that loads its model on demand is ``loaded: false`` until a call asks for it)."""
    problems = [f'missing key {k!r}' for k in HEALTH_KEYS if k not in body]
    if not takes_work(health_status(body)):
        problems.append(f'not loaded: status {body.get("status")!r}, reason {body.get("reason")!r}')
    return problems


def check_candidates(
    cands: Sequence[SegmentCandidateData], *, max_candidates: int, min_score: float | None
) -> list[str]:
    """What is wrong with one prompt's candidates for the cascade: order, ranges, count, polygons."""
    problems: list[str] = []
    if len(cands) > max_candidates:
        problems.append(f'{len(cands)} candidates, at most {max_candidates} were asked for')
    scores = [c.score for c in cands]
    if scores != sorted(scores, reverse=True):
        problems.append('scores are not best first')
    for i, c in enumerate(cands):
        x1, y1, x2, y2 = c.bbox_norm
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            problems.append(f'candidate {i}: box {c.bbox_norm} is not ordered inside the frame')
        if not 0.0 <= c.score <= 1.0 or (min_score is not None and c.score < min_score):
            problems.append(f'candidate {i}: score {c.score} outside [{min_score}, 1]')
        if c.mask_iou is not None and not 0.0 <= c.mask_iou <= 1.0:
            problems.append(f'candidate {i}: mask_iou {c.mask_iou} outside [0, 1]')
        if c.mask_polygon is not None and not 3 <= len(c.mask_polygon) <= MAX_POLYGON_POINTS:
            problems.append(f'candidate {i}: polygon of {len(c.mask_polygon)} points')
    return problems


def same_answer(
    alone: Sequence[SegmentCandidateData], together: Sequence[SegmentCandidateData]
) -> list[str]:
    """Why a prompt's answer inside a multi-prompt call differs from its single-prompt answer."""
    if len(alone) != len(together):
        return [f'{len(alone)} candidates alone, {len(together)} in the call']
    return [
        f'candidate {i}: score {a.score} alone, {b.score} in the call'
        for i, (a, b) in enumerate(zip(alone, together, strict=True))
        if abs(a.score - b.score) > SCORE_TOLERANCE
        or max(abs(p - q) for p, q in zip(a.bbox_norm, b.bbox_norm, strict=True)) > SCORE_TOLERANCE
    ]


def _fetch_health(url: str) -> dict[str, Any]:
    import httpx

    resp = httpx.get(f'{url.rstrip("/")}/health', timeout=10.0, follow_redirects=False)
    resp.raise_for_status()
    body = resp.json()
    return body if isinstance(body, dict) else {}


def _report(step: str, problems: list[str]) -> int:
    for problem in problems:
        print(f'FAIL {step}: {problem}')
    print(f'{"FAIL" if problems else "PASS"} {step}')
    return 1 if problems else 0


async def run_cascade(url: str, image: Path, prompt: str, max_candidates: int) -> int:
    problems = check_health(_fetch_health(url))
    cands = await segment_once(
        url, image.read_bytes(), prompt, max_candidates=max_candidates, return_masks=True
    )
    print(f'cascade: {len(cands)} candidates for {prompt!r}')
    problems += check_candidates(cands, max_candidates=max_candidates, min_score=None)
    return _report('cascade', problems)


async def run_open_vocab(url: str, image: Path, present: list[str], absent: list[str]) -> int:
    os.environ['OP_SEGMENTER_URL'] = url
    jpeg = image.read_bytes()
    prompts = [SegmentPrompt(text, 20, 0.5) for text in [*present, *absent]]
    problems: list[str] = []
    together = await segment_prompts_once(url, jpeg, prompts, return_masks=True)
    problems += [f'prompt {r.prompt!r}: {r.error}' for r in together if r.error]
    # The API's own client must give the same answer lists and refuse nothing here.
    lists = await segment_image_prompts_http(jpeg, prompts, return_masks=True)
    if len(lists) != len(prompts):
        problems.append(f'{len(lists)} answers for {len(prompts)} prompts')
    for prompt, result in zip(prompts, together, strict=True):
        alone = await segment_once(
            url, jpeg, prompt.text, max_candidates=20, return_masks=True, min_score=0.5
        )
        problems += [
            f'{prompt.text!r}: {p}'
            for p in check_candidates(result.candidates, max_candidates=20, min_score=0.5)
            + same_answer(alone, result.candidates)
        ]
        print(f'open-vocab: {prompt.text!r}: {len(result.candidates)} candidates')
    for text in absent:
        found = next((r for r in together if r.prompt == text), None)
        if found is not None and found.candidates:
            print(f'open-vocab: note: absent prompt {text!r} found {len(found.candidates)}')
    return _report('open-vocab', problems)


def _wire(cand: SegmentCandidateData) -> dict[str, Any]:
    def rounded(value: float) -> float:
        return round(float(value), REFERENCE_DECIMALS)

    return {
        'bbox_norm': [rounded(v) for v in cand.bbox_norm],
        'score': rounded(cand.score),
        'mask_polygon': (
            [[rounded(x), rounded(y)] for x, y in cand.mask_polygon] if cand.mask_polygon else None
        ),
    }


async def write_reference(
    url: str,
    images: Path,
    reference: Path,
    prompts: Sequence[str],
    *,
    coco_mask_ap: float | None,
    force: bool,
) -> int:
    """Write the arm-B reference: every image of ``images`` (by file name) through ``url`` with the
    same prompts and floors; the file is a pure function of the service's answers (sorted keys,
    rounded numbers), so a rerun on the same service and inputs is byte-identical."""
    if reference.exists() and not force:
        print(f'FAIL write-reference: {reference} exists; pass --force to replace it')
        return 1
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files or not prompts:
        print('FAIL write-reference: needs at least one .jpg image and one prompt')
        return 1
    sent = [SegmentPrompt(t, REFERENCE_MAX_CANDIDATES, REFERENCE_MIN_SCORE) for t in prompts]
    entries = []
    for path in files:
        jpeg = path.read_bytes()
        answered = await segment_prompts_once(url, jpeg, sent, return_masks=True)
        for prompt, result in zip(sent, answered, strict=True):
            if result.error:
                msg = f'{path.name} / {prompt.text!r}: {result.error}'
                raise SegmenterCallError(msg)
        entries.append(
            {
                'image': path.name,
                'sha256': hashlib.sha256(jpeg).hexdigest(),
                'prompts': [
                    {
                        'prompt': prompt.text,
                        'max_candidates': REFERENCE_MAX_CANDIDATES,
                        'min_score': REFERENCE_MIN_SCORE,
                        'candidates': [_wire(c) for c in result.candidates],
                    }
                    for prompt, result in zip(sent, answered, strict=True)
                ],
            }
        )
    body: dict[str, Any] = {'images': entries}
    if coco_mask_ap is not None:
        body['coco_mask_ap'] = coco_mask_ap
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(json.dumps(body, sort_keys=True, indent=1) + '\n')
    print(f'write-reference: {len(entries)} images x {len(sent)} prompts -> {reference}')
    return 0


async def run_parity(
    url: str, images: Path, reference: Path, ap_measured: float | None, report: Path | None
) -> int:
    if not reference.is_file():
        print(
            f'FAIL parity: no arm-B reference at {reference}; write it from the reference service '
            'with `parity --write-reference --reference-url URL --prompts ...` (see --help)'
        )
        return 1
    entries = parity.load_reference(reference)
    ref_sets: list[list[parity.Cand]] = []
    got_sets: list[list[parity.Cand]] = []
    for entry in entries:
        jpeg = (images / entry['image']).read_bytes()
        prompts = [
            SegmentPrompt(p['prompt'], int(p.get('max_candidates', 20)), p.get('min_score', 0.5))
            for p in entry['prompts']
        ]
        answered = await segment_prompts_once(url, jpeg, prompts, return_masks=True)
        for sent, ref_prompt, result in zip(prompts, entry['prompts'], answered, strict=True):
            if result.error:
                msg = f'{entry["image"]} / {sent.text!r}: {result.error}'
                raise SegmenterCallError(msg)
            ref_sets.append(parity.cands_from_wire(ref_prompt['candidates']))
            got_sets.append(
                [
                    parity.Cand(
                        c.bbox_norm, c.score, tuple(c.mask_polygon) if c.mask_polygon else None
                    )
                    for c in result.candidates
                ]
            )
    metrics = parity.compare(ref_sets, got_sets)
    ref_ap = _reference_ap(reference)
    ap = (ref_ap, ap_measured) if ref_ap is not None and ap_measured is not None else None
    results = parity.verdict(metrics, ap=ap)
    print(
        f'parity: {metrics.matched} matched of {metrics.reference_total} reference and '
        f'{metrics.got_total} answered; F1 {metrics.f1:.4f} all, {metrics.f1_off_cut:.4f} off the cut; '
        f'{metrics.missing_polygons} matched pairs without a polygon'
    )
    for r in results:
        print(f'{"PASS" if r.ok else "FAIL"} {r.name}: {r.value:.4f} (bar {r.bar})')
    if ap is None:
        print('note: no COCO mask AP given, so this is not a full Gate 2 verdict')
    if report is not None:
        report.write_text(
            json.dumps(
                {'metrics': metrics.__dict__, 'bars': [r.__dict__ for r in results]}, indent=1
            )
        )
    return 0 if all(r.ok for r in results) else 1


def _reference_ap(reference: Path) -> float | None:
    value = json.loads(reference.read_text()).get('coco_mask_ap')
    return float(value) if value is not None else None


def _split(text: str) -> list[str]:
    return [t.strip() for t in text.split(',') if t.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--url', default=os.environ.get('OP_SEGMENTER_URL', ''), help='default $OP_SEGMENTER_URL'
    )
    sub = parser.add_subparsers(dest='step', required=True)
    cascade = sub.add_parser('cascade')
    cascade.add_argument('--image', type=Path, required=True)
    cascade.add_argument('--prompt', required=True)
    cascade.add_argument('--max-candidates', type=int, default=4)
    ov = sub.add_parser('open-vocab')
    ov.add_argument('--image', type=Path, required=True)
    ov.add_argument('--prompts', required=True, help='comma-separated, present in the picture')
    ov.add_argument('--absent', default='', help='comma-separated, absent from the picture')
    par = sub.add_parser('parity')
    par.add_argument('--images', type=Path, required=True)
    par.add_argument(
        '--reference', type=Path, default=DEFAULT_REFERENCE, help='default %(default)s'
    )
    par.add_argument(
        '--write-reference', action='store_true', help='write the reference, no compare'
    )
    par.add_argument(
        '--reference-url', default='', help='the arm-B service (with --write-reference)'
    )
    par.add_argument('--prompts', default='', help='comma-separated (with --write-reference)')
    par.add_argument('--absent', default='', help='comma-separated absent prompts (same)')
    par.add_argument('--coco-mask-ap', type=float, help='arm-B COCO mask AP to store (same)')
    par.add_argument('--force', action='store_true', help='replace an existing reference')
    par.add_argument(
        '--ap-measured', type=float, help='COCO mask AP of this service, from the harness'
    )
    par.add_argument('--report', type=Path, help='write the metrics and bar results here (JSON)')
    return parser


def _main_write_reference(args: argparse.Namespace) -> int:
    url = args.reference_url.split(',')[0].strip()
    if not url:
        print('no reference service: pass --reference-url', file=sys.stderr)
        return 2
    try:
        return asyncio.run(
            write_reference(
                url,
                args.images,
                args.reference,
                [*_split(args.prompts), *_split(args.absent)],
                coco_mask_ap=args.coco_mask_ap,
                force=args.force,
            )
        )
    except (SegmenterCallError, OSError, ValueError) as exc:
        print(f'FAIL write-reference: {exc}')
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.step == 'parity' and args.write_reference:
        return _main_write_reference(args)
    url = args.url.split(',')[0].strip()
    if not url:
        print('no segmenter: pass --url or set OP_SEGMENTER_URL', file=sys.stderr)
        return 2
    try:
        if args.step == 'cascade':
            return asyncio.run(run_cascade(url, args.image, args.prompt, args.max_candidates))
        if args.step == 'open-vocab':
            return asyncio.run(
                run_open_vocab(url, args.image, _split(args.prompts), _split(args.absent))
            )
        return asyncio.run(
            run_parity(url, args.images, args.reference, args.ap_measured, args.report)
        )
    except (SegmenterCallError, OSError, ValueError) as exc:
        print(f'FAIL {args.step}: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
