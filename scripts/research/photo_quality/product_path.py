"""Steps Q3 and QB of plan 17 (section 3.3): the product path's pipeline-equivalence rows and the blink bursts.

    python -m scripts.research.photo_quality.product_path collect cew --root CEW_DIR --out ROWS.json [--side 64]
    python -m scripts.research.photo_quality.product_path collect genki --root GENKI_DIR --out ROWS.json
    python -m scripts.research.photo_quality.product_path collect eyeblink8 --root FRAMES_DIR --out ROWS.json
    python -m scripts.research.photo_quality.product_path collect mesh --root CEW_DIR --out ROWS.json
    python -m scripts.research.photo_quality.product_path score ROW SETTINGS ... --eyes-cut C --smile-cut S

``collect`` sends each image to the frame engine (``--grpc``, the engine's address) with the plan library ingest
uses for faces plus the ``expressions`` branch, and keeps the largest face: found or not, its box and five SCRFD
points in pixels, its side, ``eyes_closed`` and ``smile`` when the engine judged it, its yaw
(``src.domain.face_geometry.yaw_deg`` on the SCRFD points) and its sharpness
(``src.domain.quality_signals.face_sharpness``). Sets:

- ``cew``: each CEW image (in the order of ``eyes.cew_rows``, so Q0's rows line up) centred at native size on a
  320 x 320 mid-grey canvas; with ``--side 64|128|256`` resized to that side and centred on a 320, 320 or 640
  canvas (the face-size sweep);
- ``genki``: each ``genki4k`` image as it is, with its smile label;
- ``eyeblink8``: every 3rd annotated frame (10 frames/s) of each video, read from ``FRAMES_DIR/<video>/
  <frame:06d>.jpg`` (decoded with ``ffmpeg -i X.avi -start_number 0 DIR/%06d.jpg``) and labelled from the video's
  ``.tag`` file in the same folder: closed when both eyes' fully-closed flags are ``C``, open when the frame is
  in no blink (blink id ``-1``), left out otherwise or when an eye's not-visible flag is not ``X``;
- ``mesh`` (row A-C1): each CEW image as it is, through the engine (run at FP32 for the row). The engine puts
  no landmark point on the wire, so ``mesh_parity`` adds MediaPipe's own side (``mediapipe``) and our 478 points
  (the branch's crop of the SCRFD box and points kept here, the native landmarker on the card, the crop's map
  back to image pixels), and scores the row.

``score`` holds the rows to the bars registered in plan 17 section 3.3, with the frozen cuts given on the command
line (``EYES_CLOSED_CUT`` from R5c, 0.3456573486328125; ``SMILE_CUT`` from R5, 0.3236): nothing is fitted. A row
that misses is reported, never re-run with another value. Q3 eyes scores, on each of the 10 scoring halves of
Q0's splits (``--q0-rows``, the rows ``eyes_refit extract`` wrote), the faces the engine judged. Rows A-R3,
A-R4 and A-C1 are scored by ``mesh_parity``. The output is numbers only; the verdicts go into
``docs/research/photo_quality_eval.md`` (R5c).

Docs read: plan 17 sections 3.1 and 3.3; the Eyeblink8 ``.tag`` format (the authors' archive, 19 fields from the
``#start`` line); tritonclient 2.75 gRPC ``InferenceServerClient.infer``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.research.photo_quality import eyes
from scripts.research.photo_quality.score import wilson
from src.config.engine_client import engine_headers


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

LANDMARKER = 'facemesh_v2'
BLENDSHAPES = 'blendshape_v2'
MIN_SIDE_PX = 64
GREY = 128
NATIVE_CANVAS = 320
SWEEP = {64: 320, 128: 320, 256: 640}  # face side -> canvas side
FRAME_STEP = 3  # 30 frames/s -> 10 frames/s
BURST_PAD_FRAMES = 15  # 0.5 s at 30 frames/s
BAR_PRECISION = 0.90
BAR_RECALL = 0.80
BAR_NOT_FOUND = 0.10
BAR_SMILE = 0.85
BAR_BURST_OPEN = 0.95
SEEDS = range(5)


class RowError(RuntimeError):
    """A set cannot be collected or scored as registered; the message says why."""


# ----------------------------------------------------------------------------------------- inputs


def on_canvas(rgb: np.ndarray, side: int | None) -> np.ndarray:
    """The image centred on a mid-grey canvas: at native size on 320 x 320, or resized to ``side`` on the
    canvas the sweep registers for it."""
    import cv2

    canvas_side = NATIVE_CANVAS if side is None else SWEEP[side]
    img = rgb if side is None else cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    if h > canvas_side or w > canvas_side:
        raise RowError(f'an image of {w} x {h} does not fit the {canvas_side} canvas')
    canvas = np.full((canvas_side, canvas_side, 3), GREY, dtype=np.uint8)
    y, x = (canvas_side - h) // 2, (canvas_side - w) // 2
    canvas[y : y + h, x : x + w] = img
    return canvas


def cew_files(root: Path) -> list[tuple[Path, int]]:
    """``(file, closed label)`` in the order ``eyes.cew_rows`` reads them (closed first, then open)."""
    out = []
    for label, folder in ((1, 'ClosedFace'), (0, 'OpenFace')):
        files = sorted(
            p
            for p in (root / 'dataset_B_FacialImages' / folder).iterdir()
            if p.suffix.lower() in {'.jpg', '.png'}
        )
        out += [(p, label) for p in files]
    return out


@dataclass(frozen=True)
class TagFrame:
    """One annotated Eyeblink8 frame: its id, its blink id (-1 outside a blink) and its truth."""

    frame: int
    blink: int
    truth: str | None  # 'closed', 'open', or None (left out)


def read_tag(text: str) -> list[TagFrame]:
    """The frames of one ``.tag`` file (19 colon-separated fields per line after ``#start``)."""
    lines = text.splitlines()
    try:
        start = lines.index('#start')
    except ValueError as exc:
        raise RowError('a .tag file without a #start line') from exc
    out = []
    for line in lines[start + 1 :]:
        fields = line.strip().split(':')
        if len(fields) != 19:
            continue
        frame, blink = int(fields[0]), int(fields[1])
        left_closed, left_seen, right_closed, right_seen = fields[3:7]
        truth: str | None = None
        if left_seen == 'X' and right_seen == 'X':
            if left_closed == 'C' and right_closed == 'C':
                truth = 'closed'
            elif blink == -1:
                truth = 'open'
        out.append(TagFrame(frame, blink, truth))
    return out


# ----------------------------------------------------------------------------------------- the engine


def expression_plan() -> Any:
    """Library ingest's faces plan plus the ``expressions`` branch; refused when the wire has no such branch."""
    from src.domain import frame_engine_wire as wire
    from src.services.engine_faces import FACE_CONFIDENCE, face_spec

    spec_type = getattr(wire, 'ExpressionSpec', None)
    if spec_type is None or not hasattr(wire.EnginePlan, 'expressions'):
        raise RowError('the frame engine wire has no expressions branch (plan 17 lane CQ2)')
    try:
        expressions = spec_type(
            landmarker=LANDMARKER, blendshapes=BLENDSHAPES, min_side_px=MIN_SIDE_PX
        )
    except TypeError as exc:
        raise RowError(f'ExpressionSpec differs from plan 17 section 3.2: {exc}') from exc
    plan_type: Any = wire.EnginePlan  # its ``expressions`` field and branch arrive with lane CQ2
    return plan_type(
        branches=('faces', 'expressions'), faces=face_spec(FACE_CONFIDENCE), expressions=expressions
    )


def _wire_name(name: str) -> str:
    from src.domain import frame_engine_outputs as engine_out

    value = getattr(engine_out, name, None)
    if not isinstance(value, str):
        raise RowError(f'the frame engine wire has no {name} output (plan 17 section 3.2)')
    return value


def largest_face(outputs: Mapping[str, np.ndarray], width: int, height: int) -> dict[str, Any]:
    """The largest face of one engine answer and what the expressions branch said about it."""
    from src.domain.face_geometry import yaw_deg
    from src.domain.quality_signals import face_sharpness

    boxes = np.asarray(outputs['face_boxes'], dtype=np.float64).reshape(-1, 4)
    if not len(boxes):
        return {'found': False}
    sides = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    i = int(np.argmax(sides))
    marks = np.asarray(outputs['face_landmarks'], dtype=np.float64).reshape(-1, 10)[i]
    norm = [v / (width if k % 2 == 0 else height) for k, v in enumerate(marks.tolist())]
    scores = np.asarray(outputs[_wire_name('FACE_EXPRESSIONS')], dtype=np.float64).reshape(-1, 2)
    judged = bool(np.asarray(outputs[_wire_name('FACE_EXPRESSED')]).reshape(-1)[i])
    sums = np.asarray(outputs['face_blur_sums']).reshape(-1, 3)
    return {
        'found': True,
        'box': boxes[i].tolist(),
        'points': marks.tolist(),
        'side_px': float(sides[i]),
        'judged': judged,
        'eyes_closed': float(scores[i, 0]) if judged else None,
        'smile': float(scores[i, 1]) if judged else None,
        'yaw_deg': yaw_deg(norm, width, height),
        'sharpness': face_sharpness(sums[i : i + 1], boxes[i : i + 1], width, height)[0],
    }


def _ask(client: Any, plan_json: bytes, rgb: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    import cv2
    import tritonclient.grpc as grpcclient

    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire

    ok, png = cv2.imencode('.png', rgb[:, :, ::-1])
    if not ok:
        raise RowError('an image could not be encoded')
    inputs = []
    for name, value in ((wire.IMAGE, png.tobytes()), (wire.PLAN, plan_json)):
        inp = grpcclient.InferInput(name, [1], 'BYTES')
        inp.set_data_from_numpy(np.array([value], dtype=np.object_))
        inputs.append(inp)
    result = client.infer(wire.MODEL_NAME, inputs, client_timeout=300, headers=engine_headers())
    status = result.as_numpy(engine_out.STATUS)[0].decode()
    if status != wire.STATUS_OK:
        raise RowError(f'the engine answered {status}')
    return {n: result.as_numpy(n) for n in names}


# ----------------------------------------------------------------------------------------- collect


def _images(args: argparse.Namespace) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """``(row head, RGB image)`` of every image of the set, in the registered order."""
    from PIL import Image

    def rgb(path: Path) -> np.ndarray:
        with Image.open(path) as img:
            return np.asarray(img.convert('RGB'))

    if args.set in ('cew', 'mesh'):
        for path, label in cew_files(args.root):
            image = rgb(path) if args.set == 'mesh' else on_canvas(rgb(path), args.side)
            yield {'id': path.name, 'closed_label': label}, image
    elif args.set == 'genki':
        for path, smile, yaw in eyes.read_genki(args.root):
            yield {'id': path.name, 'smile_label': smile, 'label_yaw': yaw}, rgb(path)
    else:
        for video in sorted(p for p in args.root.iterdir() if p.is_dir()):
            (tag,) = sorted(video.glob('*.tag'))
            for f in read_tag(tag.read_text(encoding='latin-1')):
                if f.frame % FRAME_STEP:
                    continue
                path = video / f'{f.frame:06d}.jpg'
                if not path.is_file():
                    raise RowError(f'{path}: a frame the tag names is not decoded')
                head = {'id': f'{video.name}/{f.frame}', 'video': video.name}
                yield {**head, 'frame': f.frame, 'blink': f.blink, 'truth': f.truth}, rgb(path)


def collect(args: argparse.Namespace) -> list[dict[str, Any]]:
    import tritonclient.grpc as grpcclient

    plan_json = expression_plan().to_json().encode()
    face = ['face_boxes', 'face_landmarks', 'face_blur_sums']
    names = [*face, _wire_name('FACE_EXPRESSIONS'), _wire_name('FACE_EXPRESSED')]
    client = grpcclient.InferenceServerClient(args.grpc)
    rows = []
    for head, image in _images(args):
        h, w = image.shape[:2]
        got = _ask(client, plan_json, image, names)
        rows.append({**head, **largest_face(got, w, h)})
    return rows


# ----------------------------------------------------------------------------------------- score


def _pr(rows: Sequence[Mapping[str, Any]], cut: float, positive: str) -> dict[str, Any]:
    """Precision and recall of ``eyes_closed >= cut`` against ``positive`` rows, with Wilson intervals."""
    pred = [r['eyes_closed'] >= cut for r in rows]
    truth = [r['truth'] == positive for r in rows]
    tp = sum(p and t for p, t in zip(pred, truth, strict=True))
    predicted, actual = sum(pred), sum(truth)
    precision = tp / predicted if predicted else 0.0
    recall = tp / actual if actual else 0.0
    return {
        'n': len(rows),
        'tp': tp,
        'precision': precision,
        'precision_wilson95': wilson(tp, predicted),
        'recall': recall,
        'recall_wilson95': wilson(tp, actual),
        'passes': precision >= BAR_PRECISION and recall >= BAR_RECALL,
    }


def _not_found(rows: Sequence[Mapping[str, Any]]) -> float:
    return 1 - sum(bool(r['found']) for r in rows) / max(len(rows), 1)


def q3_eyes(
    rows: Sequence[Mapping[str, Any]], q0_rows: Sequence[Mapping[str, Any]], cut: float
) -> dict[str, Any]:
    """Q3 eyes (and each size of the sweep): the 10 scoring halves of Q0's splits, no fitting."""
    if len(rows) != len(q0_rows):
        raise RowError(
            f'{len(rows)} engine rows against {len(q0_rows)} Q0 rows: not the same images'
        )
    usable = [i for i, r in enumerate(q0_rows) if eyes.select_faces([r])]
    halves = []
    for seed in SEEDS:
        a, b = eyes.halves(len(usable), seed)
        for scoring in (b, a):
            ids = [usable[k] for k in scoring]
            judged = [
                {**rows[i], 'truth': 'closed' if rows[i]['closed_label'] else 'open'}
                for i in ids
                if rows[i]['found'] and rows[i].get('judged')
            ]
            unjudged = sum(1 for i in ids if rows[i]['found'] and not rows[i].get('judged'))
            halves.append(
                {'seed': seed, 'q0_n': len(ids), 'unjudged': unjudged, **_pr(judged, cut, 'closed')}
            )
    not_found = _not_found(rows)
    return {
        'halves': halves,
        'passing': sum(h['passes'] for h in halves),
        'not_found_share': not_found,
        'passes': all(h['passes'] for h in halves) and not_found <= BAR_NOT_FOUND,
    }


def q3_smile(rows: Sequence[Mapping[str, Any]], cut: float) -> dict[str, Any]:
    """Q3 smile on ``genki4k``: judged faces of at least 64 px and yaw at most 0.35 rad, agreement per half."""
    usable = [
        r
        for r in rows
        if r['found']
        and r.get('judged')
        and r['side_px'] >= MIN_SIDE_PX
        and abs(math.radians(r['yaw_deg'])) <= eyes.MAX_YAW
    ]
    halves = []
    for seed in SEEDS:
        a, b = eyes.halves(len(usable), seed)
        for scoring in (b, a):
            agree = sum(
                (usable[i]['smile'] >= cut) == bool(usable[i]['smile_label']) for i in scoring
            )
            n = len(scoring)
            share = agree / n if n else 0.0
            halves.append(
                {
                    'seed': seed,
                    'n': n,
                    'agreement': share,
                    'wilson95': wilson(agree, n),
                    'passes': share >= BAR_SMILE,
                }
            )
    return {'usable': len(usable), 'halves': halves, 'passes': all(h['passes'] for h in halves)}


def qb_frames(rows: Sequence[Mapping[str, Any]], cut: float) -> dict[str, Any]:
    """QB frames: the pooled precision and recall over the labelled, judged frames; each video reported."""
    labelled = [r for r in rows if r['truth'] is not None]
    judged = [r for r in labelled if r['found'] and r.get('judged')]
    pooled = _pr(judged, cut, 'closed')
    not_found = _not_found(rows)
    videos = sorted({r['video'] for r in rows})
    return {
        'pooled': pooled,
        'videos': {v: _pr([r for r in judged if r['video'] == v], cut, 'closed') for v in videos},
        'labelled': len(labelled),
        'unjudged': sum(1 for r in labelled if r['found'] and not r.get('judged')),
        'not_found_share': not_found,
        'passes': pooled['passes'] and not_found <= BAR_NOT_FOUND,
    }


def pick_top(frames: Sequence[Mapping[str, Any]], cut: float) -> Mapping[str, Any] | None:
    """The best pick's ``eyes_open`` tier, then ``face_sharpness``: open eyes first, the sharpest face among
    them; a frame with no judged face is never on top while a judged one exists."""
    judged = [f for f in frames if f['found'] and f.get('judged')]
    if not judged:
        return None
    return max(judged, key=lambda f: (f['eyes_closed'] < cut, f['sharpness']))


def qb_bursts(rows: Sequence[Mapping[str, Any]], cut: float) -> dict[str, Any]:
    """QB bursts: each annotated blink with 0.5 s before and after at 10 frames/s; the top frame must be open."""
    by_video: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_video.setdefault(r['video'], []).append(r)
    bursts = open_top = no_pick = 0
    for frames in by_video.values():
        for blink in sorted({f['blink'] for f in frames if f['blink'] != -1}):
            span = [f['frame'] for f in frames if f['blink'] == blink]
            lo, hi = min(span) - BURST_PAD_FRAMES, max(span) + BURST_PAD_FRAMES
            top = pick_top([f for f in frames if lo <= f['frame'] <= hi], cut)
            bursts += 1
            if top is None:
                no_pick += 1
            elif top['blink'] == -1:
                open_top += 1
    share = open_top / bursts if bursts else 0.0
    return {
        'bursts': bursts,
        'open_on_top': open_top,
        'no_judged_frame': no_pick,
        'share': share,
        'wilson95': wilson(open_top, bursts),
        'passes': bursts > 0 and share >= BAR_BURST_OPEN,
    }


def score(args: argparse.Namespace) -> dict[str, Any]:
    rows = json.loads(args.rows.read_text())
    if args.row in ('q3-eyes', 'q3-sweep'):
        if args.q0_rows is None:
            raise RowError(f'{args.row} needs --q0-rows (the rows eyes_refit extract wrote)')
        return q3_eyes(rows, json.loads(args.q0_rows.read_text()), args.eyes_cut)
    if args.row == 'q3-smile':
        return q3_smile(rows, args.smile_cut)
    if args.row == 'qb-frames':
        return qb_frames(rows, args.eyes_cut)
    return qb_bursts(rows, args.eyes_cut)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    col = sub.add_parser('collect')
    col.add_argument('set', choices=('cew', 'genki', 'eyeblink8', 'mesh'))
    col.add_argument('--root', type=Path, required=True)
    col.add_argument('--out', type=Path, required=True)
    col.add_argument('--side', type=int, choices=sorted(SWEEP), default=None)
    col.add_argument('--grpc', default='127.0.0.1:14613', help='the frame engine gRPC address')
    sc = sub.add_parser('score')
    sc.add_argument('row', choices=('q3-eyes', 'q3-sweep', 'q3-smile', 'qb-frames', 'qb-bursts'))
    sc.add_argument('rows', type=Path)
    sc.add_argument('--q0-rows', type=Path, default=None)
    sc.add_argument('--eyes-cut', type=float, required=True)
    sc.add_argument('--smile-cut', type=float, required=True)
    sc.add_argument('--out', type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == 'collect':
            result: Any = collect(args)
        else:
            result = score(args)
    except RowError as exc:
        sys.stderr.write(f'REFUSED: {exc}\n')
        return 2
    text = json.dumps(result, indent=1, sort_keys=True)
    out = getattr(args, 'out', None)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    if args.cmd == 'score':
        sys.stdout.write(text + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
