"""Rows A-R3, A-R4 and A-C1 of plan 17 (section 3.3): the landmark models and the landmarker crop against references.

    python -m scripts.research.photo_quality.mesh_parity mediapipe ROWS.json --root CEW_DIR --model M.task --out ROWS2.json
    python -m scripts.research.photo_quality.mesh_parity crops ROWS.json --set cew|genki --root DIR --out PREFIX
    python -m scripts.research.photo_quality.mesh_parity points PREFIX MESH.b8.f32 --out POINTS.f32
    python -m scripts.research.photo_quality.mesh_parity litert PREFIX --model M.task --out REF.npz --points POINTS.f32
    python -m scripts.research.photo_quality.mesh_parity r3 PREFIX REF.npz --native NATIVE_DIR
    python -m scripts.research.photo_quality.mesh_parity r4 --set PREFIX NATIVE32_DIR NATIVE16_DIR [--set ...]
    python -m scripts.research.photo_quality.mesh_parity c1 ROWS.json PREFIX MESH.b8.f32 SCORES.b8.f32

``mediapipe`` adds to each row of ``product_path collect mesh`` MediaPipe's own Face Landmarker on the same image
(``mediapipe`` 1.3.0, CPU, ``--model`` the bundle: its own detector and crop): the largest face's 478 points in
image pixels and its closed score (run in the research venv that holds ``mediapipe``).

``crops`` cuts, from the rows ``product_path collect`` wrote (each found face's SCRFD box and five points in
image pixels), the crop the expressions branch feeds the landmarker: ``landmark_crop`` and its turned map
(``engine/crates/frame_engine/src/branches/faces/align.rs``, ported line for line) sampled as the
``warp_faces`` kernel samples it (``kernels/faces_warp.cu``: one bilinear tap at the output index, 0 outside
the frame, ``rint`` and clamp), on the image the engine was sent. Only faces the branch judges get a crop (both
box sides at least ``min_side_px``). ``PREFIX.u8`` holds the turned crops as ``faces_rs/tests/real_model_gpu.rs``
reads them, ``PREFIX.json`` each crop's row and map.

``points`` projects the 146 points of the blendshape subset of each mesh (straight crop pixels) to image pixels
by the crop's straight map (``LandmarkCrop::project``), the harness's ``blendshape`` input.

``litert`` runs the LiteRT FP32 reference (``ai_edge_litert`` 2.4.1, builtin CPU kernels, one thread) on the
straight crops (the bundle's own normalisation, ``x / 255``), writes the subset points of its own meshes in image
pixels to ``--points`` (the input the native blendshape run of A-R3 reads, so both sides get the same points) and
runs its blendshape model on them.

``r3`` judges the native FP32 files (``NATIVE_DIR/{mesh,mesh_again,scores,scores_again}.{b8,b1}.f32``) against
LiteRT: landmark values and blendshape scores max abs, BI-1 (batch 8 against alone, and two runs). ``r4``
judges native FP16 against native FP32 (``eyes_closed``, ``smile`` max abs; the decision at each cut). ``c1``
judges our 478 points in image pixels (the mesh projected by each crop's map) against MediaPipe's own Face
Landmarker (the ``mediapipe`` field ``product_path collect mesh`` wrote), normalised by MediaPipe's
inter-ocular distance (outer eye corners 33 and 263), and the eyes decision of the engine against MediaPipe's
at the frozen cut. Every bar is read from the ``expressions`` profile of ``scripts/bench/parity_gates.json``;
this module holds none. Numbers only; a row that misses is reported, never re-run with another value.

Docs read: plan 17 sections 3.2 and 3.3; ``ai_edge_litert.interpreter.Interpreter`` 2.4.1 (``model_content``,
``num_threads``, ``experimental_op_resolver_type``); MediaPipe v1.3.0 ``face_landmarks_detector_graph.cc``
(the landmarker reads RGB scaled to 0-1).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
SIDE = 256
SCALE = 1.5
POINTS = 478
MESH_VALUES = POINTS * 3
SCORES = 52
EYE_CORNERS = (33, 263)
MIN_SIDE_PX = 64
PRESENCE_MIN = 0.5
EYES_CLOSED_CUT = 0.3456573486328125  # R5c (plan 17 section 3.1)
SMILE_CUT = 0.3236  # R5 (plan 17 section 3.1)


class ParityError(RuntimeError):
    """A file or row cannot be judged as registered; the message says why."""


def _landmarker_module() -> Any:
    sys.path.insert(0, str(REPO / 'export'))
    from weights import face_landmarker

    return face_landmarker


def bars() -> dict[str, dict[str, Any]]:
    """The checks of the ``expressions`` profile, by id."""
    from scripts.native_parity._common import GateInputError, load_profile

    try:
        profile = load_profile(name='expressions')
    except GateInputError as exc:
        raise ParityError(str(exc)) from exc
    return {c['id']: c for c in profile['checks']}


def _holds(check: Mapping[str, Any], value: float) -> bool:
    if math.isnan(value):
        return False
    bar = float(check['value'])
    return value <= bar if check['op'] == '<=' else value >= bar


def judged(checks: Mapping[str, Mapping[str, Any]], values: Mapping[str, float]) -> dict[str, Any]:
    """Each check's value, bar and verdict, and whether all hold."""
    out = {
        cid: {
            'value': values[cid],
            'bar': f'{checks[cid]["op"]} {checks[cid]["value"]}',
            'passes': _holds(checks[cid], values[cid]),
        }
        for cid in values
    }
    return {'checks': out, 'passes': all(v['passes'] for v in out.values())}


# ----------------------------------------------------------------------------------------- the crop


def landmark_crop(
    box: Sequence[float], marks: Sequence[float]
) -> tuple[list[float], list[float], float] | None:
    """``landmark_crop`` of ``align.rs``: centre, size (box times 1.5) and rotation (eye 0 to eye 1 level),
    in f64 from the engine's f32 values; ``None`` for an empty box or a value that is not finite."""
    x1, y1, x2, y2 = (float(np.float32(v)) for v in box)
    w, h = x2 - x1, y2 - y1
    ex0, ey0, ex1, ey1 = (float(np.float32(v)) for v in marks[:4])
    if not (w > 0 and h > 0) or not all(
        math.isfinite(v) for v in (x1, y1, x2, y2, ex0, ey0, ex1, ey1)
    ):
        return None
    angle = 0.0 - math.atan2(-(ey1 - ey0), ex1 - ex0)
    rotation = angle - 2 * math.pi * math.floor((angle + math.pi) / (2 * math.pi))
    return [x1 + w / 2, y1 + h / 2], [w * SCALE, h * SCALE], rotation


def straight(centre: Sequence[float], size: Sequence[float], rotation: float) -> np.ndarray:
    """``LandmarkCrop::straight``: straight crop index to image pixels, ``[[a, b, tx], [c, d, ty]]`` (f64)."""
    sin, cos = math.sin(rotation), math.cos(rotation)
    (w, h), (cx, cy) = size, centre
    a, b = cos * w / SIDE, -sin * h / SIDE
    c, d = sin * w / SIDE, cos * h / SIDE
    return np.array(
        [[a, b, cx - cos * w / 2 + sin * h / 2], [c, d, cy - sin * w / 2 - cos * h / 2]],
        dtype=np.float64,
    )


def turned(m: np.ndarray) -> np.ndarray:
    """``LandmarkCrop::turned``: output index ``u`` of the turned crop reads index ``S - 1 - u`` of the straight one."""
    last = float(SIDE - 1)
    (a, b, tx), (c, d, ty) = m
    return np.array(
        [[-a, -b, a * last + b * last + tx], [-c, -d, c * last + d * last + ty]], dtype=np.float64
    )


def warp(rgb: np.ndarray, inv: np.ndarray) -> np.ndarray:
    """``warp_faces`` with one tap: the ``[3, S, S]`` uint8 crop of ``rgb`` (H x W x 3) under ``inv`` (f32)."""
    m = inv.astype(np.float32).ravel()
    oy, ox = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    sx = m[0] * ox + m[1] * oy + m[2]
    sy = m[3] * ox + m[4] * oy + m[5]
    fx, fy = np.floor(sx), np.floor(sy)
    ax, ay = sx - fx, sy - fy
    x0, y0 = fx.astype(np.int64), fy.astype(np.int64)
    one = np.float32(1.0)
    weights = (
        ((one - ax) * (one - ay), 0, 0),
        (ax * (one - ay), 1, 0),
        ((one - ax) * ay, 0, 1),
        (ax * ay, 1, 1),
    )
    h, w = rgb.shape[:2]
    src = rgb.astype(np.float32)
    acc = np.zeros((SIDE, SIDE, 3), dtype=np.float32)
    # the kernel's order: row y0 (x0, x0 + 1), then row y0 + 1 (x0, x0 + 1)
    for wt, dx, dy in weights:
        x, y = x0 + dx, y0 + dy
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        px = src[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        acc += np.where(inside[..., None], wt[..., None] * px, np.float32(0.0))
    out = np.clip(np.rint(acc), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out.transpose(2, 0, 1))


@functools.cache
def _files(root: Path, kind: str) -> dict[str, Path]:
    """The image files of a set by the ``id`` its rows carry (the file name)."""
    from scripts.research.photo_quality import eyes, product_path

    if kind == 'cew':
        return {p.name: p for p, _ in product_path.cew_files(root)}
    return {p.name: p for p, _, _ in eyes.read_genki(root)}


def _image(args: argparse.Namespace, row: Mapping[str, Any]) -> np.ndarray:
    """The image a row was collected from, as the engine was sent it (RGB)."""
    from PIL import Image

    with Image.open(_files(args.root, getattr(args, 'set', 'cew'))[row['id']]) as img:
        return np.asarray(img.convert('RGB'))


def mediapipe(args: argparse.Namespace) -> dict[str, Any]:
    from scripts.research.photo_quality import eyes

    rows = json.loads(args.rows.read_text())
    lm = eyes.Landmarker(args.model)
    found = 0
    try:
        for row in rows:
            faces = lm.detect(_image(args, row), points=True)
            row['mediapipe'] = (
                {'points': faces[0]['points'], 'closed': faces[0]['closed']} if faces else None
            )
            found += bool(faces)
    finally:
        lm.close()
    args.out.write_text(json.dumps(rows))
    return {'images': len(rows), 'mediapipe_found': found}


def crops(args: argparse.Namespace) -> dict[str, Any]:
    rows = json.loads(args.rows.read_text())
    blobs, index = [], []
    for row in rows:
        if not row.get('found'):
            continue
        x1, y1, x2, y2 = row['box']
        if x2 - x1 < MIN_SIDE_PX or y2 - y1 < MIN_SIDE_PX:
            continue
        crop = landmark_crop(row['box'], row['points'])
        if crop is None:
            continue
        m = straight(*crop)
        blobs.append(warp(_image(args, row), turned(m)))
        index.append({'id': row['id'], 'straight': m.tolist()})
    args.out.with_suffix('.u8').write_bytes(b''.join(b.tobytes() for b in blobs))
    args.out.with_suffix('.json').write_text(json.dumps({'set': args.set, 'crops': index}))
    return {'set': args.set, 'rows': len(rows), 'crops': len(index)}


# ----------------------------------------------------------------------------------------- files


def _f32(path: Path, n: int) -> np.ndarray:
    values = np.fromfile(path, dtype='<f4')
    if n == 0 or values.size % n:
        raise ParityError(f'{path}: {values.size} values do not split into {n} rows')
    return values.reshape(n, -1)


def _index(prefix: Path) -> list[dict[str, Any]]:
    crops: list[dict[str, Any]] = json.loads(prefix.with_suffix('.json').read_text())['crops']
    return crops


def _straight_crops(prefix: Path, n: int) -> np.ndarray:
    turned_crops = np.fromfile(prefix.with_suffix('.u8'), dtype=np.uint8).reshape(n, 3, SIDE, SIDE)
    return np.ascontiguousarray(turned_crops[:, :, ::-1, ::-1].transpose(0, 2, 3, 1))


def project(
    index: Sequence[Mapping[str, Any]], mesh: np.ndarray, which: Sequence[int]
) -> np.ndarray:
    """Points ``which`` of each mesh (straight crop pixels) in image pixels, f32 as ``project`` casts."""
    out = np.empty((len(index), len(which), 2), dtype=np.float32)
    for k, crop in enumerate(index):
        (a, b, tx), (c, d, ty) = crop['straight']
        xy = mesh[k, :MESH_VALUES].reshape(POINTS, 3)[list(which), :2].astype(np.float64)
        out[k, :, 0] = (a * xy[:, 0] + b * xy[:, 1] + tx).astype(np.float32)
        out[k, :, 1] = (c * xy[:, 0] + d * xy[:, 1] + ty).astype(np.float32)
    return out


def subset_points(prefix: Path, mesh_file: Path) -> np.ndarray:
    index = _index(prefix)
    return project(index, _f32(mesh_file, len(index)), _landmarker_module().LANDMARK_SUBSET)


def reduce_scores(scores: np.ndarray) -> np.ndarray:
    """``[n, 2]``: ``eyes_closed`` = the lower blink, ``smile`` = the mean smile, by name."""
    names = _landmarker_module().BLENDSHAPE_NAMES
    s = scores[:, :SCORES].astype(np.float64)
    blink = s[:, [names.index('eyeBlinkLeft'), names.index('eyeBlinkRight')]]
    smile = s[:, [names.index('mouthSmileLeft'), names.index('mouthSmileRight')]]
    return np.stack([blink.min(axis=1), smile.mean(axis=1)], axis=1)


def presence(mesh: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-mesh[:, MESH_VALUES].astype(np.float64)))


# ----------------------------------------------------------------------------------------- LiteRT


def litert(args: argparse.Namespace) -> dict[str, Any]:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    fl = _landmarker_module()
    members = fl.read_bundle(args.model)
    index = _index(args.prefix)
    crops_hwc = _straight_crops(args.prefix, len(index))
    lm_spec, _ = fl.read_graph(members[fl.LANDMARKER_MEMBER], fl.KINDS['landmarker'])
    want = [int(o['ref'][1:]) for o in lm_spec['outputs']]

    def interpreter(member: bytes) -> Any:
        it = Interpreter(
            model_content=member,
            num_threads=1,
            experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        it.allocate_tensors()
        return it

    lm = interpreter(members[fl.LANDMARKER_MEMBER])
    mesh = np.empty((len(index), MESH_VALUES + 1), dtype=np.float32)
    for k, crop in enumerate(crops_hwc):
        lm.set_tensor(
            lm.get_input_details()[0]['index'],
            (crop.astype(np.float32) * np.float32(fl.PIXEL_SCALE))[None],
        )
        lm.invoke()
        mesh[k, :MESH_VALUES] = lm.get_tensor(want[0]).reshape(-1)
        mesh[k, MESH_VALUES] = lm.get_tensor(want[1]).reshape(-1)[0]
    points = project(index, mesh, fl.LANDMARK_SUBSET)
    args.points.write_bytes(points.astype('<f4').tobytes())
    bs = interpreter(members[fl.BLENDSHAPES_MEMBER])
    scores = np.empty((len(index), SCORES), dtype=np.float32)
    for k, pts in enumerate(points):
        bs.set_tensor(bs.get_input_details()[0]['index'], pts[None].astype(np.float32))
        bs.invoke()
        scores[k] = bs.get_tensor(bs.get_output_details()[0]['index']).reshape(-1)[:SCORES]
    np.savez(args.out, mesh=mesh, scores=scores)
    return {'crops': len(index), 'out': str(args.out)}


# ----------------------------------------------------------------------------------------- rows


def _bits_equal(a: Path, b: Path) -> float:
    return 1.0 if a.read_bytes() == b.read_bytes() else 0.0


def r3(args: argparse.Namespace) -> dict[str, Any]:
    """A-R3: native FP32 against LiteRT FP32 on the captured crops; BI-1 on both models."""
    n = len(_index(args.prefix))
    ref = np.load(args.ref)
    d = args.native
    mesh = _f32(d / 'mesh.b8.f32', n)
    scores = _f32(d / 'scores.b8.f32', n)
    lm_abs = np.abs(mesh[:, :MESH_VALUES].astype(np.float64) - ref['mesh'][:, :MESH_VALUES])
    sc_abs = np.abs(scores[:, :SCORES].astype(np.float64) - ref['scores'])
    p_abs = np.abs(presence(mesh) - presence(ref['mesh']))
    values = {
        'A-R3-landmarks': float(lm_abs.max()),
        'A-R3-scores': float(sc_abs.max()),
        'A-R3-bi1-batch': min(
            _bits_equal(d / f'{m}.b8.f32', d / f'{m}.b1.f32') for m in ('mesh', 'scores')
        ),
        'A-R3-bi1-repeat': min(
            _bits_equal(d / f'{m}.b8.f32', d / f'{m}_again.b8.f32') for m in ('mesh', 'scores')
        ),
    }
    return {
        'faces': n,
        'landmarks_xy_max_abs': float(lm_abs.reshape(n, POINTS, 3)[:, :, :2].max()),
        'landmarks_p99_abs': float(np.percentile(lm_abs, 99)),
        'presence_max_abs': float(p_abs.max()),
        **judged(bars(), values),
    }


def r4(args: argparse.Namespace) -> dict[str, Any]:
    """A-R4: native FP16 against native FP32, the chain landmarker then blendshapes on the same crops,
    over the faces FP32 judges (presence above 0.5)."""
    e16, e32, pres = [], [], []
    for prefix, f32_dir, f16_dir in args.set:
        n = len(_index(Path(prefix)))
        e32.append(reduce_scores(_f32(Path(f32_dir) / 'scores.b8.f32', n)))
        e16.append(reduce_scores(_f32(Path(f16_dir) / 'scores.b8.f32', n)))
        pres.append(presence(_f32(Path(f32_dir) / 'mesh.b8.f32', n)) > PRESENCE_MIN)
    a, b, keep = np.concatenate(e32), np.concatenate(e16), np.concatenate(pres)
    a, b = a[keep], b[keep]
    diff = np.abs(a - b)
    same_eyes = float(np.mean((a[:, 0] >= EYES_CLOSED_CUT) == (b[:, 0] >= EYES_CLOSED_CUT)))
    same_smile = float(np.mean((a[:, 1] >= SMILE_CUT) == (b[:, 1] >= SMILE_CUT)))
    values = {
        'A-R4-eyes': float(diff[:, 0].max()),
        'A-R4-smile': float(diff[:, 1].max()),
        'A-R4-eyes-decision': same_eyes,
        'A-R4-smile-decision': same_smile,
    }
    return {'judged_faces': int(keep.sum()), 'faces': int(keep.size), **judged(bars(), values)}


def c1(args: argparse.Namespace) -> dict[str, Any]:
    """A-C1: our 478 points (the mesh projected by each crop's map) against MediaPipe's own, and the eyes
    decision of the engine against MediaPipe's, on every image both found and the branch judged."""
    rows = {r['id']: r for r in json.loads(args.rows.read_text())}
    index = _index(args.prefix)
    mesh = _f32(args.mesh, len(index))
    ours = project(index, mesh, range(POINTS)).astype(np.float64)
    errors, same, chain = [], 0, []
    chain_scores = reduce_scores(_f32(args.scores, len(index)))
    pres = presence(mesh)
    for k, crop in enumerate(index):
        row = rows[crop['id']]
        mp = row.get('mediapipe')
        if not (mp and row.get('judged')):
            continue
        theirs = np.asarray(mp['points'], dtype=np.float64)
        iod = float(np.linalg.norm(theirs[EYE_CORNERS[0]] - theirs[EYE_CORNERS[1]]))
        errors.append(
            float(np.linalg.norm(ours[k] - theirs, axis=1).mean()) / iod if iod else math.inf
        )
        same += (row['eyes_closed'] >= EYES_CLOSED_CUT) == (mp['closed'] >= EYES_CLOSED_CUT)
        if pres[k] > PRESENCE_MIN:
            chain.append(abs(chain_scores[k, 0] - row['eyes_closed']))
    if not errors:
        raise ParityError('no face both found and judged')
    values = {
        'A-C1-nme-median': float(np.median(errors)),
        'A-C1-nme-p95': float(np.percentile(errors, 95)),
        'A-C1-decision': same / len(errors),
    }
    found = sum(1 for r in rows.values() if r.get('found'))
    mp_found = sum(1 for r in rows.values() if r.get('mediapipe'))
    return {
        'images': len(rows),
        'engine_found': found,
        'mediapipe_found': mp_found,
        'faces': len(errors),
        'decision_same': same,
        # the crop port is the engine's when the chain off the card gives the engine's own score
        'crop_port_eyes_max_abs': float(max(chain)) if chain else math.nan,
        **judged(bars(), values),
    }


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    me = sub.add_parser('mediapipe')
    me.add_argument('rows', type=Path)
    me.add_argument('--root', type=Path, required=True, help='CEW_DIR')
    me.add_argument('--model', type=Path, required=True, help='face_landmarker.task')
    me.add_argument('--out', type=Path, required=True)
    cr = sub.add_parser('crops')
    cr.add_argument('rows', type=Path)
    cr.add_argument('--set', choices=('cew', 'genki'), required=True)
    cr.add_argument('--root', type=Path, required=True)
    cr.add_argument('--out', type=Path, required=True, help='PREFIX: PREFIX.u8 and PREFIX.json')
    pt = sub.add_parser('points')
    pt.add_argument('prefix', type=Path)
    pt.add_argument('mesh', type=Path)
    pt.add_argument('--out', type=Path, required=True)
    lr = sub.add_parser('litert')
    lr.add_argument('prefix', type=Path)
    lr.add_argument(
        '--model', type=Path, required=True, help='face_landmarker.task (the pinned bundle)'
    )
    lr.add_argument(
        '--points', type=Path, required=True, help='written: the subset points of its own meshes'
    )
    lr.add_argument('--out', type=Path, required=True)
    a3 = sub.add_parser('r3')
    a3.add_argument('prefix', type=Path)
    a3.add_argument('ref', type=Path)
    a3.add_argument('--native', type=Path, required=True)
    a4 = sub.add_parser('r4')
    a4.add_argument(
        '--set',
        nargs=3,
        action='append',
        required=True,
        metavar=('PREFIX', 'FP32_DIR', 'FP16_DIR'),
        help='a crop set and its native FP32 and FP16 runs; repeat per set',
    )
    ac = sub.add_parser('c1')
    ac.add_argument('rows', type=Path)
    ac.add_argument('prefix', type=Path)
    ac.add_argument('mesh', type=Path)
    ac.add_argument('scores', type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    run = {
        'mediapipe': mediapipe,
        'crops': crops,
        'litert': litert,
        'r3': r3,
        'r4': r4,
        'c1': c1,
    }
    try:
        if args.cmd == 'points':
            pts = subset_points(args.prefix, args.mesh)
            args.out.write_bytes(pts.astype('<f4').tobytes())
            result: Any = {'faces': len(pts)}
        else:
            result = run[args.cmd](args)
    except ParityError as exc:
        sys.stderr.write(f'REFUSED: {exc}\n')
        return 2
    sys.stdout.write(json.dumps(result, indent=1, sort_keys=True) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
