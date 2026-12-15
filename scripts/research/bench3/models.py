"""The bed's model step: one pinned ONNX set, the stacks' own builds from it, and a manifest of every hash.

Plan 05 section 5.2 "Same weights": A and B build their TensorRT plans from the SAME published v0.7.0 ONNX assets
(the set v0.7.0 published, with its ``manifest.json``), and C converts the SAME
files to safetensors. This module does the checking; the stacks' own tools do the building (``up.sh models``): B runs
``./openprocessor models install --only yolo|faces`` with the set mounted at ``./onnx_assets``; stack A's tag has no ONNX
source variable, so the pinned files are placed where its export reads them. v0.8 retired ``./onnx_assets`` and
``OP_ONNX_ASSET_SOURCE`` (its ``models install`` converts the publishers' own checkpoints), so C runs its own converters
``python -m weights.<family> convert`` (``export/weights/``) in its export image on the pinned ONNX, each of which
accepts an ONNX source and writes ``model.json`` with the SHA-256 of the file it read. The manifest then proves what each
stack really built from.

``verify`` checks the set; ``seed`` copies the three ONNX files into a worktree; ``record`` writes
``models_manifest.json`` (ONNX hashes in the tree, plan hashes, TensorRT version, builder precision from the stack's
model group table); ``check`` refuses unless every stack's ONNX hashes equal the pinned ones and every plan exists.
``up.sh up`` runs ``check`` first. No GPU and no docker here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from src.config.faces import FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER
from src.config.settings import TritonModelConfig
from src.utils.http_download import sha256_file


#: The v0.7.0 ONNX assets of the two face models carry the settings' default model names.
SCRFD = TritonModelConfig.FACE_DETECT_MODEL
ARCFACE = TritonModelConfig.ARCFACE_MODEL


#: ONNX asset name -> where the stacks' export steps read it (``scripts/lib/model_groups.sh``, group ``engines``).
ONNX_PATHS: dict[str, str] = {
    'yolov11_small_end2end': 'models/yolov11_small_end2end/1/model.onnx',
    SCRFD: f'pytorch_models/{SCRFD}.onnx',
    ARCFACE: f'pytorch_models/{ARCFACE}.onnx',
}
#: Plan (Triton model) -> the ONNX asset it is built from, and the precision the group table builds it in.
PLAN_SOURCES: dict[str, tuple[str, str]] = {
    'yolov11_small_trt_end2end': ('yolov11_small_end2end', 'fp16'),
    FRAME_ENGINE_FACE_DETECTOR: (SCRFD, 'fp16'),
    FRAME_ENGINE_FACE_RECOGNISER: (ARCFACE, 'fp16'),
}
MANIFEST = 'models_manifest.json'
#: Where stack C's export container finds the pinned ONNX (its compose, int/v080, mounts ``./cache/pytorch_models`` at /app/pytorch_models).
C_ONNX_DIR = 'cache/pytorch_models/bench_onnx'
#: Stack C's converters on the pinned ONNX: (``weights.<family>`` module, plan model, ONNX asset). Every converter in
#: ``export/weights/`` takes an ONNX source: ``yolo`` an Ultralytics export, ``scrfd`` and ``arcface`` the InsightFace graphs.
C_CONVERSIONS: tuple[tuple[str, str, str], ...] = (
    ('yolo', 'yolov11_small_trt_end2end', 'yolov11_small_end2end'),
    ('scrfd', FRAME_ENGINE_FACE_DETECTOR, SCRFD),
    ('arcface', FRAME_ENGINE_FACE_RECOGNISER, ARCFACE),
)
C_STAGE = 'models/.bench-convert'
RELEASE_URL = 'https://github.com/davidamacey/OpenProcessor/releases/download/v0.7.0'


class ModelsError(RuntimeError):
    """The model set is not the pinned one, or a stack's build is missing: nothing runs."""


def verify_set(onnx_dir: Path) -> dict[str, str]:
    """The pinned SHA-256 of each ONNX asset, after checking the files against the set's own ``manifest.json``."""
    manifest = json.loads((onnx_dir / 'manifest.json').read_text())
    pinned = {m['name']: m['sha256'] for m in manifest['models']}
    out = {}
    for name in ONNX_PATHS:
        if name not in pinned:
            raise ModelsError(f'{onnx_dir}: the set has no asset {name}')
        got = sha256_file(onnx_dir / f'{name}.onnx')
        if got != pinned[name]:
            raise ModelsError(f'{name}.onnx: {got} differs from the manifest {pinned[name]}')
        out[name] = got
    return out


def seed(onnx_dir: Path, worktree: Path, stack: str) -> None:
    """Place the pinned ONNX files where the stack's export step reads them (a file already there is replaced).

    Stack B's compose mounts ``./onnx_assets`` of its folder at ``/app/onnx_assets`` and its model install reads the
    set from there. Stack C's converters read the files from :data:`C_ONNX_DIR`. Stack A's tag reads them from the
    tree paths of :data:`ONNX_PATHS`.
    """
    verify_set(onnx_dir)
    if stack == 'b':
        dest = worktree / 'onnx_assets'
        dest.mkdir(parents=True, exist_ok=True)
        for name in ('manifest.json', 'SHA256SUMS', *(f'{n}.onnx' for n in ONNX_PATHS)):
            if (onnx_dir / name).is_file():
                shutil.copyfile(onnx_dir / name, dest / name)
        return
    if stack == 'c':
        dest = worktree / C_ONNX_DIR
        dest.mkdir(parents=True, exist_ok=True)
        for name in ONNX_PATHS:
            shutil.copyfile(onnx_dir / f'{name}.onnx', dest / f'{name}.onnx')
        return
    for name, rel in ONNX_PATHS.items():
        dest_file = worktree / rel
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(onnx_dir / f'{name}.onnx', dest_file)


def place(worktree: Path) -> None:
    """Move each converted pair from the staging folder to ``models/<model>/1``, replacing an older one.

    A pair is placed only when it is whole (``model.safetensors`` and ``model.json``): a conversion that stopped
    leaves nothing in the repository, as ``export/install_weights.py`` does.
    """
    for _, model, _ in C_CONVERSIONS:
        staged = worktree / C_STAGE / model / '1'
        missing = [f for f in ('model.safetensors', 'model.json') if not (staged / f).is_file()]
        if missing:
            raise ModelsError(f'{staged}: the converter left no {" or ".join(missing)} for {model}')
        target = worktree / 'models' / model / '1'
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(staged), target)
    shutil.rmtree(worktree / C_STAGE, ignore_errors=True)


def convert_lines() -> list[str]:
    """One line per C conversion for ``up.sh``: ``family model onnx-asset source-url``."""
    return [
        f'{fam} {model} {asset} {RELEASE_URL}/{asset}.onnx' for fam, model, asset in C_CONVERSIONS
    ]


def _plan_entry(models_dir: Path, plan: str) -> dict[str, Any]:
    path = models_dir / plan / '1' / 'model.plan'
    if not path.is_file():
        raise ModelsError(f'{path}: no plan: the stack has not built {plan}')
    return {
        'sha256': sha256_file(path),
        'bytes': path.stat().st_size,
        'precision': PLAN_SOURCES[plan][1],
    }


def record(stack: str, worktree: Path, trt_version: str, pinned: dict[str, str]) -> dict[str, Any]:
    """The manifest of a stack: hashes of what is in its tree. A and B have plans, C has ``model.json`` files."""
    onnx = {
        n: sha256_file(worktree / rel)
        for n, rel in ONNX_PATHS.items()
        if (worktree / rel).is_file()
    }
    doc: dict[str, Any] = {
        'stack': stack,
        'pinned_onnx': pinned,
        'onnx': onnx,
        'trt_version': trt_version,
    }
    models_dir = worktree / 'models'
    if stack in ('a', 'b'):
        doc['plans'] = {p: _plan_entry(models_dir, p) for p in PLAN_SOURCES}
    else:
        entries = {}
        for plan in PLAN_SOURCES:
            found = sorted((models_dir / plan).rglob('model.json'))
            if not found:
                raise ModelsError(
                    f'{models_dir / plan}: no model.json: stack c has not converted {plan}'
                )
            m = json.loads(found[0].read_text())
            entries[plan] = {
                'source_sha256': m['source']['sha256'],
                'file_sha256': m['file']['sha256'],
                'verified': bool(m.get('verification', {}).get('passed')),
            }
        doc['converted'] = entries
        doc['source_matches_pinned'] = {
            p: entries[p]['source_sha256'] == pinned[PLAN_SOURCES[p][0]] for p in PLAN_SOURCES
        }
    return doc


def check(manifests: list[dict[str, Any]]) -> list[str]:
    """Why the stacks do not run on the same weights, or an empty list. A and B must hold exactly the pinned ONNX."""
    problems = []
    if not manifests:
        problems.append('no models manifest: run `up.sh models` for every stack')
    for m in manifests:
        if m['stack'] in ('a', 'b'):
            for name, want in m['pinned_onnx'].items():
                if m['onnx'].get(name) != want:
                    problems.append(f'stack {m["stack"]}: {name}.onnx is not the pinned file')
        elif unverified := [p for p, e in m.get('converted', {}).items() if not e.get('verified')]:
            problems.append(f'stack c: the converter did not verify {unverified}')
        elif not all(m.get('source_matches_pinned', {}).values()):
            problems.append(
                f'stack c: model.json source SHA-256 differs from the pinned ONNX for '
                f'{[p for p, ok in m.get("source_matches_pinned", {}).items() if not ok]}: record why before comparing'
            )
    pins = {json.dumps(m['pinned_onnx'], sort_keys=True) for m in manifests}
    if len(pins) > 1:
        problems.append('the stacks were checked against different ONNX sets')
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('verify')
    v.add_argument('--onnx-dir', type=Path, required=True)
    s = sub.add_parser('seed')
    s.add_argument('--onnx-dir', type=Path, required=True)
    s.add_argument('--worktree', type=Path, required=True)
    s.add_argument('--stack', choices=['a', 'b', 'c'], required=True)
    pl = sub.add_parser('place')
    pl.add_argument('--worktree', type=Path, required=True)
    sub.add_parser('convert-lines')
    r = sub.add_parser('record')
    r.add_argument('--stack', choices=['a', 'b', 'c'], required=True)
    r.add_argument('--worktree', type=Path, required=True)
    r.add_argument('--onnx-dir', type=Path, required=True)
    r.add_argument('--trt-version', required=True)
    r.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('check')
    c.add_argument('manifests', type=Path, nargs='+')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'verify':
            print(json.dumps(verify_set(args.onnx_dir), indent=2))
        elif args.cmd == 'place':
            place(args.worktree)
        elif args.cmd == 'convert-lines':
            print('\n'.join(convert_lines()))
        elif args.cmd == 'seed':
            seed(args.onnx_dir, args.worktree, args.stack)
        elif args.cmd == 'record':
            doc = record(args.stack, args.worktree, args.trt_version, verify_set(args.onnx_dir))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(doc, indent=2) + '\n')
        else:
            problems = check([json.loads(p.read_text()) for p in args.manifests])
            for p in problems:
                print(p, file=sys.stderr)
            return 1 if problems else 0
    except (ModelsError, OSError, KeyError) as exc:
        print(f'models: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
