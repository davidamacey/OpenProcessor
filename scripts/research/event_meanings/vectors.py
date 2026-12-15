"""Run RQ7: the event-groups file and the vectors of its photos (image vectors, phrase vectors, the parity check).

The groups file (``event-groups/1``) is the one input every other script of the run reads: a group is one
uploader's photos of one day inside the categories of one event kind (RQ0's pin ``commons_events.json``). It
holds file names only; the folder of the photos comes from ``--root`` or ``EVENT_MEANINGS_DATA``.

    vectors.py groups --out groups.json [--pin PIN]            # pin -> groups file, counts printed
    vectors.py images --groups groups.json --out-dir D --device cuda:0     # image vectors, both encoders
    vectors.py phrases --out-dir D --device cuda:0                          # phrase vectors of the meanings
    vectors.py check --stored-dir S --coco-dir C --out-dir D --device cuda:0    # parity with the stack window

Both encoders and the preprocessing are the product's: ``scripts/research/near_dup/encode.py`` through
``scripts/research/utility_probe/fit.py`` (``extract_vectors``, ``encode_phrases``), not another encoder path.
A vector that differs from the stack's measures nothing, so ``check`` fails the run when one photo of the
shared sample has a cosine under 0.999 to the stored vector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.utility_probe import fit


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

SCHEMA = 'event-groups/1'
MIN_COSINE = 0.999
PARITY_PHOTOS = 50
DEFAULT_PIN = _REPO_ROOT / 'scripts' / 'datasets' / 'manifests' / 'commons_events.json'
DEFAULT_MEANINGS = fit.DEFAULT_MEANINGS
MODEL_KEYS = tuple(m.key for m in fit.MODELS)


# ------------------------------------------------------------------ groups


@dataclass(frozen=True)
class Group:
    id: str
    kind: str
    uploader: str
    day: str
    files: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'kind': self.kind,
            'uploader': self.uploader,
            'day': self.day,
            'files': list(self.files),
        }


def group_id(kind: str, uploader: str, day: str) -> str:
    """An opaque, stable id of one group (a hash of its three keys, so it names no uploader)."""
    digest = hashlib.sha256(f'{kind}|{uploader}|{day}'.encode()).hexdigest()
    return f'g{digest[:10]}'


def groups_from_pin(pin: Mapping[str, Any]) -> list[Group]:
    """The groups of RQ0's pin, in the pin's order; a file the pin has no local name for is left out."""
    groups = []
    for kind, body in pin['kinds'].items():
        for g in body['groups']:
            files = tuple(f['file'] for f in g['files'] if 'file' in f)
            groups.append(
                Group(group_id(kind, g['uploader'], g['day']), kind, g['uploader'], g['day'], files)
            )
    return groups


def write_groups(path: Path, groups: Iterable[Group]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({'schema': SCHEMA, 'groups': [g.to_json() for g in groups]}, indent=1)
    )


def read_groups(path: Path) -> list[Group]:
    doc = json.loads(path.read_text())
    if doc.get('schema') != SCHEMA:
        raise ValueError(f'{path}: schema is not {SCHEMA}')
    return [Group(**{**g, 'files': tuple(g['files'])}) for g in doc['groups']]


def photo_names(groups: Iterable[Group]) -> list[str]:
    """Every distinct photo of the groups, sorted (a photo is encoded once however many groups hold it)."""
    return sorted({f for g in groups for f in g.files})


def missing_files(groups: Iterable[Group], root: Path) -> list[str]:
    return [n for n in photo_names(groups) if not (root / n).is_file()]


def data_root(arg: Path | None) -> Path:
    """The photos' folder: the argument, else ``EVENT_MEANINGS_DATA`` (the tree holds no machine path)."""
    from scripts.research.fine_grained.data import env_path

    return arg if arg is not None else env_path('EVENT_MEANINGS_DATA')


# ------------------------------------------------------------------ vectors on disk


def phrase_file(directory: Path, model_key: str) -> Path:
    return directory / f'event_phrases_{model_key.replace("@", "_at_")}.npz'


def meaning_texts(path: Path = DEFAULT_MEANINGS) -> dict[str, tuple[list[str], list[str]]]:
    """Per meaning of the shipped file, its phrases and contrast phrases."""
    doc = json.loads(path.read_text())
    return {
        m['name']: (list(m['phrases']), list(m.get('contrast_phrases', [])))
        for m in doc['meanings']
    }


def encode_meaning_phrases(directory: Path, device: str, path: Path = DEFAULT_MEANINGS) -> None:
    """Phrase vectors of every meaning (phrases ``p__<name>``, contrast ``c__<name>``) for both encoders."""
    texts = meaning_texts(path)
    flat = sorted({t for ps, cs in texts.values() for t in (*ps, *cs)})
    for key in MODEL_KEYS:
        vec = dict(zip(flat, fit.encode_phrases(key, flat, device), strict=True))
        arrays: dict[str, np.ndarray] = {}
        for name, (ps, cs) in texts.items():
            arrays[f'p__{name}'] = np.stack([vec[t] for t in ps])
            if cs:
                arrays[f'c__{name}'] = np.stack([vec[t] for t in cs])
        out = phrase_file(directory, key)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out, **cast('dict[str, Any]', arrays)
        )  # numpy types **kwds as the allow_pickle flag
        sys.stdout.write(f'{key}: {len(texts)} meanings, {len(flat)} phrases -> {out}\n')


def load_meaning_phrases(
    directory: Path, model_key: str
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    with np.load(phrase_file(directory, model_key)) as f:
        names = sorted(k[3:] for k in f.files if k.startswith('p__'))
        return {n: (f[f'p__{n}'], f[f'c__{n}'] if f'c__{n}' in f.files else None) for n in names}


def load_image_vectors(directory: Path, model_key: str) -> dict[str, np.ndarray]:
    return fit.load_vectors(fit.vector_path(directory, model_key))


def encode_photos(
    names: Sequence[str], root: Path, directory: Path, device: str, batch: int, threads: int
) -> None:
    """Stored vectors first: only the photos a cache file lacks are encoded; both encoders."""
    rows = [fit.Row(n, str(root / n), 'commons_events', 'event', frozenset()) for n in names]
    fit.extract_vectors(rows, directory, device, batch, threads)


# ------------------------------------------------------------------ parity with the stack window


def compare_vectors(
    research: Mapping[str, np.ndarray],
    stored: Mapping[str, np.ndarray],
    min_cosine: float = MIN_COSINE,
) -> dict[str, Any]:
    """Cosine of each photo the two sides share; ``ok`` only when at least one is shared and none is under the bar."""
    shared = sorted(set(research) & set(stored))
    cosines = {}
    for n in shared:
        a = np.asarray(research[n], dtype=np.float64)
        b = np.asarray(stored[n], dtype=np.float64)
        cosines[n] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    failures = [n for n, c in cosines.items() if c < min_cosine]
    return {
        'shared': len(shared),
        'min_cosine': min(cosines.values()) if cosines else None,
        'bar': min_cosine,
        'failures': failures,
        'ok': bool(shared) and not failures,
    }


def load_stored(path: Path, id_map: Mapping[str, str] | None = None) -> dict[str, np.ndarray]:
    """The stack window's vectors of one encoder: an npz with ``ids`` (or ``item_id``) and ``vectors``."""
    with np.load(path) as f:
        ids = f['ids' if 'ids' in f.files else 'item_id'].tolist()
        out = dict(zip(ids, f['vectors'], strict=True))
    return {id_map.get(i, i): v for i, v in out.items()} if id_map else out


def stored_file(directory: Path, model_key: str) -> Path:
    return directory / f'stored_{model_key.replace("@", "_at_")}.npz'


# ------------------------------------------------------------------ command line


def _cmd_groups(args: argparse.Namespace) -> int:
    groups = groups_from_pin(json.loads(args.pin.read_text()))
    write_groups(args.out, groups)
    sys.stdout.write(f'{len(groups)} groups, {len(photo_names(groups))} photos -> {args.out}\n')
    return 0


def _cmd_images(args: argparse.Namespace) -> int:
    groups = read_groups(args.groups)
    root = data_root(args.root)
    gone = missing_files(groups, root)
    if gone:
        raise SystemExit(f'{len(gone)} photos missing under {root}, e.g. {gone[:3]}')
    encode_photos(photo_names(groups), root, args.out_dir, args.device, args.batch, args.threads)
    return 0


def _cmd_phrases(args: argparse.Namespace) -> int:
    encode_meaning_phrases(args.out_dir, args.device, args.meanings)
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    """Encode the shared COCO sample here and compare it to the stored vectors; exit 1 on a difference."""
    id_map = json.loads(args.id_map.read_text()) if args.id_map else None
    report: dict[str, Any] = {}
    stored_all = {k: load_stored(stored_file(args.stored_dir, k), id_map) for k in MODEL_KEYS}
    names = sorted(set.intersection(*(set(s) for s in stored_all.values())))[:PARITY_PHOTOS]
    coco = data_root(args.coco_dir)
    encode_photos(names, coco, args.out_dir, args.device, args.batch, args.threads)
    for key in MODEL_KEYS:
        report[key] = compare_vectors(load_image_vectors(args.out_dir, key), stored_all[key])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1))
    sys.stdout.write(json.dumps(report, indent=1) + '\n')
    return 0 if all(r['ok'] for r in report.values()) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='command', required=True)
    g = sub.add_parser('groups', help="write the groups file from RQ0's pin")
    g.add_argument('--pin', type=Path, default=DEFAULT_PIN)
    g.add_argument('--out', type=Path, required=True)
    g.set_defaults(func=_cmd_groups)

    def device_args(q: argparse.ArgumentParser) -> None:
        q.add_argument('--out-dir', type=Path, required=True)
        q.add_argument('--device', default='cuda:0')
        q.add_argument('--batch', type=int, default=64)
        q.add_argument('--threads', type=int, default=8)

    i = sub.add_parser(
        'images', help='image vectors of every photo of a groups file, both encoders'
    )
    i.add_argument('--groups', type=Path, required=True)
    i.add_argument('--root', type=Path, help='photos folder (default: $EVENT_MEANINGS_DATA)')
    device_args(i)
    i.set_defaults(func=_cmd_images)
    t = sub.add_parser('phrases', help='phrase vectors of every meaning, both encoders')
    t.add_argument('--meanings', type=Path, default=DEFAULT_MEANINGS)
    device_args(t)
    t.set_defaults(func=_cmd_phrases)
    c = sub.add_parser(
        'check', help='parity of these vectors with the stack window on shared COCO photos'
    )
    c.add_argument(
        '--stored-dir', type=Path, required=True, help='stored_<model>.npz of the stack window'
    )
    c.add_argument('--coco-dir', type=Path, help='COCO photos (default: $EVENT_MEANINGS_DATA)')
    c.add_argument('--id-map', type=Path, help='JSON stored id -> photo file name')
    c.add_argument('--report', type=Path, required=True)
    device_args(c)
    c.set_defaults(func=_cmd_check)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    sys.exit(main())
