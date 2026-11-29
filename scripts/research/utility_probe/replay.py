"""Run RQ10, step 4: replay the fitted arms on the stack window's library, from stored vectors.

Two steps, so the database read is separate from the arithmetic.

    # needs the research stack under its own compose project (the coordinator starts it); one run per
    # library and encoder; reads as the application role, writes nothing
    replay.py read --project SLUG --space-key KEY --out dump.npz

    # CPU only: apply the cuts of ``fit.py fit`` (report, probe weights, phrase vectors) to the dump
    replay.py score --dump dump.npz --fit-dir D --model-key pe_core_l14_336@1 --kind screenshot \\
        --out-dir D2 [--verdicts verdicts.json]

``read`` takes what the product stored: the frame vector of every photo of the library (the same stream the
meanings build walks, ``src/db/repos/vector_stream.py``) and whether the library keeps the photo out of a
created output today (member of an active utility meaning, in a keep-out band, or marked by its metadata:
the statements of ``src/db/queries/library_filter/meanings.py``). ``score`` counts, per arm, the photos the arm
keeps out that today keeps in (their ids go to a file for the judges) and, with the judges' verdicts, how many of
those are ordinary photos and the share of the photos kept in today that this is (Wilson 95 %).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import text


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.utility_probe import fit


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

ARMS = ('today', 'phrases', 'phrases_plus', 'probe')
BLOCK = 5000


def _read_sql() -> Any:
    from src.db.queries.library_filter.meanings import KEEP_OUT_SQL, UTILITY_MEMBER_SQL

    return text(
        f'SELECT s.photo_key, p.image_id, ({UTILITY_MEMBER_SQL}) AS member, '  # nosec B608  constant fragments
        f'(NOT ({KEEP_OUT_SQL})) AS band, s.utility_by_metadata AS by_metadata '
        'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key AND p.project_id = s.project_id '
        'WHERE s.project_id = :project ORDER BY s.photo_key'
    )


async def read_library(
    session: AsyncSession, project: Any, space_key: str
) -> dict[str, np.ndarray]:
    """Frame vectors and today's keep-out facts of every photo of the project, in photo-key order."""
    from src.db.repos.vector_stream import stream_frame_vectors

    facts = {
        int(r.photo_key): (r.image_id.hex, bool(r.member), bool(r.band), bool(r.by_metadata))
        for r in await session.execute(_read_sql(), {'project': project})
    }
    keys: list[int] = []
    blocks: list[np.ndarray] = []
    after = 0
    while True:
        block = await stream_frame_vectors(session, project, space_key, after, BLOCK)
        if not block.photo_keys:
            break
        keys += block.photo_keys
        blocks.append(block.matrix)
        after = block.photo_keys[-1]
    held = [k for k in keys if k in facts]
    index = {k: i for i, k in enumerate(keys)}
    matrix = np.concatenate(blocks) if blocks else np.zeros((0, 0), np.float32)
    return {
        'photo_keys': np.array(held, dtype=np.int64),
        'image_ids': np.array([facts[k][0] for k in held]),
        'vectors': matrix[[index[k] for k in held]],
        'member': np.array([facts[k][1] for k in held], dtype=bool),
        'band': np.array([facts[k][2] for k in held], dtype=bool),
        'by_metadata': np.array([facts[k][3] for k in held], dtype=bool),
    }


async def _read(args: argparse.Namespace) -> int:
    from src.config.project_context import current_project_id
    from src.db.session import async_session_factory, project_tx
    from src.services.projects.script_binding import abind_script_project

    await abind_script_project(args.project)
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        dump = await read_library(session, project, args.space_key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        photo_keys=dump['photo_keys'],
        image_ids=dump['image_ids'],
        vectors=dump['vectors'],
        member=dump['member'],
        band=dump['band'],
        by_metadata=dump['by_metadata'],
    )
    sys.stdout.write(f'{len(dump["photo_keys"])} photos -> {args.out}\n')
    return 0


def kept_out_today(dump: Mapping[str, np.ndarray]) -> np.ndarray:
    """What the library keeps out of created outputs today because of what the picture is (not its metadata)."""
    return np.asarray(dump['member'] | dump['band'], dtype=bool)


def arm_decisions(
    vectors: np.ndarray,
    phrases: Mapping[str, np.ndarray],
    weights: Mapping[str, Any],
    cuts: Mapping[str, float | None],
) -> dict[str, np.ndarray]:
    """Per arm a boolean per photo: kept out when its score is at or above the arm's cut from ``fit.py fit``."""
    x = vectors.astype(np.float64)
    shipped = np.asarray(phrases['shipped'], dtype=np.float64)
    plus = np.vstack([shipped, np.asarray(phrases['added'], dtype=np.float64)])
    scores = {
        'today': fit.phrase_scores(x, shipped),
        'phrases': fit.phrase_scores(x, shipped),
        'phrases_plus': fit.phrase_scores(x, plus),
        'probe': x @ np.asarray(weights['coef'], dtype=np.float64) + float(weights['intercept']),
    }
    return {
        name: (scores[name] >= cuts[name]) if cuts.get(name) is not None else np.zeros(len(x), bool)
        for name in ARMS
    }


def replay_counts(
    decisions: Mapping[str, np.ndarray],
    today_out: np.ndarray,
    image_ids: Sequence[str],
    verdicts: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Per arm: photos newly kept out, newly kept in, and (with verdicts) the ordinary ones among the new."""
    kept_in = int((~today_out).sum())
    out: dict[str, Any] = {
        'n_photos': len(today_out),
        'kept_in_today': kept_in,
        'kept_out_today': int(today_out.sum()),
    }
    ids = np.asarray(image_ids)
    for name, hit in decisions.items():
        new_out = hit & ~today_out
        block: dict[str, Any] = {
            'kept_out': int(hit.sum()),
            'newly_kept_out': int(new_out.sum()),
            'newly_kept_in': int((~hit & today_out).sum()),
        }
        if verdicts is not None:
            judged = [verdicts.get(i) for i in ids[new_out]]
            ordinary = sum(v == 'ordinary' for v in judged)
            block['judged'] = sum(v is not None for v in judged)
            block['ordinary_among_new'] = ordinary
            block['false_keep_out_of_kept_in'] = fit.rate(ordinary, kept_in)
        out[name] = block
    return out


def _score(args: argparse.Namespace) -> int:
    with np.load(args.dump) as f:
        dump = {k: f[k] for k in f.files}
    report = json.loads((args.fit_dir / f'report_{args.kind}.json').read_text())['models'][
        args.model_key
    ]
    cuts = {name: report['arms'][name]['held']['cut'] for name in ARMS}
    stem = args.model_key.replace('@', '_at_')
    with np.load(args.fit_dir / f'phrases_{args.kind}_{stem}.npz') as f:
        phrases = {'shipped': f['shipped'], 'added': f['added']}
    with np.load(args.fit_dir / f'probe_{args.kind}_{stem}.npz') as f:
        weights = {'coef': f['coef'], 'intercept': float(f['intercept'])}
    verdicts = json.loads(args.verdicts.read_text()) if args.verdicts else None
    decisions = arm_decisions(dump['vectors'], phrases, weights, cuts)
    today = kept_out_today(dump)
    counts = replay_counts(decisions, today, dump['image_ids'].tolist(), verdicts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f'replay_{args.kind}_{stem}.json').write_text(json.dumps(counts, indent=1))
    for name in ARMS:
        new = dump['image_ids'][decisions[name] & ~today]
        (args.out_dir / f'newly_out_{args.kind}_{stem}_{name}.txt').write_text(
            '\n'.join(new.tolist())
        )
    sys.stdout.write(json.dumps(counts, indent=1) + '\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser(
        'read', help="read the stored vectors and today's keep-out facts (needs the stack)"
    )
    p.add_argument('--project', required=True)
    p.add_argument(
        '--space-key', required=True, help='the frame space of the encoder, e.g. its model key'
    )
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(func=lambda a: asyncio.run(_read(a)))
    p = sub.add_parser('score', help='apply the fitted cuts to a dump (CPU)')
    p.add_argument('--dump', type=Path, required=True)
    p.add_argument('--fit-dir', type=Path, required=True)
    p.add_argument('--model-key', required=True, choices=[m.key for m in fit.MODELS])
    p.add_argument('--kind', default='screenshot')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument(
        '--verdicts',
        type=Path,
        help='JSON {image id: "ordinary"|"utility"|...} on the newly kept-out',
    )
    p.set_defaults(func=_score)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
