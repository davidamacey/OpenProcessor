"""Read-only export of one project's item ids and PE vectors to an npz.

    fetch_project_vectors.py --project NAME --out vectors.npz

Reads the primary item space from the record through the vector stream; nothing is written to the
project. The npz holds ``item_id`` (the crop ids) and ``vectors`` (float32, L2-normalised), in item-key
order.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.cluster_diag.fetch_vectors import read_item_vectors
from src.config.project_context import current_project_id
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_wire
from src.services.projects.script_binding import abind_script_project, add_project_argument


async def export(session: AsyncSession, project_id: uuid.UUID) -> dict[str, np.ndarray]:
    _, crop_ids, vectors = await read_item_vectors(session, project_id)
    return {
        'item_id': np.array([to_wire(c) for c in crop_ids]),
        'vectors': vectors / np.linalg.norm(vectors, axis=1, keepdims=True),
    }


async def run(args: argparse.Namespace) -> int:
    await abind_script_project(args.project)
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        data = await export(session, project)
    np.savez(args.out, item_id=data['item_id'], vectors=data['vectors'])
    print(f'{len(data["item_id"])} x {data["vectors"].shape[1]} -> {args.out}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    add_project_argument(ap)
    ap.add_argument('--out', type=Path, required=True)
    return asyncio.run(run(ap.parse_args()))


if __name__ == '__main__':
    sys.exit(main())
