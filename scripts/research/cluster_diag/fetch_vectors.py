"""Read-only export of item metadata and stored crop vectors from one project.

    fetch_vectors.py --project NAME --out DIR/NAME [--limit N]

Writes ``NAME.npy`` (float32, one row per item, ordered by ``crop_id``) and
``NAME.meta.jsonl`` (the same rows' metadata; ``image_path`` is the photo's storage name and a
photo a client named also carries ``source_identifier``, the client's file path). The vectors are the
primary item space's, read from the record in one statement through the vector stream; the metadata
is read from the record by item key. Nothing is written to the project. Rows are sorted by the
unique ``crop_id`` so the export is the same for any ingest order.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config.project_context import current_project_id
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.item_records import ItemRecord, load_item_records
from src.db.repos.photos import photo_names
from src.db.repos.vector_stream import stream_item_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import to_wire
from src.services.projects.script_binding import abind_script_project, add_project_argument


CHUNK = 1000


async def read_item_vectors(
    session: AsyncSession, project_id: uuid.UUID
) -> tuple[list[int], list[uuid.UUID], np.ndarray]:
    """``(item keys, crop ids, vectors)`` of every item that has a vector in the primary item
    space, in item-key order. Runs inside the caller's ``project_tx``."""
    space = await get_primary_space(session, project_id, Target.ITEM)
    if space is None:
        msg = 'the project has no primary item embedding space'
        raise LookupError(msg)
    keys: list[int] = []
    crop_ids: list[uuid.UUID] = []
    blocks: list[np.ndarray] = []
    async for block in stream_item_vectors(
        session, project_id, table=space.vector_table, dim=space.dim
    ):
        keys.extend(block.keys)
        crop_ids.extend(block.crop_ids)
        blocks.append(block.matrix)
    matrix = np.concatenate(blocks) if blocks else np.zeros((0, space.dim), dtype=np.float32)
    return keys, crop_ids, matrix


def _meta(record: ItemRecord, names: dict[int, tuple[str | None, str]]) -> dict[str, Any]:
    identifier, storage = names[record.photo_key]
    state = record.state
    row: dict[str, Any] = {
        'crop_id': to_wire(record.crop_id),
        'image_id': to_wire(record.image_id),
        'image_path': storage,
        'bbox_norm': list(state.bbox),
        'detector_class_name': state.detector_class_name,
        'detector_confidence': state.detector_confidence,
        'crop_area_norm': state.area,
        'crop_rank_in_image': state.rank,
    }
    if identifier is not None:
        row['source_identifier'] = identifier
    return row


async def fetch(
    session: AsyncSession, project_id: uuid.UUID, limit: int | None
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Vectors and metadata of the items that have a vector, ordered by ``crop_id``."""
    keys, crop_ids, matrix = await read_item_vectors(session, project_id)
    order = sorted(range(len(keys)), key=lambda i: to_wire(crop_ids[i]))
    if limit is not None:
        order = order[:limit]
    meta: list[dict[str, Any]] = []
    for start in range(0, len(order), CHUNK):
        rows = order[start : start + CHUNK]
        records = {r.item_key: r for r in await load_item_records(session, [keys[i] for i in rows])}
        names = await photo_names(session, project_id, (r.photo_key for r in records.values()))
        meta.extend(_meta(records[keys[i]], names) for i in rows)
    return matrix[order], meta


def write_export(out: Path, vectors: np.ndarray, meta: Sequence[dict[str, Any]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix('.npy'), vectors)
    out.with_suffix('.meta.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in meta))


async def run(args: argparse.Namespace) -> int:
    await abind_script_project(args.project)
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        vectors, meta = await fetch(session, project, args.limit)
    write_export(args.out, vectors, meta)
    print(f'{len(vectors)} vectors x {vectors.shape[1] if len(vectors) else 0} -> {args.out}')
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    add_project_argument(ap)
    ap.add_argument('--out', type=Path, required=True, help='path stem, without extension')
    ap.add_argument('--limit', type=int, default=None)
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == '__main__':
    sys.exit(main())
