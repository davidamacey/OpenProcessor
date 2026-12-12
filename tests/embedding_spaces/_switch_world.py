"""A library whose spaces are PE, set to MobileCLIP, and the snapshot the switch reads.

Shared by the switch tests and the library encoder route tests: the rows are plain data, no
database. ``spaces`` are the library's rows, ``runs`` the newest run view of each wanted space.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from src.db.repos import embedding_spaces as repo
from src.domain.embedding_spaces import Role, Status, Target, VectorIndexSpec
from src.services.embedding_spaces import switch


PROJECT = uuid.uuid4()
KEY_PE_FRAME = 'pe_core_l14_336_v1'
KEY_PE_CROP = 'pe_core_l14_crop224_v1'
KEY_CLIP = 'mobileclip2_s2_v2'
TARGETS = switch.TARGETS
SUBJECTS = {
    Target.FRAME: 12_400,
    Target.ITEM: 51_000,
    Target.BOX: 51_000,
    Target.VIDEO_FRAME: 0,
    Target.VIDEO_TRACK: 0,
}


def space(
    target: Target, key: str, *, role: Role = Role.CANDIDATE, status: Status = Status.READY
) -> repo.SpaceRow:
    return repo.SpaceRow(
        id=uuid.uuid4(),
        project_id=PROJECT,
        space_key=key,
        model_version_id=uuid.uuid4(),
        target=target,
        dim=4,
        role=role,
        status=status,
        vector_field='vec_k',
        vector_table=f'vec.v1_{target.value[0]}_{key}',
        vector_index=VectorIndexSpec(),
        revision=1,
        built_by_job_id=None,
        ready_at=None,
        retired_at=None,
        created_at=dt.datetime.now(dt.UTC),
        created_by='t',
    )


def pe_primaries() -> list[repo.SpaceRow]:
    keys = {
        Target.FRAME: KEY_PE_FRAME,
        Target.VIDEO_FRAME: KEY_PE_FRAME,
        Target.ITEM: KEY_PE_CROP,
        Target.BOX: KEY_PE_CROP,
        Target.VIDEO_TRACK: KEY_PE_CROP,
    }
    return [space(t, keys[t], role=Role.PRIMARY) for t in TARGETS]


def run(
    *,
    total: int | None = 10,
    done: int = 10,
    failed: int = 0,
    skipped: int = 0,
    status: str = 'completed',
    finished: bool = True,
) -> dict[str, Any]:
    return {
        'job_id': str(uuid.uuid4()),
        'job_status': status,
        'finished_at': dt.datetime.now(dt.UTC) if finished else None,
        'docs_total': total,
        'docs_done': done,
        'docs_failed': failed,
        'docs_skipped': skipped,
    }


def snapshot(
    spaces: list[repo.SpaceRow], runs: dict[Target, dict[str, Any]] | None = None
) -> switch.Snapshot:
    """The snapshot of a library whose chosen encoder is MobileCLIP (settings revision 3)."""
    wanted = [switch.Wanted(t, 'mobileclip2_s2', 2, KEY_CLIP) for t in TARGETS]
    frame_model = repo.ModelVersionRow(
        id=uuid.uuid4(),
        model_key='pe_core_l14_336',
        version=1,
        modalities=('image', 'text'),
        native_dim=1024,
        matryoshka_dims=(),
        distance='cosine',
        input_spec={},
        input_spec_sha256='',
        weights_ref='',
        weights_sha256='',
        precision='fp16',
        triton_image_model='pe_image_encoder',
        triton_text_model='pe_text_encoder',
        engine_parity_min_cos=None,
        licence='apache-2.0',
        status='available',
    )
    return switch.Snapshot(spaces, wanted, runs or {}, dict(SUBJECTS), frame_model, 'mobileclip', 3)
