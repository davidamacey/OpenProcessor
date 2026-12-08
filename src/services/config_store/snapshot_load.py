"""Build a :class:`~src.services.config_store.snapshot.ConfigSnapshot` from the database.

A project snapshot holds the project's stored configs at their current revision, each axis's
activation and the activated revision's body pinned (a later save never changes what is live).
The deployment snapshot holds the VLM endpoint registry, each endpoint revision's last probe and
the desired local model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos import config as repo, settings as settings_repo
from src.services.config_store.authors import public_ids
from src.services.config_store.documents import VLM_ACK_KEY, ref_of, stored_from_doc, tx
from src.services.config_store.registered import is_registered
from src.services.config_store.snapshot import ConfigSnapshot, StoredConfig
from src.services.labeling.vlm_endpoints import ENV_ENDPOINT_NAME, probe_key


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

LOCAL_VLM_DESIRED_KEY = 'local_vlm_desired'

# axis -> (kind, snapshot field of the stored configs, snapshot field of the activation)
_PROJECT_AXES = {
    'prompt_pack': ('prompt_pack', 'packs', 'active_pack'),
    'detection_profile': ('region_profile', 'profiles', 'active_profile'),
    'open_vocab': ('open_vocab_set', 'open_vocab_sets', 'active_open_vocab'),
    'ingest_profile': ('ingest_profile', 'ingest_profiles', 'active_ingest_profile'),
}


@dataclass(frozen=True)
class _Read:
    """What one transaction read, before any author is named: the people resolve in a read of their own
    (the directory opens its own connection, so never inside this one)."""

    epoch: int
    docs: list[repo.ConfigDoc]
    pinned: dict[str, repo.ConfigDoc | None]
    activations: dict[str, repo.ActiveRef]
    acked_refs: dict[str, str]
    desired: dict[str, Any] | None = None
    probes: list[repo.Probe] = field(default_factory=list)

    def keys(self) -> list[int | None]:
        return [d.updated_by_user_key for d in [*self.docs, *self.pinned.values()] if d is not None]


async def _pinned_doc(
    session: AsyncSession, active: repo.ActiveRef | None, current: dict[str, repo.ConfigDoc]
) -> repo.ConfigDoc | None:
    """The activated revision's document: the loaded current one when it is that revision, otherwise
    the immutable revision row."""
    if (
        active is None
        or active.state != 'active'
        or active.name is None
        or active.config_id is None
    ):
        return None
    local = current.get(active.name)
    if local is not None and local.revision == active.revision:
        return local
    return await repo.get_config_by_id(session, active.config_id, active.revision)


async def load_snapshot(project_id: uuid.UUID | None) -> ConfigSnapshot:
    """The snapshot of one project, or the deployment-wide one (``project_id`` ``None``)."""
    async with tx('load config snapshot') as session:
        read = (
            await _read_deployment(session)
            if project_id is None
            else await _read_project(session, project_id)
        )
    ids = await public_ids(read.keys())
    return _build_deployment(read, ids) if project_id is None else _build_project(read, ids)


async def _read_project(session: AsyncSession, project_id: uuid.UUID) -> _Read:
    epoch = await repo.get_epoch(session, project_id)
    axis_of_kind = {kind: axis for axis, (kind, _, _) in _PROJECT_AXES.items()}
    docs = [
        d
        for d in await repo.list_configs(session, project_id=project_id)
        # a system revision of a registered config is not a stored config
        if d.kind in axis_of_kind and not is_registered(axis_of_kind[d.kind], d.name)
    ]
    activations = await repo.get_activations(session, project_id)
    pinned: dict[str, repo.ConfigDoc | None] = {}
    for axis, (kind, _, _) in _PROJECT_AXES.items():
        active = activations.get(axis)
        if active is not None and not is_registered(axis, active.name):
            pinned[axis] = await _pinned_doc(
                session, active, {d.name: d for d in docs if d.kind == kind}
            )
    vlm = activations.get('vlm')
    if vlm is not None and vlm.name != ENV_ENDPOINT_NAME:
        pinned['vlm'] = await _pinned_doc(session, vlm, {})
    acked = await settings_repo.get_state(session, project_id, VLM_ACK_KEY)
    acked_refs: dict[str, str] = dict(
        ((acked.value if acked else {}) or {}).get('acked_refs') or {}
    )
    return _Read(epoch, docs, pinned, activations, acked_refs)


def _build_project(read: _Read, ids: Mapping[int, str]) -> ConfigSnapshot:
    stored: dict[str, dict[str, StoredConfig]] = {k: {} for k, _, _ in _PROJECT_AXES.values()}
    for doc in read.docs:
        stored[doc.kind][doc.name] = stored_from_doc(doc, ids)
    fields: dict[str, Any] = {}
    for axis, (kind, stored_field, active_field) in _PROJECT_AXES.items():
        active = read.activations.get(axis)
        fields[stored_field] = stored[kind]
        fields[active_field] = ref_of(active)
        body_doc = read.pinned.get(axis)
        fields[f'{active_field}_body'] = (
            None if body_doc is None else stored_from_doc(body_doc, ids)
        )
    vlm_ref = ref_of(read.activations.get('vlm'))
    vlm_doc = read.pinned.get('vlm')
    vlm_body = None if vlm_doc is None else stored_from_doc(vlm_doc, ids)
    ack_at: str | None = None
    if isinstance(vlm_ref, tuple):
        ack_at = read.acked_refs.get(f'{vlm_ref[0]}@{vlm_ref[1]}')
    return ConfigSnapshot(
        config_revision=read.epoch,
        loaded_at=time.monotonic(),
        stale=False,
        active_vlm=vlm_ref,
        active_vlm_body=vlm_body,
        active_vlm_ack_at=ack_at,
        acked_refs=frozenset(read.acked_refs),
        **fields,
    )


async def _read_deployment(session: AsyncSession) -> _Read:
    epoch = await repo.get_epoch(session, None)
    docs = await repo.list_configs(session, project_id=None, kind='vlm_endpoint')
    desired_row = await repo.get_deployment_setting(session, LOCAL_VLM_DESIRED_KEY)
    desired = dict(desired_row.value) if desired_row is not None and desired_row.value else None
    return _Read(epoch, docs, {}, {}, {}, desired, await repo.list_probes(session))


def _build_deployment(read: _Read, ids: Mapping[int, str]) -> ConfigSnapshot:
    by_id = {d.id: d for d in read.docs}
    endpoints = {d.name: stored_from_doc(d, ids) for d in read.docs if d.name != ENV_ENDPOINT_NAME}
    probes: dict[str, dict[str, Any]] = {}
    for probe in read.probes:
        doc = by_id.get(probe.config_id)
        if doc is None:
            continue
        if doc.name == ENV_ENDPOINT_NAME:
            # The built-in has no revisions: its newest stored revision carries its probe.
            if probe.revision == doc.current_revision:
                probes[probe_key(doc.name, None)] = dict(probe.result)
        else:
            probes[probe_key(doc.name, probe.revision)] = dict(probe.result)
    return ConfigSnapshot(
        config_revision=read.epoch,
        loaded_at=time.monotonic(),
        stale=False,
        vlm_endpoints=endpoints,
        vlm_probes=probes,
        local_vlm_desired=read.desired,
    )
