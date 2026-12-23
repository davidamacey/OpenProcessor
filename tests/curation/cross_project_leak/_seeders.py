"""Seeders that give each project its own stored configs, models and failed items."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import psycopg

from curation.cross_project_leak._constants import CLASS_NAMES, PROPOSAL_ITEM, crop_wire_id
from curation.cross_project_leak._env_types import _FAKE_VLM_HOST, LeakEnv
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


if TYPE_CHECKING:
    from src.services.config_store.documents import ConfigKind


def _prompt_pack_body() -> dict[str, Any]:
    body = GENERIC_ITEM_PACK.to_dict()
    body.pop('name')
    return body


def _region_profile_body() -> dict[str, Any]:
    from dataclasses import asdict

    from src.config import DetectionProfile

    raw = asdict(DetectionProfile(name='p'))
    raw.pop('name')
    for key, value in raw.items():
        if isinstance(value, frozenset):
            raw[key] = sorted(value)
        elif isinstance(value, tuple):
            raw[key] = list(value)
    # Text-free, segmenter-only: the leak sweep's frame engine is dead by design
    # (network disabled), so a detector leg or an OCR-needing text_reader
    # would always 422 detector_model_not_found/ocr_model_not_found here.
    raw['detector_model'] = ''
    raw['text_reader'] = 'none'
    raw['segmenter_text_prompt'] = 'test region'
    raw['display_name'] = 'Regions'
    raw['display_name_singular'] = 'Region'
    return raw


def _open_vocab_body() -> dict[str, Any]:
    return {'display_name': 'Sweep', 'targets': [{'prompt': 'test object', 'class_name': 'sweep'}]}


def _ingest_profile_body() -> dict[str, Any]:
    return {'detectors': [{'model': 'sweep-model'}]}


def _running_job(job_dir: str) -> Any:
    """A cancel acts on a running job: mark ``slug``'s one running (a
    fresh state, no heartbeat yet) right before its cancel is called."""

    def prepare(env: LeakEnv, slug: str) -> None:
        state = env.root / 'jobs' / job_dir / 'projects' / slug / 'state.json'
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(
            json.dumps({'job_id': f'{slug}-job-running', 'status': 'running'}), encoding='utf-8'
        )
        (state.parent / 'heartbeat').unlink(missing_ok=True)

    return prepare


def _promoted_model(env: LeakEnv, slug: str) -> None:
    """A model ``slug`` promoted into the shared frame engine repo (seeded fresh
    before each route that acts on it: DELETE removes it)."""
    model_dir = env.root / 'models' / f'{slug}__model'
    (model_dir / '1').mkdir(parents=True, exist_ok=True)
    (model_dir / '1' / 'model.plan').write_bytes(b'fake plan')
    (model_dir / 'labels.txt').write_text(f'{CLASS_NAMES[slug]}\n', encoding='utf-8')
    _record_promotion(env, slug, [CLASS_NAMES[slug]])


def set_promoted_classes(env: LeakEnv, slug: str, names: list[str]) -> None:
    """Replace the labels of ``slug``'s promoted model (what the class mapping reads)."""
    import asyncio

    from sqlalchemy import update

    from src.db.models.training import Model
    from src.db.session import async_session_factory, project_tx

    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, env.records[slug].id):
            await session.execute(
                update(Model).where(Model.name == f'{slug}__model').values(labels=names)
            )

    asyncio.run(run())


def _record_promotion(env: LeakEnv, slug: str, labels: list[str]) -> None:
    """The model's live promotion in PostgreSQL (the sweep runs on the migrated database)."""
    import asyncio

    from src.db.repos import models as repo
    from src.db.session import async_session_factory, project_tx

    project = env.records[slug].id
    name = f'{slug}__model'

    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await repo.record_promotion(
                session,
                model=repo.NewModel(
                    project_id=project,
                    name=name,
                    origin='trained',
                    family='yolo26',
                    task='detect',
                    labels=labels,
                    artifact_storage_key=f'models/{name}/1/model.onnx',
                    created_by='test',
                ),
                served_name=name,
                served_version=1,
                class_remap=None,
                job_id=None,
                promoted_by='test',
            )

    asyncio.run(run())


def _reseed_config(env: Any, slug: str, kind: ConfigKind, axis: str, body: dict[str, Any]) -> None:
    import asyncio

    asyncio.run(_reseed_config_async(env.records[slug], kind, axis, body))


async def _reseed_config_async(
    record: Any, kind: ConfigKind, axis: str, body: dict[str, Any]
) -> None:
    """``<slug>-model`` back to a single revision 1 and ``axis`` never activated (the sweep
    bodies send ``expected_active: null``). No service un-activates to "never", so the
    activation row and the document (its revisions cascade) are removed first."""
    from sqlalchemy import delete

    from src.config.project_context import bind_project
    from src.db.models.config import ConfigActivation, ConfigDocument
    from src.services.config_store import documents
    from src.services.config_store.bound_project import bound_project_id
    from src.services.config_store.store import reset_config_stores

    name = f'{record.slug}-model'
    with bind_project(record):
        project_id = await bound_project_id()
        async with documents.tx('reseed the leak environment') as session:
            await session.execute(
                delete(ConfigActivation).where(
                    ConfigActivation.project_id == project_id, ConfigActivation.axis == axis
                )
            )
            await session.execute(
                delete(ConfigDocument).where(
                    ConfigDocument.project_id == project_id,
                    ConfigDocument.kind == kind,
                    ConfigDocument.name == name,
                )
            )
        await documents.save_config(kind=kind, name=name, body=body, expected_revision=None)
    reset_config_stores()


def _read_config(kind: ConfigKind, body: Any) -> Any:
    """Make sure ``<slug>-model`` exists as a ``kind`` document before a read of it, touching
    no activation (unlike the reseed a write route gets, which a read must not do to the
    reference profile the other routes depend on)."""

    def prepare(env: Any, slug: str) -> None:
        import asyncio

        asyncio.run(_ensure_config_async(env.records[slug], kind, body))

    return prepare


async def _ensure_config_async(record: Any, kind: ConfigKind, body: dict[str, Any]) -> None:
    from src.config.project_context import bind_project
    from src.db.repos.config_base import RevisionConflictError
    from src.services.config_store import documents
    from src.services.config_store.store import reset_config_stores

    with bind_project(record), contextlib.suppress(RevisionConflictError):  # already stored
        await documents.save_config(
            kind=kind,
            name=f'{record.slug}-model',
            body=body,
            expected_revision=None,
        )
    reset_config_stores()


def _clear_activations(env: Any, slug: str, *axes: str) -> None:
    """``slug`` has never activated ``axes`` (no service un-activates to "never", so the
    rows are deleted, as :func:`_reseed_config_async` does)."""
    import asyncio

    asyncio.run(_clear_activations_async(env.records[slug], axes))


async def _clear_activations_async(record: Any, axes: tuple[str, ...]) -> None:
    from sqlalchemy import delete

    from src.config.project_context import bind_project
    from src.db.models.config import ConfigActivation, ConfigActivationEvent
    from src.services.config_store import documents
    from src.services.config_store.bound_project import bound_project_id
    from src.services.config_store.store import reset_config_stores

    with bind_project(record):
        project_id = await bound_project_id()
        async with documents.tx('clear activations in the leak environment') as session:
            # "Never activated" is no activation row and no activation event (list_axis_state).
            for table in (ConfigActivation, ConfigActivationEvent):
                await session.execute(
                    delete(table).where(table.project_id == project_id, table.axis.in_(axes))
                )
    reset_config_stores()


def _activate_detection_profile(env: Any, slug: str, *, detector: str, name: str = 'det') -> None:
    """``slug``'s active detection profile pins revision 1 of ``name``, which names
    ``detector``; saved and activated through the config store services the routes use."""
    import asyncio

    asyncio.run(_activate_detection_profile_async(env.records[slug], detector, name))


async def _activate_detection_profile_async(record: Any, detector: str, name: str) -> None:
    from src.config.project_context import bind_project
    from src.services.config_store import documents
    from src.services.config_store.store import reset_config_stores

    await _clear_activations_async(record, ('detection_profile',))
    with bind_project(record):
        await documents.save_config(
            kind='region_profile',
            name=name,
            body={'detector_model': detector},
            expected_revision=None,
        )
        await documents.activate(
            axis='detection_profile', name=name, revision=1, expected_active=None
        )
    reset_config_stores()


def _activate_reference_region_profile(env: Any, slug: str) -> None:
    """``slug`` runs the reference region profile, stored and activated through the config store services the
    routes use: the app ships no profile and reads none from the environment, so a project without an active
    one answers 409 ``no_active_profile`` on every region route."""
    import asyncio

    asyncio.run(_activate_reference_region_profile_async(env.records[slug], store=True))


def _reference_region_profile_again(env: Any, slug: str) -> None:
    """``slug`` runs the stored reference profile again after a route of the region-profile axis: a deactivate or
    a rollback switches it off, and the reseed before the others leaves the axis never activated, while every
    route the pass calls later needs an active profile."""
    import asyncio

    asyncio.run(_activate_reference_region_profile_async(env.records[slug], store=False))


async def _activate_reference_region_profile_async(record: Any, *, store: bool) -> None:
    from _region_profile_fixture import REFERENCE_REGION_PROFILE

    from src.config.project_context import bind_project
    from src.services.config_store import documents
    from src.services.config_store.profiles import profile_body
    from src.services.config_store.store import reset_config_stores

    if not store:
        await _clear_activations_async(record, ('detection_profile',))
    with bind_project(record):
        if store:
            await documents.save_config(
                kind='region_profile',
                name='reference',
                body=profile_body(REFERENCE_REGION_PROFILE),
                expected_revision=None,
            )
        await documents.activate(
            axis='detection_profile', name='reference', revision=1, expected_active=None
        )
    reset_config_stores()


def _stored_prompt_pack(env: Any, slug: str) -> None:
    """(Re-)seed the ``{slug}-model`` prompt_pack at revision 1 with no activation, through
    the config store; run before each mutating route so it is independent of what an
    earlier route left behind."""
    _reseed_config(env, slug, 'prompt_pack', 'prompt_pack', _prompt_pack_body())


def _stored_region_profile(env: Any, slug: str) -> None:
    """(Re-)seed the ``{slug}-model`` region_profile at revision 1 with no activation, through
    the config store; run before each mutating route so it is independent of what an
    earlier route left behind."""
    _reseed_config(env, slug, 'region_profile', 'detection_profile', _region_profile_body())


def _region_detected(env: LeakEnv, slug: str) -> None:
    """The item the reprocess routes act on, as detected and unlocked, right before each of them: an
    earlier call has queued it, and a reprocess of a queued item changes nothing."""
    key = crop_wire_id(slug, PROPOSAL_ITEM)
    with psycopg.connect(env.pg_conninfo, autocommit=True) as conn:
        conn.execute(
            'INSERT INTO item_region_results (item_key, project_id, analyser_id, status) '
            'SELECT i.item_key, i.project_id, (SELECT min(analyser_id) FROM analysers '
            "WHERE kind = 'detector'), 'detected' FROM items i WHERE i.crop_id = %s::uuid "
            "ON CONFLICT (item_key) DO UPDATE SET status = 'detected'",
            (key,),
        )


# The VLM endpoint registry is deployment-wide (one endpoint both projects can
# use); what is per project is which one it activated. The seeded activation's
# ``previous`` is the per-project marker: an endpoint this project ran before
# and has since deleted, so it must only ever appear in that project's own
# ``/vlm/endpoints/active`` answer.
_SHARED_VLM = 'shared-vlm'
_VLM_ACTIVE = {'name': _SHARED_VLM, 'revision': 1}
_VLM_KEYS = frozenset(
    {
        ('POST', '/vlm/endpoints/{name}/activate'),
        ('POST', '/vlm/endpoints/active/rollback'),
        ('POST', '/vlm/endpoints/deactivate'),
    }
)
NAME_FOR: dict[tuple[str, str], str] = {
    ('GET', '/train/artifacts/{job_id}/{name}'): 'results.csv',
    ('POST', '/vlm/endpoints/{name}/activate'): _SHARED_VLM,
}


def _seed_vlm(env: Any, slug: str) -> None:
    """The shared endpoint in the deployment-wide registry (the private address
    ``_FAKE_VLM_HOST`` resolves to) and ``slug``'s activation of it, written through
    the config store services the routes use and re-seeded before each VLM
    activation route so every one is independent of what an earlier route left
    behind. The activation's ``previous`` is the per-project ``<slug>-model``
    endpoint, activated first and deleted again."""
    import asyncio

    asyncio.run(_seed_vlm_async(env.records[slug]))


async def _seed_vlm_async(record: Any) -> None:
    from src.config.project_context import bind_project
    from src.db.repos.config_base import RevisionConflictError
    from src.services.config_store import documents
    from src.services.config_store.global_store import reset_global_config_store
    from src.services.config_store.store import get_config_store, reset_config_stores
    from src.services.config_store.vlm_activation import expected_active_for
    from src.services.labeling.vlm_endpoint_body import VlmEndpointBody

    reset_config_stores()
    reset_global_config_store()
    body = VlmEndpointBody(base_url=f'http://{_FAKE_VLM_HOST}/v1', model='leak-test-vlm')
    marker = f'{record.slug}-model'

    # Not ``save_endpoint``: that announces ``vlm.changed`` on the global stream, and a seed
    # must not look like an event of the route under test.
    async def save_config(name: str, endpoint: VlmEndpointBody) -> None:
        await documents.save_config(
            kind='vlm_endpoint',
            name=name,
            body=endpoint.normalized().model_dump(),
            expected_revision=None,
        )

    async def _activate(name: str) -> None:
        store = get_config_store()
        await store.refresh()
        await documents.activate(
            axis='vlm',
            name=name,
            revision=1,
            expected_active=expected_active_for(store.current.active_vlm),
        )

    with bind_project(record):
        store = get_config_store()
        await store.refresh()
        with contextlib.suppress(RevisionConflictError):  # already registered by an earlier seed
            await save_config(_SHARED_VLM, body)
        await save_config(marker, body)
        await _activate(marker)
        await _activate(_SHARED_VLM)
        await documents.delete_config(kind='vlm_endpoint', name=marker, expected_revision=1)
    reset_config_stores()
    reset_global_config_store()


def _prepare_vlm(env: Any, slug: str) -> None:
    _seed_vlm(env, slug)


def _stored_ingest_profile(env: Any, slug: str) -> None:
    """(Re-)seed the ``{slug}-model`` ingest_profile at revision 1 with no activation, through
    the config store; run before each mutating route so it is independent of what an
    earlier route left behind."""
    _reseed_config(env, slug, 'ingest_profile', 'ingest_profile', _ingest_profile_body())


def _stored_open_vocab(env: Any, slug: str) -> None:
    """(Re-)seed the ``{slug}-model`` open_vocab_set at revision 1 with no activation, through
    the config store; run before each mutating route so it is independent of what an
    earlier route left behind."""
    _reseed_config(env, slug, 'open_vocab_set', 'open_vocab', _open_vocab_body())


def _export_with_val_split(env: Any, slug: str) -> None:
    """/train/start refuses an empty val split even with force; the seeded
    export has val=0, so give its manifest a val image."""
    import json

    export_root = env.records[slug].resources.export_root
    for manifest in export_root.glob('*/manifest.json'):
        data = json.loads(manifest.read_text())
        counts = data.get('split_counts')
        if isinstance(counts, dict):
            counts['val'] = max(int(counts.get('val') or 0), 1)
            manifest.write_text(json.dumps(data))


def _stage(method: str, path: str, item: int, **kwargs: Any) -> Any:
    """Make the state an undo needs with the route that makes it, on ``item`` as the bound project:
    a human label before its step-back, a dismissal before its undo. A refusal here fails the sweep
    at once, so the undo is never run against nothing."""

    def prepare(env: Any, slug: str) -> None:
        from fastapi.testclient import TestClient

        from curation.cross_project_leak._constants import crop_wire_id

        client = TestClient(env.app, raise_server_exceptions=False)
        url = f'/curation/projects/{slug}/crops/{crop_wire_id(slug, item)}{path}'
        response = client.request(method, url, **kwargs)
        assert response.status_code < 300, (method, url, response.status_code, response.text[:200])

    return prepare


def _no_text_write_job(env: LeakEnv, slug: str) -> None:
    """The vote starts only when no job of the exclusive group ``region_text_write`` is active in the
    project, and the sweep's own ``region_text/reread`` call (earlier in the route order) leaves one
    queued: end it right before the vote, as a person would wait for it."""
    with psycopg.connect(env.pg_conninfo, autocommit=True) as conn:
        conn.execute(
            "UPDATE jobs SET status = 'cancelled', owner = NULL, lease_expires_at = NULL, "
            "finished_at = now() WHERE project_id = %s AND exclusive_group = 'region_text_write' "
            'AND finished_at IS NULL',
            (env.records[slug].id,),
        )


def _current_item_run(env: LeakEnv, slug: str) -> None:
    """A current item-level near-duplicate run (a copy of the seeded image-level one): without one a
    first freeze and its preview are refused (409 ``near_dup_stale``) before they read an item."""
    with psycopg.connect(env.pg_conninfo, autocommit=True) as conn:
        conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            'algorithm_version, profile_config_id, profile_revision, finished_at) '
            "SELECT project_id, 'item', mode, status, params, space, algorithm_version, "
            'profile_config_id, profile_revision, finished_at FROM near_dup_runs '
            "WHERE project_id = %s AND level = 'image' AND status = 'current'",
            (env.records[slug].id,),
        )


def _no_item_run(env: LeakEnv, slug: str) -> None:
    """Drop the run :func:`_current_item_run` made, so the routes after it meet the seeded state."""
    with psycopg.connect(env.pg_conninfo, autocommit=True) as conn:
        conn.execute(
            "DELETE FROM near_dup_runs WHERE project_id = %s AND level = 'item'",
            (env.records[slug].id,),
        )


def _region_claim(env: Any, slug: str) -> None:
    """Item 3 holds a live region claim to undo: a whole-set verdict written the way the region
    routes record one (``set_region_status`` through ``run_act``, as one operation of its own)."""
    import asyncio

    from curation.cross_project_leak._constants import crop_wire_id

    asyncio.run(_region_claim_async(env.records[slug], crop_wire_id(slug, 3)))


async def _region_claim_async(record: Any, crop_id: str) -> None:
    from src.config.project_context import bind_project
    from src.config.region_state import RegionStatus
    from src.domain import claim_builders_region
    from src.services.record.human import Act, Seen, run_act

    async def build_for(_session: Any, op_id: str) -> Any:
        def build(seen: Seen) -> Act:
            state = seen.state
            write = claim_builders_region.set_region_status(
                seen.view,
                [],
                RegionStatus.FALSE_POSITIVE.value,
                box_seq=0,
                region_seq=state.region_seen_seq,
                op_id=op_id,
            )
            return Act(claims=write.drafts)

        return build

    with bind_project(record):
        result = await run_act(
            record.id,
            [crop_id],
            # The region routes still write the search index, so no operation kind of theirs is in the
            # record's vocabulary yet; 'draw' is not a kind the class step-back goes over.
            kind='draw',
            created_by='human:region_status',
            params={'selected': 1},
            build_for=build_for,
        )
    assert result.written == (crop_id,), result


_READ_BODIES: dict[str, tuple[ConfigKind, Callable[[], dict[str, Any]]]] = {
    'prompt_packs': ('prompt_pack', _prompt_pack_body),
    'region_profiles': ('region_profile', _region_profile_body),
    'ingest_profiles': ('ingest_profile', _ingest_profile_body),
    'open_vocab': ('open_vocab_set', _open_vocab_body),
}

PREPARE: dict[tuple[str, str], Any] = {
    **{
        ('GET', f'/{route}/{{name}}{suffix}'): _read_config(kind, body())
        for route, (kind, body) in _READ_BODIES.items()
        for suffix in ('', '/revisions', '/revisions/{revision}')
    },
    **dict.fromkeys(
        [('POST', '/train/start'), ('POST', '/train/start_campaign')], _export_with_val_split
    ),
    **dict.fromkeys(_VLM_KEYS, _prepare_vlm),
    ('GET', '/models/{model_name}/class_mapping'): _promoted_model,
    ('GET', '/test_holdout/freeze/preview'): _current_item_run,
    ('POST', '/crops/{crop_id}/label/undo'): _stage('PUT', '/label', 3, json={'class_id': 1}),
    ('POST', '/crops/label/undo_batch'): _stage('PUT', '/label', 3, json={'class_id': 1}),
    ('POST', '/crops/{crop_id}/vlm_dismiss/undo'): _stage('POST', '/vlm_dismiss', 5),
    ('POST', '/crops/{crop_id}/probe_dismiss/undo'): _stage('POST', '/probe_dismiss', 5),
    ('POST', '/crops/{crop_id}/region/undo'): _region_claim,
    ('POST', '/crops/region/undo_batch'): _region_claim,
    **dict.fromkeys(
        [
            ('POST', '/reprocess'),
            ('POST', '/images/{image_id}/reprocess'),
            ('POST', '/crops/{crop_id}/reprocess'),
        ],
        _region_detected,
    ),
    ('POST', '/region_text/vote'): _no_text_write_job,
    ('PUT', '/models/{model_name}/sharing'): _promoted_model,
    ('DELETE', '/models/{model_name}'): _promoted_model,
    ('POST', '/probe/cancel'): _running_job('probe'),
    ('POST', '/scores/cancel'): _running_job('scores'),
    ('POST', '/select/cancel'): _running_job('select'),
    ('POST', '/viz/projection/cancel'): _running_job('viz'),
    ('POST', '/prompt_packs/{name}/clone'): _stored_prompt_pack,
    ('PUT', '/prompt_packs/{name}'): _stored_prompt_pack,
    ('DELETE', '/prompt_packs/{name}'): _stored_prompt_pack,
    ('POST', '/prompt_packs/{name}/activate'): _stored_prompt_pack,
    ('POST', '/region_profiles/{name}/clone'): _stored_region_profile,
    ('PUT', '/region_profiles/{name}'): _stored_region_profile,
    ('DELETE', '/region_profiles/{name}'): _stored_region_profile,
    ('POST', '/region_profiles/{name}/activate'): _stored_region_profile,
    ('POST', '/ingest_profiles/{name}/clone'): _stored_ingest_profile,
    ('PUT', '/ingest_profiles/{name}'): _stored_ingest_profile,
    ('DELETE', '/ingest_profiles/{name}'): _stored_ingest_profile,
    ('POST', '/ingest_profiles/{name}/activate'): _stored_ingest_profile,
    ('POST', '/open_vocab/{name}/clone'): _stored_open_vocab,
    ('PUT', '/open_vocab/{name}'): _stored_open_vocab,
    ('DELETE', '/open_vocab/{name}'): _stored_open_vocab,
    ('POST', '/open_vocab/{name}/activate'): _stored_open_vocab,
}

# Run right after the route (after its writes are compared): the routes that leave the bound project with no
# active region profile, which every later region route of the pass needs, and the read that needs an item run.
RESTORE: dict[tuple[str, str], Any] = {
    **dict.fromkeys(
        [
            ('POST', '/region_profiles/active/rollback'),
            ('POST', '/region_profiles/deactivate'),
            ('PUT', '/region_profiles/{name}'),
            ('DELETE', '/region_profiles/{name}'),
            ('POST', '/region_profiles/{name}/activate'),
            ('POST', '/region_profiles/{name}/clone'),
        ],
        _reference_region_profile_again,
    ),
    ('GET', '/test_holdout/freeze/preview'): _no_item_run,
}
