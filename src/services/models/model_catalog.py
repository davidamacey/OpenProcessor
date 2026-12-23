"""The model catalog: what every model of the deployment is, what it costs and whether it is on
(``GET /models/catalog``).

The rows are the models of the repository table (:mod:`src.domain.model_sets`), the uploaded models and the live
promotions of every project. The facts are read once for the whole answer: the server settings, one deployment
transaction (the uploaded models, who names each model), what the guard of
:mod:`src.services.models.model_unload_guard` reads of the profiles in force, the engine's index, statistics,
memory and card, and the model folders. An engine that does not answer leaves its figures unknown, never zero.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, get_args

from src.clients import engine_needs
from src.clients.engine_control import EngineControl, EngineControlError
from src.clients.model_residency import preloaded_models
from src.config.env import env_int
from src.config.faces import FRAME_ENGINE_FACE_RECOGNISER, faces_enabled
from src.config.frame_engine import card_position
from src.config.installed_tiers import installed_tiers
from src.config.model_repo import model_repo_dir
from src.config.plate_text import PLATE_DETECTOR_MODEL, PLATE_READER_MODEL
from src.config.settings import DEFAULT_DETECTOR_MODEL, PREVIOUS_DETECTOR_MODEL, ServedModels
from src.config.video_engine import video_object_model
from src.core.logging import get_logger
from src.db.repos import model_uploads, model_usage
from src.db.session import async_session_factory, deployment_tx
from src.domain import model_catalog_words as words, model_sets
from src.domain.display_names import model_display_name
from src.domain.processing_words import STAGE_LABELS
from src.schemas.model_catalog import (
    CatalogCard,
    CatalogConversion,
    CatalogGroup,
    CatalogModel,
    CatalogService,
    CatalogStage,
    CatalogUser,
    EngineState,
    ModelCatalogResponse,
)
from src.services.config_store.project_usage import UnreadableRegionProfileError
from src.services.models import engine_records, model_export_jobs, model_folder, model_unload_guard
from src.services.models.idle_unload import use_from_statistics
from src.services.models.server_status import EngineCard, EngineMemory, read_engine_memory
from src.services.server_settings import store
from src.services.training import model_registry
from src.utils.class_names import get_class_names


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from src.db.repos.models import LiveModel
    from src.domain.processing_choice import ProcessingStage
    from src.schemas.model_catalog import CatalogKind, VramSource
    from src.schemas.models import ExportTaskStatus


logger = get_logger(__name__)

MAX_CATALOG_MODELS: Final = 200
"""The most models one answer lists, built-in ones first; past it ``more_not_listed`` says so."""
MAX_USERS_PER_MODEL: Final = 20

_MIB: Final = 1024 * 1024
_STATES: Final[dict[str, EngineState]] = {s: s for s in get_args(EngineState)}
_GROUP_ORDER: Final = tuple(key for key, _title, _help in words.GROUPS)
_EMBED: Final = frozenset(
    {
        ServedModels.PE_IMAGE_MODEL,
        ServedModels.PE_CROP_MODEL,
        ServedModels.PE_TEXT_MODEL,
        ServedModels.CLIP_IMAGE_MODEL,
        ServedModels.CLIP_TEXT_MODEL,
    }
)
_OCR: Final = frozenset(
    {ServedModels.OCR_DET_MODEL, ServedModels.OCR_REC_MODEL, PLATE_READER_MODEL}
)
_BOX_DETECTORS: Final = frozenset(
    {DEFAULT_DETECTOR_MODEL, PREVIOUS_DETECTOR_MODEL, PLATE_DETECTOR_MODEL}
)
"""The table's models whose boxes ``POST /detect?model_name=`` answers."""


@dataclass(frozen=True)
class _Listed:
    """One row before its facts: what the table or the registry says of the model."""

    name: str
    kind: CatalogKind
    model_set: model_sets.ModelSet
    purpose: str
    task: str | None
    stages: tuple[ProcessingStage, ...]
    labels: tuple[str, ...] = ()
    project: str | None = None


@dataclass(frozen=True)
class _Records:
    """What one deployment transaction reads."""

    uploaded: list[model_uploads.UploadedModel]
    users: dict[str, tuple[list[model_usage.ModelUser], int]]


@dataclass(frozen=True)
class _Engine:
    index: dict[str, dict[str, str]] | None
    """Name to its index row; ``None`` while the engine does not answer."""
    last_used_ms: dict[str, int]
    memory: EngineMemory | None


@dataclass(frozen=True)
class _Folder:
    built: bool
    disk_mib: int | None
    record_mib: int | None
    unknown: str | None = None
    """Why it is not known whether the model has the engine it needs, in words."""


async def _read_records() -> _Records:
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'model catalog: the uploaded models and who names them'),
    ):
        uploaded = await session.run_sync(
            lambda sync: model_uploads.uploaded_models(sync, limit=MAX_CATALOG_MODELS + 1)
        )
        users = await model_usage.model_users(session, limit_per_model=MAX_USERS_PER_MODEL)
    return _Records(uploaded, users)


async def _read_engine() -> _Engine:
    control = EngineControl()
    try:
        rows = await control.index()
        statistics = await control.statistics('')
    except EngineControlError as exc:
        logger.warning('model_catalog_engine_failed', error=str(exc))
        return _Engine(None, {}, None)
    index: dict[str, dict[str, str]] = {}
    for row in rows:
        held = index.get(row['name'])
        if held is None or row['state'] == 'READY':
            index[row['name']] = row
    last_used = {
        str(stats.get('name')): use_from_statistics({'model_stats': [stats]}).last_inference_ms
        for stats in statistics.get('model_stats') or ()
    }
    return _Engine(index, last_used, await read_engine_memory())


def _task_of(name: str) -> str | None:
    if name in _BOX_DETECTORS:
        return 'detect'
    if name in _EMBED or name == FRAME_ENGINE_FACE_RECOGNISER:
        return 'embed'
    return 'ocr' if name in _OCR else None


def _listed(
    uploaded: Sequence[model_uploads.UploadedModel], promoted: Sequence[LiveModel]
) -> list[_Listed]:
    """Every row, in the order the screen shows the groups; the table first, so it is never the part cut off."""
    table = [
        _Listed(e.name, e.kind, e.model_set, e.purpose, _task_of(e.name), e.stages)
        for e in model_sets.catalogue(ServedModels.CORE_ENCODER)
    ]
    table.sort(key=lambda row: _GROUP_ORDER.index(_group_of(row)))
    named = {row.name for row in table}
    yours = [
        _Listed(
            m.name,
            'uploaded',
            'detectors',
            m.purpose or words.PURPOSE_UPLOADED,
            m.task,
            ('detect',),
            tuple(m.labels),
        )
        for m in uploaded
        if m.name not in named
    ]
    yours += [
        _Listed(
            live.promotion.served_name,
            'promoted',
            'detectors',
            words.PURPOSE_PROMOTED.format(project=live.owner_slug),
            live.model.task,
            ('detect',),
            tuple(live.model.labels),
            live.owner_slug,
        )
        for live in promoted
        if live.promotion.served_name not in named
    ]
    return [*table, *yours]


def _group_of(row: _Listed) -> words.GroupKey:
    if row.kind == 'add_on':
        return 'add_ons'
    if row.kind in ('uploaded', 'promoted'):
        return 'yours'
    return 'library' if row.model_set == 'library_ingest' else 'on_demand'


def _tree_mib(folder: Path) -> int | None:
    if not folder.is_dir():
        return None
    total = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file() and not p.is_symlink())
    return -(-total // _MIB)


def _files(names: Sequence[str], card: EngineCard | None) -> dict[str, _Folder]:
    """The files of each model (blocking: run in a thread)."""
    root = model_repo_dir()
    out: dict[str, _Folder] = {}
    for name in names:
        model_dir = root / name
        versions = model_folder.existing_versions(model_dir)
        latest = model_dir / str(versions[-1]) if versions else None
        record = (
            engine_records.engine_mib(
                latest, card_name=card.name, compute_capability=card.compute_capability
            )
            if latest is not None and card is not None
            else None
        )
        built = latest is not None and model_folder.is_native_model(latest)
        out[name] = _Folder(built, _tree_mib(model_dir), record)
    return out


async def _folders(names: Sequence[str], memory: EngineMemory | None) -> dict[str, _Folder]:
    """The files of each model, and whether a model without an engine of this card can run: the frame engine
    says which models it refuses without one (:func:`engine_needs.engine_required`)."""
    card = None if memory is None else memory.card
    out = await asyncio.to_thread(_files, names, card)
    without = [name for name, f in out.items() if f.built and f.record_mib is None]
    # the metrics port that did not answer for the memory is the one asked here
    required = {} if memory is None else await engine_needs.engine_required(without)
    for name in without:
        needs = required.get(name)
        if needs is None:
            out[name] = replace(out[name], unknown=words.STATE_WORDS[None])
        elif needs and card is None:
            out[name] = replace(out[name], unknown=words.CARD_UNKNOWN_STATE)
        elif needs:
            out[name] = replace(out[name], built=False)
    return out


def lock_reason(
    name: str, facts: model_unload_guard.ProfileFacts | str, *, faces_off: bool
) -> str | None:
    """Why ``name`` cannot be turned off; ``facts`` is the words of a profile read that failed."""
    if faces_off:
        return words.LOCK_FACES_OFF
    if isinstance(facts, str):
        return facts
    own = model_unload_guard.deployment_detectors()
    if name in own:
        return words.LOCK_DEPLOYMENT_DETECTOR
    if name == video_object_model():
        return words.LOCK_VIDEO_DEFAULT
    for slug, region in facts.regions.items():
        if name in model_unload_guard.profile_run_models([region]) - own:
            return words.LOCK_REGION_PROFILE.format(project=slug)
    for slug, models in facts.ingest.items():
        if name in models:
            return words.LOCK_INGEST_PROFILE.format(project=slug)
    return None


async def profile_facts() -> model_unload_guard.ProfileFacts | str:
    try:
        return await model_unload_guard.read_profile_facts()
    except UnreadableRegionProfileError as exc:
        return words.LOCK_UNREADABLE_PROFILE.format(project=exc.slug)


def _users(name: str, records: _Records) -> tuple[list[CatalogUser], int]:
    named, more = records.users.get(name, ([], 0))
    out = [
        CatalogUser(
            kind=u.kind,
            project=u.project,
            profile=u.profile,
            words=(words.USER_INGEST if u.kind == 'ingest_profile' else words.USER_REGION).format(
                profile=u.profile, project=u.project
            ),
        )
        for u in named
    ]
    if name == video_object_model():
        out.append(
            CatalogUser(
                kind='video_default', project=None, profile=None, words=words.USER_VIDEO_DEFAULT
            )
        )
    return out, more


def _state_words(state: str | None, reason: str | None, *, folder: _Folder) -> str:
    if not folder.built:
        return words.NOT_BUILT_WORDS
    if folder.unknown is not None and state not in ('READY', 'LOADING', 'UNLOADING'):
        return folder.unknown
    if reason is not None:
        return words.LOAD_FAILED
    return words.STATE_WORDS.get(state, words.STATE_WORDS[None])


def _row(
    row: _Listed,
    *,
    engine: _Engine,
    folder: _Folder,
    records: _Records,
    facts: model_unload_guard.ProfileFacts | str,
    turned_off: frozenset[str],
    started: frozenset[str],
    conversion: ExportTaskStatus | None,
) -> CatalogModel:
    faces_off = faces_hold_off(row.name)
    on = row.name not in turned_off and not faces_off
    # a model that is off can always be turned on again, unless a deployment switch holds it off
    locked = lock_reason(row.name, facts, faces_off=faces_off) if on or faces_off else None
    listed = None if engine.index is None else engine.index.get(row.name)
    state = None if listed is None else _STATES.get(listed['state'])
    reason = None
    if listed is not None and state == 'UNAVAILABLE' and 'unload' not in listed['reason'].lower():
        reason = listed['reason'] or None
    measured = None if engine.memory is None else engine.memory.model_bytes.get(row.name)
    vram: int | None = folder.record_mib
    source: VramSource = 'engine_record'
    if vram is None:
        vram = None if measured is None else -(-measured // _MIB)
        source = 'unknown' if vram is None else 'measured'
    used_by, more = _users(row.name, records)
    used_ms = engine.last_used_ms.get(row.name, 0)
    labels = row.labels
    if row.task == 'detect' and not labels:
        labels = tuple(name for _, name in sorted(get_class_names(row.name).items()))
    return CatalogModel(
        name=row.name,
        display_name=model_display_name(row.name),
        kind=row.kind,
        group=_group_of(row),
        purpose=row.purpose,
        task=row.task,
        stages=[CatalogStage(stage=s, label=STAGE_LABELS[s]) for s in row.stages],
        model_set=row.model_set,
        project=row.project,
        in_start_list=row.name in started,
        on=on,
        can_turn_off=locked is None,
        locked_reason=locked,
        built=folder.built,
        state=state,
        state_reason=reason,
        state_words=_state_words(state, reason, folder=folder),
        disk_mib=folder.disk_mib,
        vram_mib=vram,
        vram_source=source,
        vram_words=words.MEMORY_UNKNOWN if vram is None else words.memory_words(vram),
        last_used_at=dt.datetime.fromtimestamp(used_ms / 1000, dt.UTC) if used_ms > 0 else None,
        class_names=list(labels) if row.task == 'detect' else [],
        conversion=None
        if conversion is None
        else CatalogConversion(
            state=conversion.status,
            step=conversion.current_step,
            progress=conversion.progress,
            code=conversion.error_code,
            words=conversion.message,
        ),
        used_by=used_by,
        used_by_more=more,
    )


def _card(memory: EngineMemory | None) -> CatalogCard:
    card = None if memory is None else memory.card
    total = None if card is None else card.memory_total_mib
    held = None if memory is None else -(-memory.leased_bytes // _MIB)
    reserve = env_int('OP_FRAME_ENGINE_VRAM_RESERVE_MIB', 1024, minimum=0)
    free = None if total is None or held is None else max(0, total - reserve - held)
    tiers = installed_tiers() or ()
    services = [
        CatalogService(name=name, tier=tier, words=text)
        for name, tier, variable, text in words.CARD_SERVICES
        if tier in tiers and card_position(variable) == card_position()
    ]
    if memory is None:
        text = words.CARD_ENGINE_SILENT
    else:
        text = words.CARD_UNKNOWN if card is None else words.CARD_FREE
    return CatalogCard(
        name=None if card is None else card.name,
        total_mib=total,
        engine_mib=held,
        reserve_mib=reserve,
        free_for_models_mib=free,
        words=text,
        services=services,
    )


def faces_hold_off(name: str) -> bool:
    """Whether ``OP_FACES_ENABLED=false`` holds the model off."""
    return name in model_sets.FACE_MODELS and not faces_enabled()


async def known_names() -> frozenset[str]:
    """Every name the catalog can list."""
    records = await _read_records()
    return frozenset(r.name for r in _listed(records.uploaded, await model_registry.all_live()))


async def catalog() -> ModelCatalogResponse:
    loaded = await store.current_loaded()
    records = await _read_records()
    facts = await profile_facts()
    promoted = await model_registry.all_live()
    exports = await model_export_jobs.list_export_tasks()
    engine = await _read_engine()

    rows = _listed(records.uploaded, promoted)
    more = len(rows) > MAX_CATALOG_MODELS
    rows = rows[:MAX_CATALOG_MODELS]
    folders = await _folders([r.name for r in rows], engine.memory)
    conversions: dict[str, ExportTaskStatus] = {}
    for task in exports:  # newest first
        conversions.setdefault(task.served_name, task)
    turned_off = frozenset(loaded.settings.models.turned_off)
    started = preloaded_models()
    return ModelCatalogResponse(
        models=[
            _row(
                row,
                engine=engine,
                folder=folders[row.name],
                records=records,
                facts=facts,
                turned_off=turned_off,
                started=started,
                conversion=conversions.get(row.name) if row.kind == 'uploaded' else None,
            )
            for row in rows
        ],
        groups=[CatalogGroup(key=key, title=title, help=text) for key, title, text in words.GROUPS],
        card=_card(engine.memory),
        more_not_listed=more,
        engine_reachable=engine.index is not None,
        settings_revision=loaded.revision,
        upload_words=words.UPLOAD_WORDS,
        applies_words=words.APPLIES_WORDS,
    )
