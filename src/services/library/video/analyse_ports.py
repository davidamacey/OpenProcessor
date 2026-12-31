"""The analysis job's real ports: the database, the store, the photo engine and the engines of one run.

Each database call is its own short transaction (``JobContext.session``): no session is held across a call to
an engine, and a window is one transaction. Built once per job delivery by :func:`open_ports` inside the bound
project.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.clients import video_engine as engine_client
from src.clients.engine_control import EngineControlError
from src.config.job_kinds import KINDS
from src.config.project_context import current_project, current_project_key
from src.config.storage import storage_root_paths
from src.db.repos import video_frames as repo, video_playables as playables
from src.db.repos.analysers import (
    LedgerEntry,
    face_detector_analyser,
    face_grouping_analyser,
    forget_ledger,
    get_or_create_analyser,
    photo_text_analyser,
    record_ledger,
    renditions_analyser,
    signals_analyser,
    video_object_analyser,
)
from src.db.repos.embedding_spaces import get_model_version_by_id
from src.db.repos.video_dispatch_reads import WAITING_FOR_COPY
from src.db.repos.video_still_boxes import BoxAnalysers
from src.db.session import async_session_factory, project_tx
from src.domain import frame_engine_wire as wire, video_keys
from src.domain.decode_route import VIDEO_PREPARED
from src.domain.embedding_spaces import Target
from src.domain.job_failure import JobFailedError
from src.domain.staged_analysis import STAGE_OFF_REASON
from src.domain.video_analysis import ANALYSIS_VERSION
from src.domain.video_codec import VideoFacts
from src.domain.wire_ids import to_wire
from src.services import engine_faces, engine_inference
from src.services.core_encoder import encoder_of
from src.services.curation.detector_class_map import ensure_detector_classes
from src.services.jobs.service import SYSTEM_REQUESTER, Outbox
from src.services.library import settings as library_settings
from src.services.library.encoder_choice import chosen_key
from src.services.library.video import (
    analyse_stills,
    job_common,
    lifecycle,
    objects_job,
    prompts_job,
    storyboard_job,
)
from src.services.library.video.analyse_choice import ChoiceInputs, RunChoice, choice_inputs
from src.services.library.video.analyse_job import CopyState, Ports
from src.services.library.video.register import ANALYSER_KIND, video_analyser
from src.services.models import residency
from src.services.models.model_wait import naming_refused_sign_in
from src.services.periodic.runner import start_job_or_busy
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from src.clients.model_pool import AsyncModelPool
    from src.clients.video_engine import EngineApi
    from src.db.repos.embedding_spaces import SpaceRow
    from src.tasks.runtime.context import JobContext

COPY_KIND: Final = 'library_video_transcode'
COPY_MODE: Final = 'analysis'
FOLLOW_UP_KINDS: Final = (
    'library_video_captions',
    'library_video_tracks',
    'library_video_highlight',
    'library_video_transcript',
    storyboard_job.KIND,
)
"""The jobs that follow an analysed video, by the names their lanes register; one not registered is said in the result.
The prompt job follows it too, but only when the video's choice has the stage ``open_vocab`` (:data:`PROMPT_KIND`)."""
PROMPT_KIND: Final = prompts_job.KIND
REFUSED_FOLLOW_UP_KINDS: Final = ('library_video_captions',)
"""The jobs that follow a video the analysis refused: the ones that read the file and not the analysis. A video the
engine cannot read still plays, so the subtitle streams inside it are still read."""
_FOLLOW_UP_IDEMPOTENCY: Final = '{kind}:{image}:{run}'
"""One follow-up per analysis run: ``run`` is the analysis job's id, so a re-analysis queues its own."""


def face_ledger_entry(photo_key: int, analyser_id: int, *, faces: bool) -> LedgerEntry:
    """The ``face_detector`` row of an analysed video: ``done`` when faces ran, else ``skipped`` with the reason a
    photo's row has when a stage is off (``stage_off``: the library's switch, the deployment's or the video's own
    choice)."""
    return LedgerEntry(
        photo_key,
        'face_detector',
        analyser_id,
        'done' if faces else 'skipped',
        None if faces else STAGE_OFF_REASON,
    )


class _Blobs:
    """The rooted store, synchronous (the job calls it through ``asyncio.to_thread``)."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def write(self, key: str, data: bytes) -> None:
        self._store.write_atomic(key, data)

    def read(self, key: str) -> bytes:
        with self._store.open_read(key) as handle:
            data: bytes = handle.read()
        return data

    def delete(self, key: str) -> None:
        self._store.delete_prefix(key)


class _Db:
    """The ``VideoDb`` of one video of the bound project."""

    def __init__(
        self,
        ctx: JobContext,
        project: uuid.UUID,
        image_id: uuid.UUID,
        lock_key: int,
        project_key: int,
        store: Any,
    ) -> None:
        self._ctx, self._project, self._image = ctx, project, image_id
        self._lock_key, self._project_key, self.store = lock_key, project_key, store
        self._facts: repo.VideoJobFacts | None = None
        self.spaces: repo.WindowSpaces | None = None
        self.frame_space: SpaceRow | None = None
        self.text_analyser = 0
        self.face_analyser = 0
        self.box_analysers: BoxAnalysers | None = None
        self.object_analyser: int | None = None
        self.values = library_settings.LibraryValues()

    async def open(self) -> None:
        """The spaces and analysers a window is stored under; refuses a library with no video-frame space."""
        async with self._ctx.session() as session:
            primary = await repo.primary_spaces(session, self._project)
            track_model = await self._track_model(session, primary.get(Target.VIDEO_TRACK))
            self.values = await library_settings.read_values(session, self._project)
            self.face_analyser = await face_detector_analyser(
                session, engine_faces.face_spec(engine_faces.FACE_CONFIDENCE)
            )
            self.text_analyser = await photo_text_analyser(session, engine_inference.ocr_spec())
        video_space = primary.get(Target.VIDEO_FRAME)
        if video_space is None:
            raise JobFailedError(
                'no_video_frame_space',
                'this library has no video-frame vector space (it predates videos)',
            )
        self.frame_space = primary.get(Target.FRAME)
        # the face space is always there: a run's reset drops the face vectors of the frames it replaces
        self.spaces = repo.WindowSpaces(
            video_space, primary.get(Target.FACE), primary.get(Target.VIDEO_TRACK), track_model
        )

    @staticmethod
    async def _track_model(session: Any, space: SpaceRow | None) -> str | None:
        """The served model name of the track space's encoder: what a track's ``appearance_model`` must equal."""
        if space is None:
            return None
        version = await get_model_version_by_id(session, space.model_version_id)
        return None if version is None else version.image_model

    async def open_boxes(self, plan: RunChoice, pose: wire.PoseSpec | None) -> None:
        """The analyser of each source whose boxes this run writes: the objects of the detector the engine runs
        and the people of the pose model, only while the choice keeps stills for labeling. The object analyser alone
        is also made while the choice runs ``plates`` without keeping stills: the best still of a vehicle track has
        its ``object`` box written under it."""
        keep = plan.choice.keep_stills
        reads_plates = plan.choice.runs('plates')
        if not keep and not reads_plates:
            return
        by_source: dict[str, int] = {}
        async with self._ctx.session() as session:
            if plan.tasks.object_model is not None:
                self.object_analyser = await video_object_analyser(session, plan.tasks.object_model)
                if keep:
                    by_source['object'] = self.object_analyser
            if pose is not None and keep:
                by_source['pose'] = await get_or_create_analyser(
                    session, kind='detector', name=pose.model, version='', params=pose.to_json()
                )
        if keep:
            self.box_analysers = BoxAnalysers(by_source)

    async def facts(self) -> repo.VideoJobFacts | None:
        async with self._ctx.session() as session:
            self._facts = await repo.video_facts(session, self._project, self._image)
        return self._facts

    async def choice_inputs(self) -> ChoiceInputs:
        async with self._ctx.session() as session:
            return await choice_inputs(session, self._project)

    async def resume(self, photo_key: int, *, from_zero: bool) -> tuple[int, int]:
        async with self._ctx.session() as session:
            return await repo.run_numbers(session, photo_key, from_zero=from_zero)

    async def write_window(self, photo_key: int, write: repo.WindowWrite) -> repo.StoredWindow:
        """The window in one transaction. The first window of a run that replaces an earlier analysis also puts
        the video's face rows of the ledger back to the start (``face_detector`` pending, ``face_grouping``
        forgotten: it is written again when the new analysis finishes, so a person rule never passes a video whose
        new faces are not placed)."""
        assert self.spaces is not None  # open() ran
        async with self._ctx.session() as session:
            stored = await repo.store_window(
                session,
                self._project,
                self._lock_key,
                photo_key,
                write,
                self.spaces,
                text_analyser=self.text_analyser,
                box_analysers=self.box_analysers,
                object_analyser=self.object_analyser,
            )
            if write.start is not None and write.start.reset:
                await record_ledger(
                    session,
                    self._project,
                    [LedgerEntry(photo_key, 'face_detector', self.face_analyser, 'pending')],
                )
                await forget_ledger(session, self._project, [photo_key], 'face_grouping')
            return stored

    async def refuse(self, photo_key: int, code: str, *, basis: str | None = None) -> None:
        """A refusal is final: the ledger row is ``failed`` and its reason the code (the words are served from
        the code); the dispatcher reads ``pending`` rows only, and only a re-analysis sets it back. ``basis`` is what an
        engine's refusal was made under (see :func:`~...analyse_job._refusal_basis`)."""
        async with self._ctx.session() as session:
            analyser = await video_analyser(session)
            await record_ledger(
                session,
                self._project,
                [LedgerEntry(photo_key, ANALYSER_KIND, analyser, 'failed', code)],
            )
            await repo.set_refusal_basis(session, photo_key, basis)

    def _playable_source(self) -> lifecycle.PlayableSource:
        facts = self._facts
        assert facts is not None  # facts() ran
        return lifecycle.PlayableSource(
            facts.photo_key,
            self._image,
            VideoFacts(None, None, None, None, None, None, facts.width, facts.height,
                       facts.rotation_deg, facts.frame_rate, facts.size_bytes, facts.duration_s),
        )  # fmt: skip

    async def mark_waiting_for_copy(self, photo_key: int) -> None:
        async with self._ctx.session() as session:
            analyser = await video_analyser(session)
            await record_ledger(
                session,
                self._project,
                [LedgerEntry(photo_key, ANALYSER_KIND, analyser, 'pending', WAITING_FOR_COPY)],
            )

    async def _copy_view(self) -> lifecycle.PlayableView | None:
        async with self._ctx.session() as session:
            return await lifecycle.view_of_video(session, self._project, self._image, COPY_MODE)

    def _copy_folder(self, view: lifecycle.PlayableView) -> str:
        assert view.playable_key is not None  # a row that exists has a key
        return video_keys.playable_folder(
            self._project_key, self._image, COPY_MODE, view.playable_key
        )

    async def _ready_copy(self) -> lifecycle.PlayableView | None:
        """The copy row when it is ready and its file is the current recipe's (``video_keys.ANALYSIS_RECIPE``)."""
        view = await self._copy_view()
        if view is None or view.state != 'ready' or view.playable_key is None:
            return None
        key = video_keys.analysis_file(self._copy_folder(view))
        return view if await asyncio.to_thread(self.store.exists, key) else None

    async def analysis_copy_ready(self) -> bool:
        return await self._ready_copy() is not None

    async def _drop_stale_copy(self) -> None:
        """A ready row whose file is not the current recipe's (an older recipe made it, or the file is gone) is
        removed, folder first and then the row, so the preparation below makes the copy again."""
        view = await self._copy_view()
        if view is None or view.state != 'ready' or await self._ready_copy() is not None:
            return
        assert view.playable_key is not None  # a ready row has a key
        await asyncio.to_thread(self.store.delete_prefix, self._copy_folder(view))
        async with self._ctx.session() as session:
            await playables.delete(session, view.playable_key)

    async def request_analysis_copy(self) -> CopyState:
        await self._drop_stale_copy()
        view = await lifecycle.prepare(
            async_session_factory(),
            self._project,
            self._playable_source(),
            COPY_MODE,
            COPY_KIND,
            project_key=self._project_key,
            store=self.store,
        )
        if view.state in ('ready', 'failed'):
            return view.state
        return 'preparing'

    async def copy_key(self) -> str:
        """The store key of the ready analysis copy's MP4."""
        view = await self._ready_copy()
        if view is None:
            raise JobFailedError(
                'analysis_copy_missing', 'the analysis copy of this video is not there'
            )
        return video_keys.analysis_file(self._copy_folder(view))

    async def finish_video(
        self,
        photo_key: int,
        poster_t_s: float | None,
        poster: analyse_stills.PosterResult | None,
        route: str,
        *,
        faces: bool,
    ) -> None:
        write = None
        if poster is not None and poster_t_s is not None:
            values = poster.signals
            write = repo.PosterWrite(
                poster_t_s,
                poster.thumbhash,
                poster.aspect,
                poster.grid_key,
                poster.vector,
                None if values is None else values.sharpness,
                None if values is None else values.exposure,
                None if values is None else values.colours,
            )
        facts = self._facts
        async with self._ctx.session() as session:
            analysers = {
                'renditions': await renditions_analyser(session),
                'signals': await signals_analyser(session),
            }
            await repo.finish_video(
                session,
                self._project,
                self._lock_key,
                photo_key,
                poster=write,
                frame_space=self.frame_space,
                analysers=analysers,
                version=ANALYSIS_VERSION,
                route=route,
                duration_s=None if facts is None else facts.duration_s,
            )
            video = await video_analyser(session)
            grouping = await face_grouping_analyser(session) if faces else None
            await record_ledger(
                session,
                self._project,
                [
                    LedgerEntry(photo_key, ANALYSER_KIND, video, 'done'),
                    face_ledger_entry(photo_key, self.face_analyser, faces=faces),
                    # the video's faces exist now: its grouping row opens here, never at registration
                    *(
                        [LedgerEntry(photo_key, 'face_grouping', grouping, 'pending')]
                        if grouping is not None
                        else []
                    ),
                    *(
                        [LedgerEntry(photo_key, 'renditions', analysers['renditions'], 'done')]
                        if write is not None
                        else []
                    ),
                ],
            )


async def _class_names(names: Sequence[str]) -> dict[str, str]:
    """The registry's spelling of each class name the engine's tracker used (created under the detector group);
    a name whose class is retired stays as the engine spelled it."""
    if not names:
        return {}
    registry_names = await ensure_detector_classes([(normalize_class_name(n), n) for n in names])
    return {
        n: found[1] if (found := registry_names.get(normalize_class_name(n))) else n for n in names
    }


async def _follow_ups(
    project: uuid.UUID,
    image_id: uuid.UUID,
    run: uuid.UUID,
    *,
    analysed: bool = True,
    prompts: bool = False,
) -> dict[str, list[str]]:
    """Queue the jobs that follow an analysed video (a refused one: :data:`REFUSED_FOLLOW_UP_KINDS`), by their
    registered kind names, and the prompt job when the choice runs ``open_vocab`` (``prompts``); a kind no lane
    registered yet is not queued and is named in the answer, and one whose exclusive group is live is named as
    busy. The rows are written in one transaction and sent after it, so a broker that is away leaves them
    ``queued`` for the reaper and does not fail the analysis."""
    queued: list[str] = []
    busy: list[str] = []
    missing: list[str] = []
    kinds = (
        (*FOLLOW_UP_KINDS, *((PROMPT_KIND,) if prompts else ()))
        if analysed
        else REFUSED_FOLLOW_UP_KINDS
    )
    outbox = Outbox()
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            for kind in kinds:
                if kind not in KINDS:
                    missing.append(kind)
                    continue
                started = await start_job_or_busy(
                    project,
                    kind,
                    _FOLLOW_UP_IDEMPOTENCY.format(kind=kind, image=to_wire(image_id), run=run),
                    params={'image_id': to_wire(image_id)},
                    requested_by=SYSTEM_REQUESTER,
                    parent_job_id=run,
                    within=(session, outbox),
                )
                (queued if started else busy).append(kind)
            if analysed:
                started = await start_job_or_busy(
                    project,
                    objects_job.JOB_KIND,
                    objects_job.START_KEY.format(run=run),
                    requested_by=SYSTEM_REQUESTER,
                    parent_job_id=run,
                    within=(session, outbox),
                )
                (queued if started else busy).append(objects_job.JOB_KIND)
        await outbox.send(session, project)
    return {'queued': queued, 'busy': busy, 'not_registered': missing}


async def open_db(ctx: JobContext, project: uuid.UUID) -> tuple[_Db, repo.VideoJobFacts] | None:
    """The database port of this delivery's video and the video's facts, or ``None`` when the video is not
    there."""
    from src.clients.storage.roots import build_rooted_store

    image_id = uuid.UUID(str(ctx.params['image_id']))
    record = current_project().record
    assert record.lock_key is not None  # a bound project has its lock key
    store = build_rooted_store(storage_root_paths())
    db = _Db(ctx, project, image_id, record.lock_key, current_project_key(), store)
    await db.open()
    facts = await db.facts()
    return None if facts is None else (db, facts)


async def prepare_models(models: Sequence[str], keep: Sequence[str] = ()) -> None:
    """:attr:`Ports.prepare`: each of ``models`` READY on the frame engine; none of them, and none of ``keep``, is
    unloaded for another.

    Raises:
        VideoEngineUnavailableError: the engine refused or could not load one now; the job waits and tries again.
        EngineCredentialsRefusedError: it refused this server's sign-in.
    """
    try:
        with naming_refused_sign_in():
            await residency.prepare(models, keep=keep)
    except EngineControlError as exc:
        raise engine_client.VideoEngineUnavailableError(str(exc)) from exc


def track_crop_encoder(
    values: library_settings.LibraryValues, *, has_track_space: bool
) -> str | None:
    """The served model of the library's crop encoder (the one its photos' box vectors are made by), which the video
    engine makes the object tracks' vectors with; ``None`` for a library with no video-track space, whose vectors
    would be refused at the store."""
    return encoder_of(chosen_key(values)).crop.model if has_track_space else None


def open_ports(
    ctx: JobContext,
    project: uuid.UUID,
    engine: EngineApi,
    photo_engine: AsyncModelPool,
    db: _Db,
    facts: repo.VideoJobFacts,
    plan: RunChoice,
    pose: wire.PoseSpec | None = None,
) -> Ports:
    """The ports of this delivery's video for the tasks of ``plan`` (its stills go to ``photo_engine``, with the pose
    model ``pose`` when the choice runs it)."""
    image_id = facts.image_id
    project_key = current_project_key()
    store = db.store
    assert db.spaces is not None  # open() ran
    analyser = analyse_stills.StillAnalyser(
        db.values,
        plan.choice,
        pool=photo_engine,
        video_image_id=image_id,
        photo_key=facts.photo_key,
        face_analyser=db.face_analyser,
        text_analyser=db.text_analyser,
        pose=pose,
    )

    @contextlib.asynccontextmanager
    async def media_path(route: str) -> AsyncIterator[Path]:
        if route == VIDEO_PREPARED:
            async with job_common.source_file(store, await db.copy_key(), 'present') as path:
                yield path
        else:
            async with job_common.source_file(store, facts.path, facts.source_state) as path:
                yield path

    async def poster(jpeg: bytes) -> analyse_stills.PosterResult | None:
        return await analyse_stills.poster(
            jpeg,
            pool=photo_engine,
            project_key=project_key,
            image_id=image_id,
            encoder=encoder_of(chosen_key(db.values)),
            embed=plan.choice.runs('embed_frame'),
        )

    return Ports(
        engine=engine,
        db=db,
        blobs=_Blobs(store),
        analyse_still=analyser.analyse,
        poster_call=poster,
        follow_ups=lambda analysed: _follow_ups(
            project, image_id, ctx.job_id, analysed=analysed, prompts=plan.choice.runs('open_vocab')
        ),
        class_names=_class_names,
        media_path=media_path,
        still_key=lambda t_s: video_keys.still_file(project_key, image_id, t_s),
        prepare=prepare_models,
        plan=plan,
        crop_encoder=track_crop_encoder(db.values, has_track_space=db.spaces.track is not None),
    )
