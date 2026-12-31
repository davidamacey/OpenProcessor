"""The library settings: the one reader of ``project_settings.library`` and the ``{L}/settings`` answers.

The keys live in one JSON column of the project's settings row, so the row's revision is the
settings' revision (a write of any settings column moves it). Every other lane reads a key through
:func:`read_values`; no other module reads the column (``tests/library/test_library_settings.py``
scans for it). A key a person never set reads as its default.

``home_place`` is stored as the ``place`` filter value (``country:PT``, ``admin1:PT.14`` or
``locality:<geonames_id>``) and served as a ``PlaceRef``. ``home_inferred`` is not a setting: it is the residence the
graph's places stage found (:func:`home_inferred`), served beside the person's own ``home_place``.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, get_args

from cachetools import TTLCache

from src.config.faces import faces_enabled
from src.config.job_kinds.library_meanings import CAPTIONS_JOB_KIND
from src.config.plate_text import plate_text_ceiling
from src.config.project_context import try_current_project
from src.config.storage import store_is_bucket
from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    deployment_counters as counters,
    erasure_purges,
    graph_entities,
    library_calendar as calendar_repo,
    library_events as events_repo,
    library_place_reads,
    settings as repo,
)
from src.db.repos.config_base import RevisionConflictError
from src.db.session import project_tx
from src.domain import model_sets, people_words
from src.domain.country_names import country_name
from src.domain.graph_places import HOME, INFERRED, home_model
from src.domain.library_day import local_day, local_hour, zone_names
from src.domain.location_policy import serves_places, serves_towns
from src.domain.place_keys import parse_place_key
from src.domain.query_sentence_text import shipped_languages
from src.domain.storage_tree import BUCKET_REFUSAL, TOKENS
from src.schemas.curation.library_create import (
    DEFAULT_TREE_TEMPLATE,
    LibrarySettings,
    LibrarySettingsPatch,
    SearchTranslation,
    VlmTitles,
)
from src.schemas.curation.library_organise import PlaceRef
from src.services.core_encoder import install_encoder
from src.services.curation.plate_text_mode import project_mode
from src.services.jobs.service import start_job
from src.services.labeling.vlm_url_policy import UrlSyntaxError, acompute_locality, on_this_host
from src.services.library.memories.labeler import active_labeler
from src.services.projects.counter_watch import get_counter_watch
from src.services.rejections import rejection
from src.services.server_settings import store as server_settings_store
from src.services.system_capabilities import plate_text_status


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.settings import SettingsRow
    from src.services.labeling.vlm_labeler import VlmLabeler
    from src.services.system_capabilities import PlateTextStatus

TITLE_LANGUAGES = ('en',)
"""The language codes of the title files this build ships (``examples/memory_titles/<code>.json``)."""
DEFAULT_SEARCH_LANGUAGES = ('es', 'fr', 'de', 'pt', 'zh')
"""The languages a library's search understands besides English until the person changes them."""
QUARANTINE_DAYS = (1, 365)
HEALTH_CHECK_MINUTES = (5, 600)
HEALTH_CHECK_SHARE = (0.001, 1.0)
_BRACED = re.compile(r'\{[^{}]*\}')
_NULLABLE = frozenset({'home_place', 'holiday_country', 'holiday_subdivision', 'time_zone'})


@dataclass(frozen=True)
class LibraryValues:
    """Every library setting with its default for a key never set, and the row's revision."""

    language: str = 'en'
    home_place: str | None = None
    holiday_country: str | None = None
    holiday_subdivision: str | None = None
    memories_enabled: bool = True
    vlm_titles: str = 'off'
    questions: str = 'off'
    search_languages: tuple[str, ...] = DEFAULT_SEARCH_LANGUAGES
    search_translation: str = 'local'
    calendar_store_descriptions: bool = False
    hide_low_quality: bool = False
    body_link: bool = False
    time_zone: str | None = None
    """An IANA zone name; ``None`` is UTC. :func:`src.domain.library_day.local_day` is the one reader."""
    faces_enabled: bool = True
    quarantine: bool = False
    quarantine_days: int = 30
    face_regions_import: bool = False
    face_regions_export: bool = False
    storage_tree: bool = False
    storage_tree_template: str = DEFAULT_TREE_TEMPLATE
    health_check_minutes: int = 60
    health_check_share: float = 0.05
    video_transcript: bool = False
    machine_captions: bool = True
    """Whether a vision model on this host writes a short caption for each photo in the background
    (:mod:`src.services.library.captions`); off stops the job and hides the captions in the detail and in search."""
    captions_indexed_on: bool = True
    """A machine key (never patched, never on the wire): the state of ``machine_captions`` the search documents were
    last made with; a difference is work for the caption job."""
    captions_after: int = 0
    """A machine key (never patched, never on the wire): the ``photo_key`` the last run of the caption job tried
    last, where the next one goes on; ``0`` is the start of the list."""
    transcripts_before: int = 0
    """A machine key (never patched, never on the wire): the ``video_key`` the transcript sweep's walk down the
    library goes on below; ``0`` starts at the newest video."""
    encoder: str | None = None
    """The library's encoder, ``pe`` or ``mobileclip``; ``None`` is the install's ``OP_CORE_ENCODER``. Set only by
    ``PUT {L}/encoder`` (:func:`set_encoder`), never by the settings patch;
    :func:`src.services.library.encoder_choice.chosen_key` is the one reader."""
    home_model_cut: str | None = None
    """A machine key (never patched, never on the wire): the fingerprint of the home the events were last cut with
    (:mod:`src.services.library.graph.home_cut`)."""
    location_purged_policy: str | None = None
    """A machine key (never patched, never on the wire): the location policy the last whole location purge ran
    under (:mod:`src.services.source_backfill.location_purge`); ``None`` since the policy was last written. A
    value other than a tightened policy means a purge is still due (:func:`src.domain.location_policy.purge_due`)."""
    events_cut_policy: str | None = None
    """A machine key (never patched, never on the wire): the location policy the events and trips were last cut
    under; ``None`` since the policy was last written."""
    revision: int = 0


_KEYS = frozenset(LibraryValues.__dataclass_fields__) - {'revision'}


def language_options() -> list[str]:
    return list(TITLE_LANGUAGES)


def search_language_options() -> list[str]:
    """The languages search can understand besides English: those with a sentence words file."""
    return list(shipped_languages())


def time_zone_options() -> list[str]:
    return list(zone_names())


def values_of(stored: Mapping[str, Any], revision: int = 0) -> LibraryValues:
    """The settings of a stored ``library`` object: its known keys over the defaults."""
    known = {k: v for k, v in stored.items() if k in _KEYS}
    if 'search_languages' in known:
        known['search_languages'] = tuple(known['search_languages'])
    return LibraryValues(**known, revision=revision)


def stored_library(row: SettingsRow | None) -> Mapping[str, Any]:
    """The ``library`` object of a settings row; empty when the project has no row yet."""
    return {} if row is None else row.library


def row_values(row: SettingsRow | None) -> LibraryValues:
    """The library settings of a settings row over the defaults (the defaults when there is no row)."""
    return values_of(stored_library(row), 0 if row is None else row.revision)


def _invalid(message: str, valid: list[str] | None = None) -> Exception:
    extra = {} if valid is None else {'valid_ids': valid}
    return rejection(422, 'invalid_request', message, **extra)


def _in_range(name: str, value: Any, bounds: tuple[float, float]) -> None:
    low, high = bounds
    if not low <= value <= high:
        raise _invalid(f'{name}: {value} is outside {low:g} to {high:g}')


def _checked_template(value: str) -> None:
    """The tree layout: only the closed tokens, no ``..`` and no absolute path (it is joined under the
    tree's own folder, so a layout that leaves it would write elsewhere)."""
    if '..' in value or value.startswith(('/', '\\')) or '\x00' in value:
        raise _invalid('storage_tree_template: no ".." and no absolute path')
    unknown = sorted({t for t in _BRACED.findall(value) if t not in TOKENS})
    if unknown or '{' in _BRACED.sub('', value) or '}' in _BRACED.sub('', value):
        raise _invalid(
            f'storage_tree_template: only the tokens {", ".join(TOKENS)} are allowed',
            list(TOKENS),
        )


def _checked_search(name: str, value: Any) -> None:
    if name == 'search_languages':
        options = search_language_options()
        if len(set(value)) != len(value) or not set(value) <= set(options):
            raise _invalid(
                f'search_languages: only the codes {", ".join(options)}, each once', options
            )
    elif value not in get_args(SearchTranslation):
        raise _invalid(
            f'search_translation: {value!r} is not a choice', list(get_args(SearchTranslation))
        )


def _checked(name: str, value: Any) -> Any:
    if value is None:
        if name not in _NULLABLE:
            raise _invalid(f'{name}: null is not a value of this setting')
        return None
    if name == 'language' and value not in TITLE_LANGUAGES:
        raise _invalid(f'language: {value!r} is not shipped', language_options())
    if name == 'vlm_titles' and value not in get_args(VlmTitles):
        raise _invalid(f'vlm_titles: {value!r} is not a choice', list(get_args(VlmTitles)))
    if name in ('search_languages', 'search_translation'):
        _checked_search(name, value)
    if name == 'time_zone' and value not in zone_names():
        raise _invalid(f'time_zone: {value!r} is not a zone name this build knows')
    if name == 'quarantine_days':
        _in_range(name, value, QUARANTINE_DAYS)
    if name == 'health_check_minutes':
        _in_range(name, value, HEALTH_CHECK_MINUTES)
    if name == 'health_check_share':
        _in_range(name, value, HEALTH_CHECK_SHARE)
    if name == 'storage_tree_template':
        _checked_template(value)
    if name == 'storage_tree' and value and store_is_bucket():
        raise rejection(409, 'invalid_request', BUCKET_REFUSAL)
    if name == 'home_place':
        try:
            parse_place_key(value)
        except ValueError as exc:
            raise _invalid(str(exc)) from exc
    return value


def patched(stored: Mapping[str, Any], body: LibrarySettingsPatch) -> dict[str, Any]:
    """The stored object with the fields ``body`` names changed; every other key stays."""
    out = dict(stored)
    for name in sorted(body.model_fields_set - {'expected_revision'}):
        out[name] = _checked(name, getattr(body, name))
    return out


VALUES_CACHE_TTL_S = 300.0
"""The longest a read stays in the process cache; the settings revision decides in practice (see
:func:`read_values`)."""
_VALUES_CACHE: TTLCache[tuple[uuid.UUID, int], LibraryValues] = TTLCache(
    maxsize=512, ttl=VALUES_CACHE_TTL_S
)


async def read_values(session: AsyncSession, project_id: uuid.UUID) -> LibraryValues:
    """The library settings of the project, in the caller's project transaction. The reader every
    lane uses.

    A read is kept per process under the project's settings revision (``deployment_counters``,
    ``project_settings:<id>``): every write of the settings bumps it in its own transaction, and the process
    reads the counter at most once a second, so another process's change shows within about a second. A
    transaction that wrote the settings itself reads the row (its write is not committed), and a revision
    that cannot be read serves nothing from the cache."""
    wrote = project_id in session.sync_session.info.get(counters.SETTINGS_WRITTEN_INFO_KEY, ())
    revision = (
        None if wrote else await get_counter_watch().revision(counters.settings_counter(project_id))
    )
    if revision is not None and (kept := _VALUES_CACHE.get((project_id, revision))) is not None:
        return kept
    row = await repo.get_settings(session, project_id)
    values = LibraryValues() if row is None else values_of(row.library, row.revision)
    if revision is not None:
        _VALUES_CACHE[(project_id, revision)] = values
    return values


@dataclass(frozen=True)
class LocalMoment:
    """The library's settings and the library's day and hour at one instant."""

    values: LibraryValues
    day: dt.date
    hour: int


def moment_of(values: LibraryValues, now: dt.datetime | None = None) -> LocalMoment:
    """The library's day and hour at ``now`` (the clock when left out), in the zone of ``values``."""
    at = dt.datetime.now(dt.UTC) if now is None else now
    return LocalMoment(values, local_day(at, values.time_zone), local_hour(at, values.time_zone))


def day_of(values: LibraryValues, now: dt.datetime | None = None) -> dt.date:
    """The library's day at ``now`` (the clock when left out), in the zone of ``values``."""
    return moment_of(values, now).day


async def local_moment(
    session: AsyncSession, project_id: uuid.UUID, now: dt.datetime | None = None
) -> LocalMoment:
    """The library's settings, day and hour (``session`` is not inside ``project_tx``): what every
    "today" of the library reads, never the clock's own date."""
    async with project_tx(session, project_id):
        return moment_of(await read_values(session, project_id), now)


async def local_today(
    session: AsyncSession, project_id: uuid.UUID, now: dt.datetime | None = None
) -> dt.date:
    """The library's day; see :func:`local_moment`."""
    return (await local_moment(session, project_id, now)).day


async def place_ref(session: AsyncSession, key: str | None) -> PlaceRef | None:
    """The wire reference of a place key with the place's name; the key's own text names a place the
    data set does not hold."""
    if key is None:
        return None
    parsed = parse_place_key(key)
    if parsed.level == 'country':
        return PlaceRef(key=key, name=country_name(parsed.country or ''))
    if parsed.level == 'admin1':
        pair = (parsed.country or '', parsed.admin1 or '')
        names = await library_place_reads.admin1_names(session, [pair])
        return PlaceRef(key=key, name=names.get(pair, pair[1]))
    found = await events_repo.locality_names(session, [parsed.geonames_id or 0])
    return PlaceRef(key=key, name=found.get(parsed.geonames_id or 0, key))


@dataclass(frozen=True)
class HomeInferred:
    """The home the photos suggest: the place it lies within (``None`` when no gazetteer place is known) and the
    first day a photo was taken there."""

    place: PlaceRef | None
    since: dt.date | None


async def home_inferred(
    session: AsyncSession,
    project_id: uuid.UUID,
    values: LibraryValues,
    now: dt.datetime | None = None,
) -> HomeInferred | None:
    """The residence the graph inferred that is valid on the library's day, ``None`` when it found none. A home that
    comes from the ``home_place`` setting is not an inference and is never offered back to the person.
    ``session`` is inside ``project_tx``. It is derived from positions, so it is named only as the location policy
    allows: nothing under ``drop``, and no town but under ``store`` (the graph can be older than the policy)."""
    policy = await repo.location_policy_in(session, project_id)
    if not serves_places(policy):
        return None
    stored = await graph_entities.frequent_places(session, project_id)
    inferred = [s.fact for s in stored if s.fact.kind == HOME and s.fact.source == INFERRED]
    centre = home_model(inferred, None, None).at(day_of(values, now))
    current = next((f for f in inferred if f.centre == centre), None)
    if current is None:
        return None
    within = current.within
    if (
        within is not None
        and not serves_towns(policy)
        and parse_place_key(within).level == 'locality'
    ):
        within = None
    return HomeInferred(await place_ref(session, within), current.first_seen)


async def labeler_on_this_host(labeler: VlmLabeler) -> bool:
    """Whether the endpoint of ``labeler`` runs on this host (a picture may go there). Its locality is
    computed now, never from the listing cache; an address that is not a URL is not this host."""
    try:
        return on_this_host(labeler.base_url, await acompute_locality(labeler.base_url))
    except UrlSyntaxError:
        return False


async def active_labeler_here() -> tuple[VlmLabeler | None, bool]:
    """The project's active labeler, and whether it runs on this host (never for ``None``). The
    locality is computed fresh, not from the listing cache."""
    labeler = await active_labeler()
    if labeler is None:
        return None, False
    return labeler, await labeler_on_this_host(labeler)


async def lookup_available() -> bool:
    """Whether "What is this?" may be offered: the bound project's active vision endpoint runs on this
    host. False when no project is bound or no endpoint is active."""
    if try_current_project() is None:
        return False
    labeler = await active_labeler()
    return labeler is not None and await labeler_on_this_host(labeler)


async def _plate_reading(
    session: AsyncSession, project_id: uuid.UUID, status: PlateTextStatus
) -> dict[str, Any]:
    """The plate reading fields of the settings: the mode in force (the policy row under the ceiling, read
    through the one rule), and whether and how plates can be read here. Inside ``project_tx``."""
    ceiling_off = plate_text_ceiling() == 'off'
    return {
        'plate_text_mode': await project_mode(session, project_id),
        'plate_text_available': status.available and not ceiling_off,
        'plate_text_unavailable_reason': 'ceiling_off' if ceiling_off else status.reason,
        'plate_text_reader': status.reader,
    }


async def _faces_available(session: AsyncSession) -> bool:
    """Whether the server can find faces now: its switch, and the face models on."""
    turned_off = (await server_settings_store.read(session)).models.turned_off
    off = model_sets.stages_off(turned_off, encoder=install_encoder().key)
    return faces_enabled() and 'faces' not in off


async def _wire(
    session: AsyncSession,
    project_id: uuid.UUID,
    values: LibraryValues,
    *,
    lookup_available: bool = False,
    plates: PlateTextStatus,
) -> LibrarySettings:
    inferred = await home_inferred(session, project_id, values)
    return LibrarySettings(
        language=values.language,
        language_options=language_options(),
        home_place=await place_ref(session, values.home_place),
        home_inferred=None if inferred is None else inferred.place,
        home_inferred_since=None if inferred is None else inferred.since,
        holiday_country=values.holiday_country,
        holiday_subdivision=values.holiday_subdivision,
        memories_enabled=values.memories_enabled,
        vlm_titles=values.vlm_titles,
        questions=values.questions,
        search_languages=list(values.search_languages),
        search_language_options=search_language_options(),
        search_translation=values.search_translation,
        lookup_available=lookup_available,
        calendar_store_descriptions=values.calendar_store_descriptions,
        hide_low_quality=values.hide_low_quality,
        body_link=values.body_link,
        time_zone=values.time_zone,
        time_zone_options=time_zone_options(),
        faces_enabled=values.faces_enabled,
        faces_available=await _faces_available(session),
        quarantine=values.quarantine,
        quarantine_days=values.quarantine_days,
        face_regions_import=values.face_regions_import,
        face_regions_export=values.face_regions_export,
        storage_tree=values.storage_tree,
        storage_tree_template=values.storage_tree_template,
        health_check_minutes=values.health_check_minutes,
        health_check_share=values.health_check_share,
        video_transcript=values.video_transcript,
        machine_captions=values.machine_captions,
        **await _plate_reading(session, project_id, plates),
        revision=values.revision,
    )


async def get_settings_wire(session: AsyncSession, project_id: uuid.UUID) -> LibrarySettings:
    """``GET {L}/settings``."""
    available = await lookup_available()
    plates = await plate_text_status()
    async with project_tx(session, project_id):
        return await _wire(
            session,
            project_id,
            await read_values(session, project_id),
            lookup_available=available,
            plates=plates,
        )


async def set_encoder(
    session: AsyncSession, project_id: uuid.UUID, encoder: str, expected_revision: int
) -> LibraryValues:
    """Store the library's encoder choice (``PUT {L}/encoder``); every other key stays. 409
    ``revision_conflict`` when ``expected_revision`` is not the row's revision."""
    async with project_tx(session, project_id):
        row = await repo.get_settings(session, project_id, for_update=True)
        stored = {} if row is None else row.library
        try:
            saved = await repo.put_settings(
                session,
                project_id,
                expected_revision=expected_revision,
                changes={'library': {**stored, 'encoder': encoder}},
            )
        except RevisionConflictError as exc:
            raise rejection(
                409,
                'revision_conflict',
                'the library settings changed since you loaded them',
                current_revision=exc.current_revision,
            ) from exc
        return values_of(saved.library, saved.revision)


async def patch_settings(
    session: AsyncSession, project_id: uuid.UUID, body: LibrarySettingsPatch
) -> LibrarySettings:
    """``PATCH {L}/settings``: 422 for a value outside its choices, 409 ``revision_conflict`` when
    ``expected_revision`` is not the row's revision."""
    available = await lookup_available()
    plates = await plate_text_status()
    async with project_tx(session, project_id):
        row = await repo.get_settings(session, project_id, for_update=True)
        stored = {} if row is None else row.library
        if body.faces_enabled and await erasure_purges.faces_purge_running(session, project_id):
            raise rejection(409, 'in_use', people_words.PURGE_RUNNING)
        new = patched(stored, body)
        try:
            saved = await repo.put_settings(
                session,
                project_id,
                expected_revision=body.expected_revision,
                changes={'library': new},
            )
        except RevisionConflictError as exc:
            raise rejection(
                409,
                'revision_conflict',
                'the library settings changed since you loaded them',
                current_revision=exc.current_revision,
            ) from exc
        if values_of(stored).calendar_store_descriptions and not (
            values_of(saved.library).calendar_store_descriptions
        ):
            # data minimisation: entries Google does not resend would keep their text for good
            await calendar_repo.clear_descriptions(session, project_id)
        switched = values_of(stored).machine_captions != values_of(saved.library).machine_captions
        wire = await _wire(
            session,
            project_id,
            values_of(saved.library, saved.revision),
            lookup_available=available,
            plates=plates,
        )
    if switched:
        await _start_caption_resync(session, project_id, saved.revision)
    return wire


async def _start_caption_resync(
    session: AsyncSession, project_id: uuid.UUID, revision: int
) -> None:
    """Queue the caption job so the search documents follow the ``machine_captions`` switch at once. Best effort: a run
    already live (``job_busy``) ends and the next hourly tick finds the documents behind the switch and does it."""
    try:
        await start_job(
            session,
            CAPTIONS_JOB_KIND,
            project_id,
            params={},
            requested_by='api',
            idempotency_key=f'library_captions:switch:{project_id}:{revision}',
        )
    except RequestRejectedError as exc:
        if not (isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'):
            raise
