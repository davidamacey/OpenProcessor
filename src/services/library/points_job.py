"""The places-of-interest download as a job (kind ``library_points``): fetch, check, load, then name the photos.

``run_points_job`` downloads the published files into a temporary directory (``scripts/library/fetch_points.py``,
refusing a licence outside the three permissive ones), loads them whole (:mod:`points_load`) and ends; the places
job of every library then names the landmarks again (the load reopened their work). The progress the person
sees is the job's own: the phase and, while loading, rows read of the rows in the file. A cancelled or failed
install leaves the loaded set as it was.

``GET {L}/points`` (:func:`status`) serves the state in words; ``POST {L}/points/install`` (:func:`start`)
starts the job, or refuses with 409 while one runs (anywhere in the deployment).
"""

from __future__ import annotations

import asyncio
import functools
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.datasets._common import FetchError
from scripts.library import fetch_points
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_points as repo
from src.db.session import deployment_tx
from src.domain import points_of_interest as poi
from src.domain.export_words import size_words
from src.domain.job_failure import JobFailedError
from src.schemas.curation.library_points import (
    PointsInstall,
    PointsInstallRequest,
    PointsLoaded,
    PointsOffer,
    PointsStatus,
)
from src.services.curation.latest_job import ACTIVE_STATUSES
from src.services.jobs.service import rejection, start_job
from src.services.library import points_load


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_points'
POLL_S: Final = 2.0


def _bytes_in(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.iterdir() if p.is_file())


async def run_points_job(ctx: JobContext) -> dict[str, Any]:
    """``library_points``: download, check and load the data set named by the job's parameters."""
    countries = ctx.params.get('countries') or []
    wanted = poi.version_of(fetch_points.RELEASE, tuple(countries) or None)
    if await points_load.loaded_version() == wanted:
        # a second click that started before the first finished: nothing to download, load or reopen
        return {'version': wanted, 'already_loaded': True}
    argv = ['--release', fetch_points.RELEASE]
    if countries:
        argv += ['--countries', ','.join(countries)]
    with tempfile.TemporaryDirectory(prefix='points-') as scratch:
        out = Path(scratch) / 'data'
        expected: dict[str, int | None] = {'bytes': None}

        def told(length: int | None) -> None:
            expected['bytes'] = length

        fetching = asyncio.get_running_loop().run_in_executor(
            None,
            functools.partial(fetch_points.main, ['--out', str(out), *argv], on_length=told),
        )
        while not fetching.done():
            await asyncio.wait({fetching}, timeout=POLL_S)
            await ctx.progress(_bytes_in(out) if out.is_dir() else 0, expected['bytes'], 'download')
        try:
            await fetching
        except FetchError as exc:
            # nothing was loaded: the old set stays; the sentence is the job's error
            raise JobFailedError('points_download_refused', str(exc)) from exc
        if ctx.cancelled():
            return {'cancelled': True}

        async def report(phase: str, done: int, total: int | None) -> None:
            await ctx.progress(done, total, phase)

        return dict(await points_load.load(out, report))


def _countries(given: list[str] | None) -> tuple[str, ...]:
    codes = tuple(sorted({c.strip().upper() for c in given or [] if c.strip()}))
    bad = [c for c in codes if not poi.COUNTRY_RE.match(c)]
    if bad:
        msg = f'countries: {bad} are not two-letter ISO country codes'
        raise ValueError(msg)
    return codes


def _offer() -> PointsOffer:
    return PointsOffer(
        release=fetch_points.RELEASE,
        download_label=size_words(poi.DOWNLOAD_BYTES),
        loaded_label=size_words(poi.LOADED_BYTES),
        sentence=poi.OFFER.format(
            download=size_words(poi.DOWNLOAD_BYTES), loaded=size_words(poi.LOADED_BYTES)
        ),
    )


def _install(job: repo.InstallJob) -> PointsInstall:
    phase = job.progress.get('stage')
    return PointsInstall(
        job_id=str(job.job_id),
        state=job.status,
        state_label=poi.STATE_LABELS.get(job.status, job.status),
        phase=phase,
        phase_label=poi.PHASE_LABELS.get(phase) if phase else None,
        done=int(job.progress.get('done') or 0),
        total=job.progress.get('total'),
        error=job.error,
    )


async def status(session: AsyncSession) -> PointsStatus:
    """``GET {L}/points``: the offer, what is loaded, the last install and the licence words."""
    async with deployment_tx(
        session, 'points of interest: the shared data set and the install job'
    ):
        version = await repo.loaded_version(session)
        rows = await repo.estimated_rows(session) if version else 0
        last = await repo.last_install(session)
    release = poi.release_of(version) if version else fetch_points.RELEASE
    loaded = None
    if version:
        subset = poi.countries_of(version)
        loaded = PointsLoaded(
            dataset_version=version,
            release=release,
            countries=None if subset is None else list(subset),
            sentence=poi.LOADED.format(
                rows=f'{rows:,}',
                release=release,
                countries=poi.SOME_COUNTRIES.format(countries=', '.join(subset)) if subset else '',
            ),
        )
    return PointsStatus(
        sentence=loaded.sentence if loaded else poi.NOT_LOADED,
        offer=_offer(),
        loaded=loaded,
        install=None if last is None else _install(last),
        licence_sentence=poi.LICENCE_SENTENCE,
        attribution_sentence=poi.attribution(release),
    )


async def start(session: AsyncSession, body: PointsInstallRequest) -> PointsStatus:
    """``POST {L}/points/install``: start the job, deployment-wide (the table is shared by every library); the
    status at once when the release and countries asked for are what is loaded and no install runs.

    Raises:
        ValueError: a country that is not a two-letter code.
        RequestRejectedError: 409 ``job_busy`` with a served sentence while an install runs.
    """
    countries = _countries(body.countries)
    async with deployment_tx(session, 'points of interest: is this version loaded'):
        loaded = await repo.loaded_version(session)
        last = await repo.last_install(session)
    running = last is not None and last.status in ACTIVE_STATUSES
    if loaded == poi.version_of(fetch_points.RELEASE, countries or None) and not running:
        return await status(
            session
        )  # already installed: no download, no reload, no ledger reopened
    try:
        await start_job(
            session, JOB_KIND, None, params={'countries': list(countries)}, requested_by='api'
        )
    except RequestRejectedError as exc:
        if not (isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'):
            raise
        raise rejection(
            409, 'job_busy', poi.INSTALL_BUSY, active_job_id=exc.detail.get('active_job_id')
        ) from None
    return await status(session)
