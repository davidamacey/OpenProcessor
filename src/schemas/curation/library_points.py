"""Wire models of the places-of-interest download: what is offered, what is loaded, how the install runs.

``GET {L}/points`` serves one answer: the sentence for the state, the offer (release and sizes in decimal
words), the loaded set, the last install job with its served progress, and the licence and attribution
sentences. ``POST {L}/points/install`` starts the download and load as a job (kind ``library_points``). Every
word is served; the frontend holds none.
"""

from __future__ import annotations

from pydantic import Field

from src.schemas.curation.library_organise import (
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)


class PointsOffer(LibraryResponse):
    model_config = example(
        release='2026-11-18.0',
        download_label='about 150 MB',
        loaded_label='about 730 MB',
        sentence='Downloads about 150 MB and uses about 730 MB of database space once loaded.',
    )

    release: str
    download_label: str
    loaded_label: str
    sentence: str


class PointsLoaded(LibraryResponse):
    model_config = example(
        dataset_version='overture-2026-11-18.0:AT,FR',
        release='2026-11-18.0',
        countries=['AT', 'FR'],
        sentence='Loaded: about 310,000 places of interest, 2026-11-18.0 for AT, FR.',
    )

    dataset_version: str
    release: str
    countries: list[str] | None = Field(description='The country subset; null for the whole world.')
    sentence: str


class PointsInstall(LibraryResponse):
    model_config = example(
        job_id='4a6c8e02-1b3d-4f57-9a8c-3d5f7b9d1e78',
        state='running',
        state_label='Running',
        phase='load',
        phase_label='Loading the places',
        done=1_200_000,
        total=4_417_512,
        error=None,
    )

    job_id: str = Field(description='The job, also readable at `GET /jobs/{job_id}`.')
    state: str
    state_label: str
    phase: str | None = Field(
        description='download, verify, load or place; null before the first report.'
    )
    phase_label: str | None
    done: int
    total: int | None
    error: str | None


class PointsStatus(LibraryResponse):
    model_config = example(
        sentence='Not downloaded. A photo names its town only.',
        offer=sample(PointsOffer),
        loaded=None,
        install=None,
        licence_sentence='The names come from Overture Maps places, which carry three permissive licences.',
        attribution_sentence='Places of interest by the Overture Maps Foundation (https://overturemaps.org).',
    )

    sentence: str
    offer: PointsOffer
    loaded: PointsLoaded | None
    install: PointsInstall | None
    licence_sentence: str
    attribution_sentence: str


class PointsInstallRequest(LibraryWire):
    model_config = example(countries=['AT', 'FR'])

    countries: list[str] | None = Field(
        default=None,
        max_length=300,
        description='Two-letter ISO country codes to keep; omitted: the whole world.',
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
