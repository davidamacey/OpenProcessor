"""Stub data for the Places of interest section of the library settings: the data set's status, the
install that downloads and loads it, and the refusals, on the routes of `contracts/ts/libraryWire.ts`
(`src/schemas/curation/library_points.py`). Bodies are built from the examples of the generated
wire models, so an override key a model lacks raises. The sentences are the stub's stand-ins for the
server's.

`serve_points(stub)` serves the two routes and returns the `PointsData` a test reads and changes.
After a start, each read of the status moves the install one step along `reads`, and the last step
stays. A test overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# The audit loads this module as `library.points_stub`; its siblings are imported by plain name.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model as model


SENTENCE_NOT_LOADED = (
    'Not downloaded. A photo names its town only. Downloading adds the nearest landmark within '
    '100 meters, such as a park, a museum or a station.'
)
SENTENCE_LOADED = 'Loaded: about 310,000 places of interest, 2026-11-18.0.'
SENTENCE_OFFER = 'Downloads up to 375 MB and uses about 730 MB of database space once loaded.'
SENTENCE_BUSY = (
    'The places of interest are being downloaded already, for this or another library. '
    'Wait until that finishes, then ask again.'
)
SENTENCE_NOT_PUBLISHED = (
    'The places-of-interest file for release 2026-11-18.0 is not published yet, so nothing was '
    'downloaded. The places already loaded are unchanged.'
)
SENTENCE_UNAVAILABLE = 'The places of interest are not available right now.'
LICENCE = 'The names come from Overture Maps places, which carry three permissive licenses.'
CREDIT = 'Places of interest by the Overture Maps Foundation (https://overturemaps.org).'
JOB_ID = '4a6c8e02-1b3d-4f57-9a8c-3d5f7b9d1e78'


def install_step(
    state: str,
    label: str,
    phase: str | None,
    phase_label: str | None,
    done: int,
    total: int | None,
    error: str | None = None,
) -> dict[str, Any]:
    return model(
        'PointsInstall',
        job_id=JOB_ID,
        state=state,
        state_label=label,
        phase=phase,
        phase_label=phase_label,
        done=done,
        total=total,
        error=error,
    )


QUEUED = install_step('queued', 'Waiting', None, None, 0, None)
DOWNLOADING = install_step(
    'running', 'Running', 'download', 'Downloading the file', 140_000_000, 375_000_000
)
LOADING = install_step('running', 'Running', 'load', 'Loading the places', 1_200_000, 4_417_512)
DONE = install_step('completed', 'Done', 'load', 'Loading the places', 4_417_512, 4_417_512)
NOT_PUBLISHED = install_step(
    'failed', 'Failed', 'download', 'Downloading the file', 0, None, SENTENCE_NOT_PUBLISHED
)


@dataclass
class PointsData:
    """What `serve_points` serves and what the section changed."""

    loaded: dict[str, Any] | None = None
    # The install the status shows now, and the steps the next reads walk through after a start.
    install: dict[str, Any] | None = None
    reads: list[dict[str, Any]] = field(
        default_factory=lambda: [QUEUED, DOWNLOADING, LOADING, DONE]
    )
    starts: list[dict[str, Any]] = field(default_factory=list)
    # The refusal the install route answers with, as (status, body); None starts the install.
    refusal: tuple[int, dict[str, Any]] | None = None
    # Reads since the start; one more than the steps held means the last step stays.
    step: int = 0
    started: bool = False
    # The next reads of the status that answer 409 with `SENTENCE_UNAVAILABLE`.
    fail_reads: int = 0

    def status(self) -> dict[str, Any]:
        return model(
            'PointsStatus',
            sentence=self.loaded['sentence'] if self.loaded else SENTENCE_NOT_LOADED,
            offer=model(
                'PointsOffer',
                release='2026-11-18.0',
                download_label='up to 375 MB',
                loaded_label='about 730 MB',
                sentence=SENTENCE_OFFER,
            ),
            loaded=self.loaded,
            install=self.install,
            licence_sentence=LICENCE,
            attribution_sentence=CREDIT,
        )

    def _advance(self) -> None:
        if not self.started:
            return
        self.install = self.reads[min(self.step, len(self.reads) - 1)]
        self.step += 1
        if self.install['state'] == 'completed':
            self.loaded = model(
                'PointsLoaded',
                dataset_version='overture-2026-11-18.0',
                release='2026-11-18.0',
                countries=None,
                sentence=SENTENCE_LOADED,
            )


def serve_points(stub: Any, *, loaded: bool = False) -> PointsData:
    data = PointsData()
    if loaded:
        data.loaded = model(
            'PointsLoaded',
            dataset_version='overture-2026-11-18.0',
            release='2026-11-18.0',
            countries=None,
            sentence=SENTENCE_LOADED,
        )

    def read(_request: Any, _match: Any) -> Any:
        if data.fail_reads > 0:
            data.fail_reads -= 1
            return 409, {'detail': SENTENCE_UNAVAILABLE}
        data._advance()
        return data.status()

    def start(request: Any, _match: Any) -> Any:
        data.starts.append(request.post_data_json)
        if data.refusal is not None:
            return data.refusal
        data.started = True
        data.step = 0
        data.install = data.reads[0]
        data.step = 1
        return 202, data.status()

    stub.on('GET', r'/library/points$', read)
    stub.on('POST', r'/library/points/install$', start)
    return data
