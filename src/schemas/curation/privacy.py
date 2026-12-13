"""Wire models of the privacy settings: ``GET`` and ``PUT {P}/privacy`` (plan 15 section 4.2).

One row per project holds the plate mode and its retention (the plate switch and what the plate feature keeps) and the
display action of faces and plates on each surface: what a person sees in the app, what a share shows and what an
export writes. Every action starts at ``show``. A library also reports its ``faces_enabled`` setting, read only here:
it is changed with ``PATCH {L}/settings`` (each row keeps its own revision). Copy text, the text read from the whole
photo, is governed by none of these (plan 15b).

``PUT`` replaces the whole row and names all six actions, so a write can never reset one by leaving it out.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from src.domain.privacy_display import Action
from src.schemas.curation.library_organise import collect_wire_models
from src.schemas.curation.library_plate_text import MODES_OFFERED, PlateTextMode
from src.schemas.curation.wire_base import LibraryResponse, LibraryWire, example, examples


MAX_RETENTION_DAYS = 36_500
JOB_ID = '0f7d3c9a-1b2e-4d5f-8a6b-7c8d9e0f1a2b'


class SurfaceActions(LibraryWire):
    """What one subject (faces or plates) looks like on each surface."""

    model_config = example(in_app='show', shares='blur', exports='hide')

    in_app: Action = Field(
        description="The person's own screens: grid, viewer, video player, posters. `blur` and `hide` are drawn at "
        'display time from boxes the server sends; the stored picture is untouched.'
    )
    shares: Action = Field(
        description='What a share recipient receives while `outbound_covers` is true: pictures and video are made on '
        'the server with the blur or cover burned in, and a share item waits as a placeholder until its copy is '
        'ready. Stored but not applied while `outbound_covers` is false.'
    )
    exports: Action = Field(
        description='Files that leave the app (a library zip, a print export) while `outbound_covers` is true: made '
        'with the blur or cover burned in. Stored but not applied while it is false. Workspace dataset exports are '
        'training data and are never changed.'
    )


class PrivacySettings(LibraryResponse):
    """``GET`` and ``PUT {P}/privacy``: the project's plate switch and display actions."""

    model_config = examples(
        {
            'plate_mode': 'raw',
            'ceiling': 'raw',
            'effective_mode': 'raw',
            'modes_offered': ['off', 'raw'],
            'raw_retention_days': 90,
            'faces': {'in_app': 'show', 'shares': 'blur', 'exports': 'blur'},
            'plates': {'in_app': 'show', 'shares': 'hide', 'exports': 'hide'},
            'faces_enabled': True,
            'outbound_covers': False,
            'revision': 3,
            'purge_job_id': None,
        },
        {
            'plate_mode': 'raw',
            'ceiling': 'off',
            'effective_mode': 'off',
            'modes_offered': ['off', 'raw'],
            'raw_retention_days': None,
            'faces': {'in_app': 'show', 'shares': 'show', 'exports': 'show'},
            'plates': {'in_app': 'show', 'shares': 'show', 'exports': 'show'},
            'faces_enabled': None,
            'outbound_covers': True,
            'revision': 1,
            'purge_job_id': JOB_ID,
        },
    )

    plate_mode: PlateTextMode = Field(
        description='What the project asked for; `raw` while the project has no row (plates are read by default). '
        '`off` stops reading plates in new photos and videos and turns the plate feature off; the plate text '
        'already stored is removed by a purge.'
    )
    ceiling: PlateTextMode = Field(
        description='The deployment ceiling (`OP_PLATE_TEXT_MAX_MODE`); no project goes above it.'
    )
    effective_mode: PlateTextMode = Field(
        description='The lower of `plate_mode` and `ceiling`: no plate is read, stored, shown or searched as a '
        'plate while it is `off`. Text read from the whole photo is not plate text and is not affected.'
    )
    modes_offered: list[PlateTextMode] = Field(
        description='The modes this build offers, for the mode picker.'
    )
    raw_retention_days: int | None = Field(
        description='Days a stored plate reading is kept in `raw` mode; null keeps it until a purge.'
    )
    faces: SurfaceActions = Field(description='The display actions of faces.')
    plates: SurfaceActions = Field(description='The display actions of plates.')
    faces_enabled: bool | None = Field(
        description="A library's own face switch, read only here (`PATCH {L}/settings` changes it); null for a "
        'workspace.'
    )
    outbound_covers: bool = Field(
        description='Whether this build covers faces and plates in what leaves the account (a share, a zip, a print '
        'export). While false the `shares` and `exports` actions are stored but have no effect and a screen does not '
        'offer them; what `in_app` shows is not affected.'
    )
    revision: int = Field(
        description='Send it back as `expected_revision`; 0 while the project has no row.'
    )
    purge_job_id: str | None = Field(
        default=None,
        description='Set only by the `PUT` that turns a library to `off`: the `plate_text_purge` job it started '
        '(`GET .../jobs/{job_id}` reports its counts). Null otherwise, also when the job could not start at once '
        '(another text job was running): the periodic check starts it.',
    )

    @model_validator(mode='after')
    def _effective_is_the_lower(self) -> Self:
        lower = min(self.plate_mode, self.ceiling, key=MODES_OFFERED.index)
        if self.effective_mode != lower:
            raise ValueError('effective_mode is the lower of plate_mode and ceiling')
        return self


class PrivacyUpdate(LibraryWire):
    """``PUT {P}/privacy``: the whole row. The first call of a project (`expected_revision` 0) creates it."""

    model_config = example(
        plate_mode='raw',
        raw_retention_days=90,
        faces={'in_app': 'show', 'shares': 'blur', 'exports': 'blur'},
        plates={'in_app': 'show', 'shares': 'hide', 'exports': 'hide'},
        expected_revision=3,
    )

    plate_mode: PlateTextMode
    raw_retention_days: int | None = Field(
        default=None,
        ge=1,
        le=MAX_RETENTION_DAYS,
        description='Days a stored plate reading is kept; null keeps it until a purge.',
    )
    faces: SurfaceActions
    plates: SurfaceActions
    expected_revision: int = Field(
        ge=0, description='The `revision` last read; a stale one answers 409 `revision_conflict`.'
    )


class PrivacyErrorDetail(LibraryResponse):
    """The ``detail`` of the privacy route's refusals: 409 and 422."""

    model_config = example(
        error='plate_text_mode_above_ceiling',
        message='The deployment ceiling is off; the mode cannot be raw.',
    )

    error: Literal['revision_conflict', 'plate_text_mode_above_ceiling', 'plate_text_unavailable']
    message: str


WIRE_MODELS = collect_wire_models(__name__, globals())
