"""Model sets: which models load together, what each is for and which stages need it.

The ``library_ingest`` set is loaded together, so one photo is processed in one pass; every other model loads for the
work that needs it (``src/services/models/residency.py``) and is evicted, least recently used first, when another
task needs the room. A model the table does not list is a detector a person uploaded or promoted: it loads and is
evicted like any other.

The table names the models the installer's groups install (``scripts/lib/model_groups.sh``); a test keeps the two
equal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.config.faces import (
    FRAME_ENGINE_FACE_BLENDSHAPES,
    FRAME_ENGINE_FACE_DETECTOR,
    FRAME_ENGINE_FACE_LANDMARKER,
    FRAME_ENGINE_FACE_RECOGNISER,
)
from src.config.footprint import SMALL_MIN_FREE_MIB
from src.config.plate_text import PLATE_DETECTOR_MODEL, PLATE_READER_MODEL
from src.config.settings import DEFAULT_DETECTOR_MODEL, PREVIOUS_DETECTOR_MODEL, ServedModels
from src.config.video_engine import video_object_model
from src.domain.processing_choice import STAGE_REQUIRES, STAGE_REQUIRES_ANY


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from src.domain.processing_choice import ProcessingStage


ModelSet = Literal['library_ingest', 'box_vectors', 'plates', 'poses', 'other_family', 'detectors']
ModelKind = Literal['built_in', 'add_on', 'uploaded']
EncoderFamily = Literal['pe', 'mobileclip']

_TEXT_TOWERS: Final[dict[EncoderFamily, str]] = {
    'pe': ServedModels.PE_TEXT_MODEL,
    'mobileclip': ServedModels.CLIP_TEXT_MODEL,
}
FACE_MODELS: Final = frozenset(
    {
        FRAME_ENGINE_FACE_DETECTOR,
        FRAME_ENGINE_FACE_RECOGNISER,
        FRAME_ENGINE_FACE_LANDMARKER,
        FRAME_ENGINE_FACE_BLENDSHAPES,
    }
)

#: The sets a stage never names: the other embedding family is chosen by a library or space, a detector by a profile.
_CHOSEN_BY_NAME: Final[frozenset[ModelSet]] = frozenset({'other_family', 'detectors'})


@dataclass(frozen=True)
class ModelEntry:
    """One model of the repository. ``optional`` marks a model its stages run without."""

    name: str
    model_set: ModelSet
    purpose: str
    stages: tuple[ProcessingStage, ...] = ()
    kind: ModelKind = 'built_in'
    optional: bool = False


def _encoders(active: EncoderFamily) -> tuple[ModelEntry, ...]:
    """The encoders of both families; only the active one's image encoder and text tower are in the ingest set.
    MobileCLIP has one image model for the whole photo and for a box; PE has a second, smaller one for a box."""
    pe_active = active == 'pe'
    pe_set: ModelSet = 'library_ingest' if pe_active else 'other_family'
    crop_set: ModelSet = 'box_vectors' if pe_active else 'other_family'
    clip_set: ModelSet = 'other_family' if pe_active else 'library_ingest'
    return (
        ModelEntry(
            ServedModels.PE_IMAGE_MODEL,
            pe_set,
            'PE-Core vectors of whole photos, for search by meaning and near duplicates.',
            ('embed_frame',),
        ),
        ModelEntry(
            ServedModels.PE_TEXT_MODEL,
            pe_set,
            'PE-Core vectors of the words of a search by meaning.',
        ),
        ModelEntry(
            ServedModels.PE_CROP_MODEL,
            crop_set,
            'PE-Core vectors of object boxes, for clusters and the assist loop.',
            ('embed_crops',),
        ),
        ModelEntry(
            ServedModels.CLIP_IMAGE_MODEL,
            clip_set,
            'MobileCLIP2-S2 vectors of whole photos and of object boxes.',
            ('embed_frame', 'embed_crops'),
        ),
        ModelEntry(
            ServedModels.CLIP_TEXT_MODEL,
            clip_set,
            'MobileCLIP2-S2 vectors of the words of a search by meaning.',
        ),
    )


def catalogue(encoder: EncoderFamily) -> tuple[ModelEntry, ...]:
    """Every model of the repository when ``encoder`` is the active family, the ingest set first in the order an
    engine loads it."""
    encoders = _encoders(encoder)
    return (
        ModelEntry(
            DEFAULT_DETECTOR_MODEL, 'library_ingest', 'Finds the objects in a photo.', ('detect',)
        ),
        ModelEntry(
            FRAME_ENGINE_FACE_DETECTOR,
            'library_ingest',
            'Finds the faces in a photo.',
            ('faces', 'face_traits'),
        ),
        ModelEntry(
            FRAME_ENGINE_FACE_RECOGNISER,
            'library_ingest',
            'Makes the vector that groups the faces of one person.',
            ('faces',),
        ),
        ModelEntry(
            FRAME_ENGINE_FACE_LANDMARKER,
            'library_ingest',
            'Places the points of a face, for the eyes-closed and smile scores.',
            ('expressions', 'face_traits'),
        ),
        ModelEntry(
            FRAME_ENGINE_FACE_BLENDSHAPES,
            'library_ingest',
            'Scores closed eyes and smiles from the points of a face.',
            ('expressions', 'face_traits'),
        ),
        ModelEntry(
            ServedModels.OCR_DET_MODEL,
            'library_ingest',
            'Finds the lines of text in a photo.',
            ('ocr', 'plates'),
        ),
        ModelEntry(
            ServedModels.OCR_REC_MODEL,
            'library_ingest',
            'Reads the lines of text.',
            ('ocr', 'plates'),
        ),
        *(e for e in encoders if e.model_set == 'library_ingest'),
        *(e for e in encoders if e.model_set != 'library_ingest'),
        ModelEntry(
            PLATE_DETECTOR_MODEL,
            'plates',
            'Finds license plates; you supply this model.',
            ('plates',),
            kind='add_on',
        ),
        ModelEntry(
            PLATE_READER_MODEL,
            'plates',
            'Reads a license plate beside the text models.',
            ('plates',),
            kind='add_on',
            optional=True,
        ),
        ModelEntry(ServedModels.POSE_MODEL, 'poses', 'Finds the body points of people.', ('pose',)),
        ModelEntry(
            PREVIOUS_DETECTOR_MODEL,
            'detectors',
            'The earlier default detector, for a profile that names it.',
            ('detect',),
        ),
    )


def entry_of(name: str, *, encoder: EncoderFamily) -> ModelEntry:
    """The table's row of ``name``; a name it does not list is a detector a person added."""
    for entry in catalogue(encoder):
        if entry.name == name:
            return entry
    return ModelEntry(
        name, 'detectors', 'An object detector you added.', ('detect',), kind='uploaded'
    )


def start_list(*, encoder: EncoderFamily, faces: bool, free_mib: int) -> tuple[str, ...]:
    """The models an engine loads at start on a card with ``free_mib`` MiB free: the library ingest set (without the
    face models when faces are off), or the active text tower alone on a smaller card, so a search by words answers at
    once. Twin of ``model_start_list`` (scripts/lib/model_groups.sh)."""
    if free_mib < SMALL_MIN_FREE_MIB:
        return (_TEXT_TOWERS[encoder],)
    return tuple(
        e.name
        for e in catalogue(encoder)
        if e.model_set == 'library_ingest' and (faces or e.name not in FACE_MODELS)
    )


def put_back_list(start: Sequence[str], *, encoder: EncoderFamily) -> tuple[str, ...]:
    """The models to load again after they were all taken off the card, in order: the ones an ingest calls first (the
    box encoder too, which the start list leaves to its first use), then the rest of ``start`` (the text tower). The
    engine loads one model at a time, so a waiting ingest pays for every model that goes before its own."""
    ingest = tuple(
        e.name
        for e in catalogue(encoder)
        if e.stages and (e.name in start or e.model_set == 'box_vectors')
    )
    return tuple(dict.fromkeys((*ingest, *start)))


def models_of(stages: Collection[ProcessingStage], *, encoder: EncoderFamily) -> tuple[str, ...]:
    """The models a run of ``stages`` calls. A detector that a profile names and the models of the other family
    are not here: the plan that names them loads them."""
    wanted = set(stages)
    return tuple(
        e.name
        for e in catalogue(encoder)
        if e.model_set not in _CHOSEN_BY_NAME and wanted & set(e.stages)
    )


def stages_off(
    turned_off: Collection[str], *, encoder: EncoderFamily
) -> frozenset[ProcessingStage]:
    """The stages the switched-off models of ``turned_off`` take away. The detect stage's model is named by the
    deployment or a profile and the one in use cannot be switched off, so the default detectors (photos and videos)
    never take it."""
    in_use = {DEFAULT_DETECTOR_MODEL, video_object_model()}
    return stages_without(set(turned_off) - in_use, encoder=encoder)


def stages_without(
    models_off: Collection[str], *, encoder: EncoderFamily
) -> frozenset[ProcessingStage]:
    """The stages that cannot run when ``models_off`` are off, with the stages that need one of them."""
    blocked: set[ProcessingStage] = {
        stage
        for e in catalogue(encoder)
        if e.name in models_off and not e.optional and e.model_set not in _CHOSEN_BY_NAME
        for stage in e.stages
    }
    while True:
        more = {s for s, needs in STAGE_REQUIRES.items() if blocked & set(needs)}
        more |= {s for s, any_of in STAGE_REQUIRES_ANY.items() if set(any_of) <= blocked}
        if more <= blocked:
            return frozenset(blocked)
        blocked |= more
