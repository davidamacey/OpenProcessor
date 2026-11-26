"""The encoder of the library side: one deployment choice, read from the model catalogue.

``OP_CORE_ENCODER`` is ``pe`` (the default) or ``mobileclip``. It picks the frame, crop and text
encoders of the core routes (``/embed``, ``/analyze``, ``/search``, core ``/ingest``, core
duplicates) and of every library project (``kind: "library"``). Workspaces (curation projects) stay
PE only and never read this module.

Every number of a row (size, width, resize rule, pad) comes from ``examples/embedding/catalog.tsv``
through :func:`load_catalog`; the only things fixed here are which catalogue rows each choice uses
and how a catalogue resize rule is spelled as an engine recipe word.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Literal

from src.config.crop_encoder import CROP_ENCODERS
from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError, space_key
from src.services.embedding_spaces.catalog import load_catalog


if TYPE_CHECKING:
    from src.db.repos.embedding_spaces import NewModelVersion

CoreKey = Literal['pe', 'mobileclip']
Target = Literal['frame', 'crop']

PE_FRAME_KEY = 'pe_core_l14_336'
MOBILECLIP_KEY = 'mobileclip2_s2'
#: The field a core index holds the vector in, by what the vector is of.

#: (catalogue resize, catalogue interpolation) -> the engine recipe word, per target. Nothing else
#: is an engine recipe: a catalogue row with another pair is refused, never guessed.
_RECIPES: dict[Target, dict[tuple[str, str], str]] = {
    'frame': {
        ('short_edge_center_crop', 'pil_bilinear'): 'whole_frame',
        ('short_edge_center_crop', 'bilinear'): 'whole_frame_bilinear',
    },
    'crop': {
        ('letterbox', 'pil_bilinear'): 'letterbox',
        ('short_edge_center_crop', 'bilinear'): 'center_crop_bilinear',
    },
}


class CoreEncoderError(RuntimeError):
    """The catalogue cannot give the core encoder a row, or a row names a rule the engine lacks."""


@dataclass(frozen=True)
class EncoderUse:
    """One encoder as a plan uses it."""

    model: str  # Triton model name, from the existing setting
    size: int  # side of the square
    recipe: str  # a FRAME_RECIPES or CROP_RECIPES word
    fill: int  # letterbox pad (crops), 0 otherwise
    width: int  # vector width (catalogue native_dim)
    space: str  # space_key(model_key, version), e.g. pe_core_l14_336_v1


@dataclass(frozen=True)
class CoreEncoder:
    """The three encoders of the core routes for the chosen family."""

    key: CoreKey
    frame: EncoderUse
    crop: EncoderUse
    text_model: str


def engine_recipe(resize: str, interpolation: str, target: Target) -> str:
    """The engine recipe word of a catalogue (resize, interpolation) pair for a frame or a crop.

    Raises:
        CoreEncoderError: the pair is no recipe the engine has for that target.
    """
    try:
        return _RECIPES[target][(resize, interpolation)]
    except KeyError:
        msg = (
            f'no engine recipe for a {target} cut with resize={resize!r} and '
            f'interpolation={interpolation!r}'
        )
        raise CoreEncoderError(msg) from None


@cache
def _catalog() -> tuple[NewModelVersion, ...]:
    return tuple(load_catalog())


def _row(model_key: str, version: int | None = None) -> NewModelVersion:
    """The catalogue row of a version, or the highest ``available`` version of the model."""
    rows = [r for r in _catalog() if r.model_key == model_key and r.status == 'available']
    if version is not None:
        rows = [r for r in rows if r.version == version]
    if not rows:
        which = f' version {version}' if version is not None else ''
        msg = f'the embedding catalogue has no available row for {model_key}{which}'
        raise CoreEncoderError(msg)
    return max(rows, key=lambda r: r.version)


def _use(row: NewModelVersion, model: str, target: Target) -> EncoderUse:
    image = row.input_spec['image']
    return EncoderUse(
        model=model,
        size=int(image['size'][0]),
        recipe=engine_recipe(image['resize'], image['interpolation'], target),
        fill=int(image['fill']) if target == 'crop' else 0,
        width=row.native_dim,
        space=space_key(row.model_key, row.version),
    )


#: What a person is told the library's encoder is called.
ENCODER_LABELS: dict[str, str] = {'pe': 'PE-Core L/14-336', 'mobileclip': 'MobileCLIP2-S2'}


def use_of_version(model_key: str, version: int, target: Target) -> EncoderUse:
    """The engine use of the catalogue row ``model_key`` ``version`` for a ``target`` (a frame or a
    crop cut): its Triton model, input size, recipe, pad, width and space key.

    Raises:
        CoreEncoderError: the catalogue has no available row of that version, the row has no image
            model, or its resize rule is no engine recipe.
    """
    row = _row(model_key, version)
    if row.triton_image_model is None:
        msg = f'the embedding catalogue row {model_key} v{version} has no image model'
        raise CoreEncoderError(msg)
    return _use(row, row.triton_image_model, target)


def encoder_name_of_space(space: str) -> str:
    """``pe`` or ``mobileclip`` for a core frame space key of one of the two families, else the key."""
    for model_key, name in ((PE_FRAME_KEY, 'pe'), (MOBILECLIP_KEY, 'mobileclip')):
        if space.startswith(f'{model_key}_v'):
            return name
    return space


def require_frame_space(stored_space: str) -> None:
    """Refuse a query of the served core encoder against the stored frame space ``stored_space``.

    The stored space follows the encoder the ``db-migrate`` step ran with; the query vector is made
    by the encoder this process was started with. When they differ (a half-finished switch) the
    vectors are of another width or another space, so a search is refused up front with 409
    ``encoder_mismatch`` naming both, not answered with a 500 or a ranking that means nothing.

    Raises:
        EmbeddingSpaceError: the stored space is not the served encoder's frame space.
    """
    served = core_encoder()
    if stored_space == served.frame.space:
        return
    msg = (
        f"the core library's frame vectors are of the {encoder_name_of_space(stored_space)} "
        f'encoder ({stored_space}), but this API serves OP_CORE_ENCODER={served.key} '
        f'({served.frame.space}): a query of one cannot be compared with vectors of the other. '
        'Finish the switch: run the db-migrate step, then recreate api-py, jobs-worker and '
        'periodic-worker with the same OP_CORE_ENCODER'
    )
    raise EmbeddingSpaceError('encoder_mismatch', msg, status=409)


def core_encoder() -> CoreEncoder:
    """The encoders of the core routes for the deployment's ``OP_CORE_ENCODER``."""
    models = TritonModelConfig
    if models.CORE_ENCODER == 'pe':
        crop_key, crop_version = CROP_ENCODERS[models.PE_CROP_SIZE]
        return CoreEncoder(
            key='pe',
            frame=_use(_row(PE_FRAME_KEY), models.PE_IMAGE_MODEL, 'frame'),
            crop=_use(_row(crop_key, crop_version), models.PE_CROP_MODEL, 'crop'),
            text_model=models.PE_TEXT_MODEL,
        )
    row = _row(MOBILECLIP_KEY)
    return CoreEncoder(
        key='mobileclip',
        frame=_use(row, models.CLIP_IMAGE_MODEL, 'frame'),
        crop=_use(row, models.CLIP_IMAGE_MODEL, 'crop'),
        text_model=models.CLIP_TEXT_MODEL,
    )
