"""The encoder of the core routes: one deployment choice, read from the model catalogue.

``OP_CORE_ENCODER`` is ``pe`` (the default) or ``mobileclip``. It picks the frame, crop and text
encoders of the core routes (``/embed``, ``/analyze``, ``/search``, core ``/ingest``, core
duplicates). Curation and the gallery stay PE only and never read this module.

Every number of a row (size, width, resize rule, pad) comes from ``examples/embedding/catalog.tsv``
through :func:`load_catalog`; the only things fixed here are which catalogue rows each choice uses
and how a catalogue resize rule is spelled as an engine recipe word.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Literal

from src.clients.opensearch.indexes import CoreIndexSpec
from src.config.crop_encoder import CROP_ENCODERS
from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import space_key
from src.services.embedding_spaces.catalog import load_catalog


if TYPE_CHECKING:
    from src.db.repos.embedding_spaces import NewModelVersion

CoreKey = Literal['pe', 'mobileclip']
Target = Literal['frame', 'crop']

PE_FRAME_KEY = 'pe_core_l14_336'
MOBILECLIP_KEY = 'mobileclip2_s2'
#: The field a core index holds the vector in, by what the vector is of.
CORE_FIELDS: dict[Target, str] = {'frame': 'global_embedding', 'crop': 'embedding'}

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


def core_space(target: Target) -> str:
    """``<space>@core:<field>``: the stamp of the core index that holds vectors of ``target``."""
    enc = core_encoder()
    use = enc.frame if target == 'frame' else enc.crop
    return f'{use.space}@core:{CORE_FIELDS[target]}'


def core_index_spec() -> CoreIndexSpec:
    """What the OpenSearch client needs to make and check the core indexes."""
    enc = core_encoder()
    return CoreIndexSpec(
        encoder=enc.key,
        frame_width=enc.frame.width,
        crop_width=enc.crop.width,
        frame_stamp=core_space('frame'),
        crop_stamp=core_space('crop'),
    )
