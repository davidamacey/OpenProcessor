"""Names and vocabulary of the embedding registry (pure: no I/O, no database).

An encoder build is a *model version*; one vector table of one project written by one model
version for one target at one dimension is a *space*. The registry stores the table's name
(``vector_table``, built by ``src.db.vector_ddl``); readers take it from a resolved space and never
compute it (embeddings plan 5.1, 5.3; storage plan 15a section 6).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from src.domain import vector_index


MODEL_KEY_RE = re.compile(r'^[a-z][a-z0-9_]{1,39}$')
SPACE_KEY_RE = re.compile(r'^[a-z][a-z0-9_]{2,47}$')
MAX_LIVE_SPACES_PER_TARGET = 3

# Field names of the 0.6.0 search documents: scripts that still seed or read them name them here.
LEGACY_ITEM_VECTOR_FIELD = 'pe_embedding'
LEGACY_BOX_NESTED_PATH = 'region_box_embeddings'


class Target(StrEnum):
    ITEM = 'item'
    BOX = 'box'
    FRAME = 'frame'
    ITEM_TEXT = 'item_text'
    FACE = 'face'
    VIDEO_FRAME = 'video_frame'
    VIDEO_TRACK = 'video_track'


#: The targets a video's analysis fills and no build reads back from the record: the sampled frame is not kept
#: and a track's vector cannot be made again from a stored still, so a re-index finds no subject for them and a
#: re-analysis of the videos writes them (the video-frame vectors and the track vectors of plan 14 section 4.8).
ANALYSIS_TARGETS = frozenset({Target.VIDEO_FRAME, Target.VIDEO_TRACK})


class Role(StrEnum):
    PRIMARY = 'primary'
    OPTIONAL = 'optional'
    CANDIDATE = 'candidate'


class Status(StrEnum):
    PENDING = 'pending'
    BUILDING = 'building'
    READY = 'ready'
    RETIRING = 'retiring'
    RETIRED = 'retired'
    FAILED = 'failed'


#: A space counts against the per-target limit until it is retired or failed.
LIVE_STATUSES = (Status.PENDING, Status.BUILDING, Status.READY, Status.RETIRING)

#: Allowed status moves (embeddings plan 5.5); anything else is refused.
TRANSITIONS: dict[Status, frozenset[Status]] = {
    Status.PENDING: frozenset({Status.BUILDING, Status.FAILED, Status.RETIRED}),
    Status.BUILDING: frozenset({Status.READY, Status.FAILED, Status.RETIRING}),
    Status.READY: frozenset({Status.RETIRING}),
    Status.RETIRING: frozenset({Status.RETIRED}),
    Status.FAILED: frozenset({Status.BUILDING, Status.RETIRED}),
    # Only ``spaces.revive_space`` takes this move: a retired space is built again from nothing
    # (same row, same key), never reused. The generic build refuses a retired space.
    Status.RETIRED: frozenset({Status.PENDING}),
}


class VectorIndexSpec(BaseModel):
    """The approximate index of one vector table, stored in ``embedding_spaces.vector_index``.

    A VectorChord ``vchordrq`` index on the ``halfvec`` column with ``halfvec_cosine_ops`` (the
    ``<=>`` every search orders by). The options are the ones the vchord docs recommend for cosine
    embeddings (``residual_quantization``, ``spherical_centroids``: "improve both recall and speed",
    https://vchord.pgsty.com/docs/vchord/usage/indexing/) and Immich's ``rerank_in_table`` (the index
    keeps only the quantized codes and reranks from the table: 0.204 GB against 5.44 GB at 957k
    vectors with the same recall, docs/research/vector_index_vectorchord.md section 3). ``lists`` and
    ``sampling_factor`` are the ones the index was last built with (:meth:`sized`,
    :mod:`src.domain.vector_index`); a build passes only these validated fields into the options text."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    method: Literal['vchordrq'] = 'vchordrq'
    operator_class: Literal['halfvec_cosine_ops'] = 'halfvec_cosine_ops'
    lists: int = Field(default=1, ge=1, le=vector_index.MAX_LISTS)
    sampling_factor: int = Field(default=vector_index.MAX_SAMPLING_FACTOR, ge=1, le=1024)
    residual_quantization: bool = True
    rerank_in_table: bool = True
    spherical_centroids: bool = True
    build_threads: int = Field(default=8, ge=1, le=255)

    def sized(self, *, rows: int, dim: int) -> VectorIndexSpec:
        """This spec with the lists and the samples per list for a table of ``rows`` vectors."""
        lists = vector_index.target_lists(rows)
        return self.model_copy(
            update={'lists': lists, 'sampling_factor': vector_index.sampling_factor(lists, dim)}
        )


def space_key(
    model_key: str, version: int, dim: int | None = None, native_dim: int | None = None
) -> str:
    """``<model_key>_v<version>``, plus ``_d<dim>`` when ``dim`` is a Matryoshka cut."""
    key = f'{model_key}_v{version}'
    if dim is not None and native_dim is not None and dim != native_dim:
        key = f'{key}_d{dim}'
    if not SPACE_KEY_RE.match(key):
        msg = f'not a valid space key: {key!r}'
        raise ValueError(msg)
    return key


def input_spec_sha256(input_spec: dict[str, Any]) -> str:
    """Digest of the canonical JSON of an encoder input spec (also the ``preprocess_id``)."""
    canonical = json.dumps(input_spec, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


class EncoderBuild(NamedTuple):
    """One build of an image encoder: its Triton model and the side of the square it takes.

    The same weights built at two input sizes are two builds whose vectors cannot be compared, so
    the pair is what a space is registered for and what a deployment serves."""

    model: str
    size: int | None

    def label(self) -> str:
        side = 'an unknown input size' if self.size is None else f'a {self.size}x{self.size} input'
        return f'{self.model!r} at {side}'


def image_input_size(input_spec: dict[str, Any]) -> int | None:
    """The side of the square image input of an encoder ``input_spec`` (``None`` when it has no
    image input or its size is not a fixed square)."""
    size = (input_spec.get('image') or {}).get('size')
    if (
        isinstance(size, list | tuple)
        and len(size) == 2
        and all(isinstance(d, int) and not isinstance(d, bool) for d in size)
        and size[0] == size[1]
    ):
        return int(size[0])
    return None


@dataclass(frozen=True)
class ResolvedSpace:
    """What a reader needs to query or write one space; every name comes from the registry."""

    space_key: str
    target: Target
    vector_field: str
    dim: int
    model_key: str
    model_version: int
    triton_image_model: str | None
    triton_text_model: str | None
    vector_table: str
    #: Side of the square image input the version's ``input_spec`` declares (``None``: no image
    #: input, or not a fixed square).
    input_size: int | None

    @property
    def encoder_build(self) -> EncoderBuild | None:
        """The image encoder build this space's vectors come from (``None``: no image model)."""
        if self.triton_image_model is None:
            return None
        return EncoderBuild(self.triton_image_model, self.input_size)


class EmbeddingSpaceError(Exception):
    """A registry rule refused the operation; ``code`` is the stable wire code, ``status`` the HTTP one.

    ``retry_after`` (seconds) is set when asking again is the remedy (a model still loading): the
    route answers it as ``Retry-After``.
    """

    def __init__(
        self, code: str, detail: str, *, status: int = 409, retry_after: int | None = None
    ) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status = status
        self.retry_after = retry_after


def encoder_mismatch_message(
    *,
    project: str,
    space_key: str,
    target: Target,
    space_build: EncoderBuild | None,
    served_build: EncoderBuild,
    remedy: str | None = None,
) -> str | None:
    """Why a vector of ``served_build`` does not belong in the space registered for
    ``space_build`` (``None`` when it does): names the project, the space and both builds (model
    and input size), and the remedy. By default nothing is migrated between builds, so the photos
    are re-ingested into a new project; a caller whose project can be re-embedded passes its own
    ``remedy`` sentence."""
    if space_build == served_build:
        return None
    registered = 'no image model' if space_build is None else space_build.label()
    tail = (
        'they are not comparable and nothing is migrated: re-ingest the photos into a new project'
        if remedy is None
        else f'they are not comparable: {remedy}'
    )
    return (
        f'project {project}: the {target.value} space {space_key} holds vectors of '
        f'{registered}, but this encoder makes {target.value} vectors with '
        f'{served_build.label()}; {tail}'
    )


def require_encoder(
    *,
    project: str,
    space_key: str,
    target: Target,
    space_build: EncoderBuild | None,
    served_build: EncoderBuild,
    status: int = 409,
    code: str = 'embedding_model_unavailable',
    retry_after: int | None = None,
    remedy: str | None = None,
) -> None:
    """Refuse a vector of ``served_build`` for a space registered for ``space_build``.

    The one check every writer, the re-index job and search by picture make before they put a
    vector of the encoder they hold next to the vectors of a space; the project record serves the
    same finding (:func:`encoder_mismatch_message`).
    """
    msg = encoder_mismatch_message(
        project=project,
        space_key=space_key,
        target=target,
        space_build=space_build,
        served_build=served_build,
        remedy=remedy,
    )
    if msg is not None:
        raise EmbeddingSpaceError(code, msg, status=status, retry_after=retry_after)


class EmbeddingSpaceMismatch(Exception):  # noqa: N818 - names the broken invariant, like the plan
    """A query vector of one space was aimed at another space's field.

    A programming error, not a user error (the readers derive both from the same registry
    lookup), so it is raised bare and answers 500."""


def require_query_space(space: ResolvedSpace, vector_space_key: str) -> None:
    """Refuse a kNN query whose vector was made in another space than the one it searches."""
    if vector_space_key != space.space_key:
        msg = f'a vector of space {vector_space_key!r} cannot query space {space.space_key!r}'
        raise EmbeddingSpaceMismatch(msg)
