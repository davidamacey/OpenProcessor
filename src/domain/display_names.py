"""The words a person reads for an id: a class, a model, an encoder, a pack, an endpoint.

An id (`dining_table`, `yolov11_small_trt_end2end`, `local-vlm`) is what a record is stored and
copied by; what the screens show is its display name, served next to it. A record that carries a
name of its own (an open-vocabulary set's display name, a model in :data:`MODEL_NAMES`) serves
that; any other id is spelt out by :func:`humanize_id`.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from src.config.faces import (
    FACE_SPACE_ENCODER,
    FRAME_ENGINE_FACE_DETECTOR,
    FRAME_ENGINE_FACE_RECOGNISER,
)
from src.config.settings import TritonModelConfig


if TYPE_CHECKING:
    from collections.abc import Sequence


_ACRONYMS = frozenset({'vlm', 'ocr', 'id', 'nms', 'iou', 'tv', 'gpu', 'cpu', 'api', 'url', 'gpx'})
_SEPARATORS = re.compile(r'[_\-.\s]+')

#: The shipped Triton models, by id. A model the settings name is keyed by the settings' name, so a
#: renamed engine keeps its words.
MODEL_NAMES: dict[str, str] = {
    'yolov11_small_trt_end2end': 'YOLO11 small',
    'yolov11_small_end2end': 'YOLO11 small (ONNX)',
    'yolo26_small_trt': 'YOLO26 small',
    TritonModelConfig.POSE_MODEL: 'YOLO26 small pose (key points)',
    TritonModelConfig.FACE_DETECT_MODEL: 'SCRFD face detector',
    FRAME_ENGINE_FACE_DETECTOR: 'SCRFD face detector',
    TritonModelConfig.ARCFACE_MODEL: 'ArcFace face encoder',
    FRAME_ENGINE_FACE_RECOGNISER: 'ArcFace face encoder',
    TritonModelConfig.OCR_DET_MODEL: 'PaddleOCR text finder',
    TritonModelConfig.OCR_REC_MODEL: 'PaddleOCR text reader',
    TritonModelConfig.PE_IMAGE_MODEL: 'Perception Encoder (photos)',
    TritonModelConfig.PE_CROP_MODEL: 'Perception Encoder (object crops)',
    TritonModelConfig.PE_TEXT_MODEL: 'Perception Encoder (text)',
    TritonModelConfig.CLIP_IMAGE_MODEL: 'MobileCLIP2 S2 (photos)',
    TritonModelConfig.CLIP_TEXT_MODEL: 'MobileCLIP2 S2 (text)',
}

#: The encoders of the embedding catalog, by model key.
ENCODER_NAMES: dict[str, str] = {
    'pe_core_l14_336': 'Perception Encoder (whole photos, 336 px)',
    'pe_core_l14_crop224': 'Perception Encoder (object crops, 224 px)',
    'pe_core_l14_crop336': 'Perception Encoder (object crops, 336 px)',
    'mobileclip2_s2': 'MobileCLIP2 S2',
    FACE_SPACE_ENCODER[0]: 'ArcFace (faces)',
}

#: The licence shown for a catalog row whose licence text points at ATTRIBUTION.md.
_LICENCE_NAMES: dict[str, str] = {
    'mobileclip2_s2': 'Apple Machine Learning Research Model License (apple-amlr)',
    FACE_SPACE_ENCODER[0]: 'InsightFace model-zoo weights, non-commercial research use only',
}


#: The words for the states of an embedding space and of the run that builds it.
SPACE_ROLE_LABELS: dict[str, str] = {
    'primary': 'In use',
    'optional': 'Extra',
    'candidate': 'Being tried out',
}
SPACE_STATUS_LABELS: dict[str, str] = {
    'pending': 'Waiting to build',
    'building': 'Building',
    'ready': 'Ready',
    'retiring': 'Being retired',
    'retired': 'Retired',
    'failed': 'Failed',
}
SPACE_TARGET_LABELS: dict[str, str] = {
    'item': 'Item',
    'box': 'Box',
    'frame': 'Frame',
    'item_text': 'Item text',
    'face': 'Face',
    'video_frame': 'Video frame',
    'video_track': 'Video track',
}
RUN_MODE_LABELS: dict[str, str] = {
    'build': 'Full build',
    'backfill': 'Fill in the gaps',
    'clear': 'Clearing',
    # one word for a first build and a resize: the run does not record which of the two it was
    'relist': 'Updating the search index',
}
RUN_STATUS_LABELS: dict[str, str] = {
    'queued': 'Queued',
    'running': 'Running',
    'succeeded': 'Done',
    'failed': 'Failed',
    'cancelled': 'Canceled',
    'cancelling': 'Canceling',
}


def humanize_id(identifier: str) -> str:
    """`dining_table` -> `Dining table`, `local-vlm` -> `Local VLM`: separators become spaces, the
    first letter is capital and reader acronyms stay upper-case. An id of no words is returned."""
    words = [
        w.upper() if w.lower() in _ACRONYMS else w.lower()
        for w in _SEPARATORS.split(identifier)
        if w
    ]
    if not words:
        return identifier
    first = words[0]
    return ' '.join([first if first.isupper() else first.capitalize(), *words[1:]])


def class_display_name(class_name: str) -> str:
    """The name a class is shown by; the class itself stays its `class_name`. A name with a capital
    letter was typed by a person ("Toyota Corolla") and is shown as typed; a lower-case id
    (`dining_table`) is spelt out."""
    return class_name if class_name != class_name.lower() else humanize_id(class_name)


def model_display_name(model_id: str) -> str:
    """The name of a Triton model: a shipped one by its table entry, any other (a promoted or
    shared checkpoint) spelt out from its id."""
    return MODEL_NAMES.get(model_id) or humanize_id(model_id)


def encoder_display_name(model_key: str, version: int | None = None) -> str:
    """An embedding encoder by name; with a `version` the name says which build."""
    name = ENCODER_NAMES.get(model_key) or humanize_id(model_key)
    return name if version is None else f'{name}, version {version}'


def licence_label(model_key: str, licence: str) -> str:
    """The licence of a catalog row as words: a licence that only points at ATTRIBUTION.md is named."""
    if 'ATTRIBUTION.md' not in licence:
        return licence
    return _LICENCE_NAMES.get(model_key) or 'See the credits page'


_NO_COUNT_NOTES: dict[str, str] = {
    'pending': 'Not built yet',
    'failed': 'Not counted after a failed build',
    'retired': 'Not counted, space retired',
}


def docs_count_note(status: str) -> str:
    """Why a space shows no document count: it holds no vector field in this state, or (for a space
    that should have one) the index could not answer."""
    return _NO_COUNT_NOTES.get(status, 'Count unavailable right now')


def vectors_label(count: int) -> str:
    """A count of documents holding a vector, with its unit: `1,204 vectors`."""
    return f'{count:,} vector' if count == 1 else f'{count:,} vectors'


_BUILD_ACTION = 'Restart or backfill'
"""The words of the button that starts a build, which the notes below point at."""

_NO_BUILD_NOTES: dict[str, str] = {
    'pending': f'Not built yet. Choose {_BUILD_ACTION} to build it.',
    'building': 'A build is starting. Its progress shows here once it runs.',
    'failed': f'The last build failed. Choose {_BUILD_ACTION} to try again.',
    'retiring': 'This space is being retired; nothing builds here.',
    'retired': 'This space is retired; nothing builds here.',
}


def build_note(status: str, docs: int | None) -> str:
    """What "no build yet" means for a space and the one next step. A space in use that holds no vector
    has never been filled; one that holds vectors came by another way, so nothing is claimed of it."""
    if status in _NO_BUILD_NOTES:
        return _NO_BUILD_NOTES[status]
    if docs == 0:
        return (
            'No build has run, so no photo has a vector here yet. '
            f'Choose {_BUILD_ACTION} to fill it.'
        )
    return 'No build was started from here.'


def numbers_label(dim: int) -> str:
    """A vector size with its unit: `1,024 numbers`."""
    return f'{dim:,} number' if dim == 1 else f'{dim:,} numbers'


_NO_READY_DAY_NOTES: dict[str, str] = {
    'pending': 'Not ready yet',
    'building': 'Not ready yet',
    'failed': 'Never became ready',
}


def ready_at_note(status: str) -> str:
    """Why a space shows no ready day: it is not ready, or it is but no day was recorded."""
    return _NO_READY_DAY_NOTES.get(status, 'Day not recorded')


def smaller_sizes_label(dims: Sequence[int]) -> str:
    """The smaller vector sizes an encoder can also make, or the plain fact that it has none."""
    return ', '.join(str(d) for d in dims) or 'None, one size only'


def availability_words(*, available: bool, reason: str | None) -> str:
    """Whether an encoder can back a space now, as a sentence: "Available", or the reason it cannot
    with a capital first letter."""
    if available:
        return 'Available'
    text = (reason or '').strip()
    return text[:1].upper() + text[1:] if text else 'Not available'


def label_of(labels: dict[str, str], key: str | None) -> str | None:
    """The words for a state; a state the table lacks is spelt out from its id."""
    return None if key is None else labels.get(key) or humanize_id(key)


def pack_display_name(name: str) -> str:
    """The name a prompt pack, region profile or preset is shown by."""
    return humanize_id(name)


def endpoint_display_name(name: str, *, built_in: bool) -> str:
    """A VLM endpoint by name: the built-in one is the deployment's own, any other is spelt out."""
    return 'Built-in VLM' if built_in else humanize_id(name)


__all__ = [
    'ENCODER_NAMES',
    'MODEL_NAMES',
    'RUN_MODE_LABELS',
    'RUN_STATUS_LABELS',
    'SPACE_ROLE_LABELS',
    'SPACE_STATUS_LABELS',
    'SPACE_TARGET_LABELS',
    'availability_words',
    'build_note',
    'class_display_name',
    'docs_count_note',
    'encoder_display_name',
    'endpoint_display_name',
    'humanize_id',
    'label_of',
    'licence_label',
    'model_display_name',
    'numbers_label',
    'pack_display_name',
    'ready_at_note',
    'smaller_sizes_label',
    'vectors_label',
]
