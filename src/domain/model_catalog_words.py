"""The words of the model catalog, in US English: ``GET /models/catalog`` serves them and the Models screen shows
them as they are.
"""

from __future__ import annotations

from typing import Final, Literal


GroupKey = Literal['library', 'on_demand', 'add_ons', 'yours']

#: The groups in the order the screen shows them: (key, title, help).
GROUPS: Final[tuple[tuple[GroupKey, str, str], ...]] = (
    (
        'library',
        'Loaded together for the library',
        'These run on every new photo, so the engine holds them at the same time.',
    ),
    (
        'on_demand',
        'Loaded when needed',
        'The engine loads these for the work that asks for them and unloads them again to make room.',
    ),
    ('add_ons', 'Add-ons', 'Extra models for special work. Some of them you supply yourself.'),
    ('yours', 'Your detectors', 'Detectors you uploaded or trained and promoted.'),
)

UPLOAD_WORDS: Final = (
    'Only YOLO object detectors can be uploaded. Embedding, face, OCR, classifier and segmenter models '
    'and plate readers cannot.'
)
APPLIES_WORDS: Final = (
    'A change applies to jobs that start after it; a running job keeps its stages.'
)

#: The engine's state of a model, in words; the key ``None`` is an engine that does not answer.
STATE_WORDS: Final[dict[str | None, str]] = {
    'READY': 'Loaded',
    'LOADING': 'Loading',
    'UNLOADING': 'Unloading',
    'UNAVAILABLE': 'Not loaded',
    None: 'Not known: the engine is not answering',
}
LOAD_FAILED: Final = 'The last load failed'
NOT_BUILT_WORDS: Final = 'Not installed'
#: Which engine a model needs depends on the card, which the engine has not reported yet.
CARD_UNKNOWN_STATE: Final = 'Not known: the card is not known yet'

MEMORY_UNKNOWN: Final = 'not measured yet'

PURPOSE_UPLOADED: Final = 'An object detector you added.'
PURPOSE_PROMOTED: Final = 'A detector trained in the project {project}.'

LOCK_UNREADABLE_PROFILE: Final = (
    'A stored region profile of the project {project} cannot be read, so no model can be turned off until it '
    'is fixed.'
)
LOCK_FACES_OFF: Final = 'Off by OP_FACES_ENABLED.'
LOCK_DEPLOYMENT_DETECTOR: Final = 'It is the item detector of this deployment.'
LOCK_VIDEO_DEFAULT: Final = 'Videos use it unless a video choice names another detector.'
LOCK_REGION_PROFILE: Final = 'An active region profile of the project {project} runs it.'
LOCK_INGEST_PROFILE: Final = 'The active ingest profile of the project {project} runs it.'

USER_INGEST: Final = 'Ingest profile {profile} of the project {project}'
USER_REGION: Final = 'Region profile {profile} of the project {project}'
USER_VIDEO_DEFAULT: Final = 'The default detector of videos'

CARD_UNKNOWN: Final = 'The card is not known yet; the engine reports it after it starts.'
CARD_ENGINE_SILENT: Final = (
    'The engine is not answering, so its card and what it holds are not known.'
)
CARD_FREE: Final = 'Free for models before what other services on the card hold.'

#: The other services that can hold memory on the engine's card: (name, tier, env of the card, words).
CARD_SERVICES: Final[tuple[tuple[str, str, str, str], ...]] = (
    ('segmenter', 'segmenter', 'SEGMENTER_GPU_ID', 'The segmenter also holds memory on this card.'),
    ('vlm', 'vlm', 'VLM_GPU_ID', 'The local vision language model also holds memory on this card.'),
)


def memory_words(mib: int) -> str:
    return f'about {mib} MiB' if mib < 1024 else f'about {mib / 1024:.1f} GB'
