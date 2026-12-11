"""The words of the processing choice, in US English: what the processing routes serve and the
frontend shows as they are (it computes no dependency and writes no sentence itself).

The rules are in :mod:`src.domain.processing_choice`; this module only names them. A test checks
that every stage, preset, feature and refusal reason has its words.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.processing_choice import ChoiceErrorReason, PresetName, ProcessingStage


STAGE_LABELS: Final[Mapping[ProcessingStage, str]] = {
    'detect': 'Find objects',
    'region': 'Region boxes',
    'embed_crops': 'Object vectors',
    'embed_frame': 'Whole-photo vectors',
    'faces': 'Faces',
    'ocr': 'Text in photos',
    'near_duplicates': 'Duplicate stacks',
    'signals': 'Colors and sharpness',
    'clustering': 'Clusters',
    'previews': 'Large previews',
}
STAGE_DESCRIPTIONS: Final[Mapping[ProcessingStage, str]] = {
    'detect': 'An object detector finds the cars, people and products in each new photo.',
    'region': 'Boxes are proposed in new photos when a region profile is active.',
    'embed_crops': 'Each detected object gets a vector, which clusters and AI labeling use.',
    'embed_frame': 'Each new photo gets one vector, which search by meaning uses.',
    'faces': 'Faces are found in new photos and grouped into people.',
    'ocr': 'Text in new photos is read so it can be searched.',
    'near_duplicates': 'New photos are grouped with the photos that look almost the same.',
    'signals': 'Colors, sharpness and exposure are measured for culling.',
    'clustering': 'New objects are placed in clusters when they are added.',
    'previews': 'The large preview is made when a photo is added, not the first time it is opened.',
}
NO_REGION_PROFILE: Final = 'No region profile is active, so no region boxes are proposed.'
REGION_PROFILE_UNREADABLE: Final = 'The active region profile cannot be read.'

PRESET_LABELS: Final[Mapping[PresetName, str]] = {
    'detect_and_label': 'Detect and label',
    'detect_cluster_label': 'Detect, cluster and label',
    'full': 'Everything',
    'like_immich': 'Like Immich',
    'custom': 'Custom',
}
PRESET_DESCRIPTIONS: Final[Mapping[PresetName, str]] = {
    'detect_and_label': 'Find the objects and label them in your own classes. Nothing else is made.',
    'detect_cluster_label': 'Find the objects, group them in clusters and label them cluster by cluster.',
    'full': 'Every stage this project can run, except large previews.',
    'like_immich': (
        'The work Immich does when a photo is added: whole-photo vectors, faces, text, '
        'duplicates and large previews. No object detection.'
    ),
    'custom': 'Pick the stages one by one.',
}

FEATURE_LABELS: Final[Mapping[str, str]] = {
    'search_by_meaning': 'Search by meaning',
    'things': 'Things in photos',
    'near_duplicate_stacks': 'Duplicate stacks',
    'people': 'People',
    'text_search': 'Text in photos',
    'colours_culling': 'Colors, sharpness, culling',
    'objects': 'Objects and labels',
    'clusters': 'Clusters',
    'assist_loop': 'AI labeling by cluster',
    'plates': 'Plate reading',
}
FEATURE_OFF_SENTENCES: Final[Mapping[str, str]] = {
    'search_by_meaning': 'Search by meaning finds no new photos: whole-photo vectors are off.',
    'things': 'Things in photos are not found in new photos: whole-photo vectors are off.',
    'near_duplicate_stacks': 'New photos are not grouped into duplicate stacks.',
    'people': 'Faces are not found in new photos, so People does not grow.',
    'text_search': 'Text in new photos is not read, so it cannot be searched.',
    'colours_culling': 'Colors and sharpness are not measured for new photos.',
    'objects': 'Objects are not detected in new photos.',
    'clusters': 'New objects are not placed in clusters.',
    'assist_loop': 'AI labeling by cluster has no clusters to work on.',
    'plates': 'Plate reading finds nothing in new photos: object detection is off.',
}

# What a refused choice says; ``{stage}`` is the label of the stage at fault.
REFUSAL_SENTENCES: Final[Mapping[ChoiceErrorReason, str]] = {
    'missing_dependency': '{stage} must be on first.',
    'stage_not_supported': '{stage} is not available for this kind of project.',
    'faces_disabled': 'Face recognition is off for this server.',
    'preset_not_supported': 'This kind of project cannot use this preset.',
    'stored_malformed': 'The stored processing choice is not readable. Save a new choice to repair it.',
    'stage_not_in_choice': '{stage} is off for this project, so one run cannot turn it on.',
}
_STAGE_LABEL_OF: Final[dict[str, str]] = {str(k): v for k, v in STAGE_LABELS.items()}

AlwaysKey = Literal['decode', 'thumbnails', 'metadata']
ALWAYS_LABELS: Final[Mapping[AlwaysKey, str]] = {
    'decode': 'Decoding with the right orientation',
    'thumbnails': 'Thumbnails',
    'metadata': 'Metadata',
}

# What a stage turned on offers for the photos stored while it was off (one button each; previews have none).
BACKFILL_SENTENCES: Final[Mapping[ProcessingStage, str]] = {
    'detect': 'Find objects in the photos stored before.',
    'region': 'Propose region boxes for the objects stored before.',
    'embed_crops': 'Make vectors for the objects stored without one.',
    'embed_frame': 'Make whole-photo vectors for the photos stored without one.',
    'faces': 'Find faces in the photos stored while faces were off.',
    'ocr': 'Read the text of the photos stored while text reading was off.',
    'near_duplicates': 'Group the photos stored before into duplicate stacks.',
    'signals': 'Measure colors and sharpness of the photos stored without them.',
    'clustering': 'Place the objects stored before into clusters.',
}

LINKED_IDENTITY_TEXT: Final = 'Plate and sign text on objects is set in its own section.'
LINKED_VLM: Final = 'AI labeling is set in its own section.'
LINKED_VIDEO: Final = 'This page covers photos. Videos are analyzed with their own settings.'


def refusal(reason: ChoiceErrorReason, stage: str | None) -> str:
    """The sentence of a refused choice. A stage that has no label (a preset name, an unknown key
    of a hand-edited document) is quoted as it is."""
    label = _STAGE_LABEL_OF.get(stage, stage) if stage else 'This stage'
    return REFUSAL_SENTENCES[reason].format(stage=label)
