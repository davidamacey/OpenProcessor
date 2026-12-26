"""The words of the processing choice, in US English: what the processing routes serve and the
frontend shows as they are (it computes no dependency and writes no sentence itself).

The rules are in :mod:`src.domain.processing_choice`; this module only names them. A test checks
that every stage, preset, feature and refusal reason has its words.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.processing_choice import PresetName, ProcessingStage
    from src.domain.stage_choice import ChoiceErrorReason
    from src.domain.video_choice import VideoPresetName, VideoStage


STAGE_LABELS: Final[Mapping[ProcessingStage, str]] = {
    'detect': 'Find objects',
    'pose': 'Poses',
    'obb': 'Rotated boxes',
    'open_vocab': 'Prompts (SAM 3)',
    'classify': 'Classification',
    'region': 'Region boxes',
    'embed_crops': 'Object vectors',
    'embed_frame': 'Whole-photo vectors',
    'faces': 'Faces',
    'expressions': 'Blinks and smiles',
    'face_traits': 'Eyes and smiles for filters',
    'ocr': 'Text in photos',
    'plates': 'Plates',
    'near_duplicates': 'Duplicate stacks',
    'signals': 'Colors and sharpness',
    'clustering': 'Clusters',
    'previews': 'Large previews',
}
STAGE_DESCRIPTIONS: Final[Mapping[ProcessingStage, str]] = {
    'detect': 'An object detector finds the cars, people and products in each new photo.',
    'pose': 'Key points of the people in each new photo are found, and each person becomes an item.',
    'obb': (
        'A rotated-box model finds objects in each new photo with their rotated outline, and each one becomes an item. '
        'The detect filter and class rule of the ingest policy apply, so a new label can add a class.'
    ),
    'open_vocab': 'Your active prompt set is run on each new photo to find and outline objects.',
    'classify': (
        'A classification model names each detected object again. Its answer becomes the class of an object only '
        'when it is one of your classes; otherwise it is kept as a suggestion. It needs object detection, poses or rotated boxes.'
    ),
    'region': 'Boxes are proposed in new photos when a region profile is active.',
    'embed_crops': 'Each detected object gets a vector, which clusters and AI labeling use.',
    'embed_frame': 'Each new photo gets one vector, which search by meaning uses.',
    'faces': 'Faces are found in new photos and grouped into people.',
    'expressions': (
        'Closed eyes and smiles are measured on the faces found in new photos, so culling can use them. '
        'It needs faces.'
    ),
    'face_traits': (
        'Faces in new photos are found, and their open or closed eyes, smiles and sharpness are measured, so the '
        'filters can keep out closed eyes and soft faces. No person is made and no face is compared. '
        'It needs object detection and a server that has faces on.'
    ),
    'ocr': 'Text in new photos is read so it can be searched.',
    'plates': 'Plates on the cars, trucks, buses and motorcycles found in new photos are read, so they can be found in plate search.',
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
    'photo_library': 'Photo library',
    'custom': 'Custom',
}
PRESET_DESCRIPTIONS: Final[Mapping[PresetName, str]] = {
    'detect_and_label': 'Find the objects and label them in your own classes. Nothing else is made.',
    'detect_cluster_label': 'Find the objects, group them in clusters and label them cluster by cluster.',
    'full': 'Every stage this project can run, except poses, rotated boxes, classification, prompts and large previews.',
    'photo_library': (
        'Whole-photo vectors, faces, text, duplicates and large previews. No object detection.'
    ),
    'custom': 'Pick the stages one by one.',
}

FEATURE_LABELS: Final[Mapping[str, str]] = {
    'search_by_meaning': 'Search by meaning',
    'things': 'Things in photos',
    'near_duplicate_stacks': 'Duplicate stacks',
    'people': 'People',
    'eye_and_smile': 'Blinks and smiles',
    'text_search': 'Text in photos',
    'colours_culling': 'Colors, sharpness, culling',
    'objects': 'Objects and labels',
    'clusters': 'Clusters',
    'assist_loop': 'AI labeling by cluster',
    'plates': 'Plate reading',
    'poses': 'Poses',
    'rotated_boxes': 'Rotated boxes',
    'prompt_objects': 'Objects found by prompts',
    'classification': 'Class suggestions',
}
FEATURE_OFF_SENTENCES: Final[Mapping[str, str]] = {
    'search_by_meaning': 'Search by meaning finds no new photos: whole-photo vectors are off.',
    'things': 'Things in photos are not found in new photos: whole-photo vectors are off.',
    'near_duplicate_stacks': 'New photos are not grouped into duplicate stacks.',
    'people': 'Faces are not found in new photos, so People does not grow.',
    'eye_and_smile': 'Closed eyes and smiles are not measured on the faces of new photos.',
    'text_search': 'Text in new photos is not read, so it cannot be searched.',
    'colours_culling': 'Colors and sharpness are not measured for new photos.',
    'objects': 'Objects are not detected in new photos.',
    'clusters': 'New objects are not placed in clusters.',
    'assist_loop': 'AI labeling by cluster has no clusters to work on.',
    'plates': 'Plates in new photos are not read, so they cannot be found in plate search.',
    'poses': 'Poses are not found in new photos.',
    'rotated_boxes': 'Rotated boxes are not found in new photos.',
    'prompt_objects': 'Your prompt set is not run on new photos.',
    'classification': 'Objects in new photos are not classified.',
}

# What a refused choice says; ``{stage}`` is the label of the stage at fault.
REFUSAL_SENTENCES: Final[Mapping[ChoiceErrorReason, str]] = {
    'missing_dependency': '{stage} must be on first.',
    'stage_not_supported': '{stage} is not available for this kind of project.',
    'faces_disabled': 'Face recognition is off for this server.',
    'plates_disabled': 'Plate reading is turned off.',
    'preset_not_supported': 'This kind of project cannot use this preset.',
    'stored_malformed': 'The stored processing choice is not readable. Save a new choice to repair it.',
    'stage_not_in_choice': '{stage} is off for this project, so one run cannot turn it on.',
    'stage_not_built': '{stage} cannot run here now: a model it needs is turned off.',
    'model_missing': 'The model that {stage} needs is not installed.',
    'unknown_class': 'The detector has no class named {stage}.',
    'detector_not_detect': '{stage} is not an object detector.',
    'bad_interval': 'A still every {stage} seconds is not offered.',
    'no_vehicle_class': 'Plates need a detector that finds cars, trucks, buses or motorcycles.',
}

AlwaysKey = Literal['decode', 'thumbnails', 'metadata']
ALWAYS_LABELS: Final[Mapping[AlwaysKey, str]] = {
    'decode': 'Decoding with the right orientation',
    'thumbnails': 'Thumbnails',
    'metadata': 'Metadata',
}

# What a stage turned on offers for the photos stored while it was off (one button each; previews have none).
BACKFILL_SENTENCES: Final[Mapping[ProcessingStage, str]] = {
    'detect': 'Find objects in the photos stored before.',
    'pose': 'Find poses in the photos stored while poses were off or by an import.',
    'open_vocab': 'Run your prompt set on the photos stored while prompts were off.',
    'classify': 'Classify the objects stored while classification was off or by an import.',
    'obb': 'Find rotated boxes in the photos stored while they were off or by an import.',
    'region': 'Propose region boxes for the objects stored before.',
    'embed_crops': 'Make vectors for the objects stored without one.',
    'embed_frame': 'Make whole-photo vectors for the photos stored without one.',
    'faces': 'Find faces in the photos stored while faces were off.',
    'ocr': 'Read the text of the photos stored while text reading was off.',
    'near_duplicates': 'Group the photos stored before into duplicate stacks.',
    'expressions': 'Measure closed eyes and smiles on the faces found before.',
    'signals': 'Measure colors, sharpness and the focus map of the photos stored without them.',
    'clustering': 'Place the objects stored before into clusters.',
}

PLATES_SWITCH_NOTE: Final = 'Plate reading is switched in the privacy settings, not here.'

LINKED_PLATE_TEXT: Final = 'Plate text is set in its own section.'
LINKED_VLM: Final = 'AI labeling is set in its own section.'
LINKED_VIDEO_ON: Final = 'Videos are analyzed with the choice in the video section.'
LINKED_VIDEO_OFF: Final = 'No analysis task is on for new videos. Change it in the video section.'
LINKED_VIDEO_UNREADABLE: Final = (
    'The stored choice for videos is not readable. Save a new one in the video section.'
)

# The video family: its own stages, presets and features (plan 13); the refusal sentences are shared.
VIDEO_STAGE_LABELS: Final[Mapping[VideoStage, str]] = {
    'detect': 'Find objects',
    'faces': 'Faces',
    'embed_frame': 'Whole-frame vectors',
    'ocr': 'Text in frames',
    'plates': 'Plates',
    'pose': 'Poses',
    'open_vocab': 'Prompts (SAM 3)',
}
VIDEO_STAGE_DESCRIPTIONS: Final[Mapping[VideoStage, str]] = {
    'detect': 'An object detector finds and follows the cars, people and products in each new video.',
    'faces': 'Faces are found in the frames of new videos and grouped into people.',
    'embed_frame': 'Each sampled frame of a new video gets one vector, which search by meaning uses.',
    'ocr': 'Text in the frames of new videos is read so it can be searched.',
    'plates': (
        'Plates on the vehicles in new videos are read from the best still of each vehicle, one of the stills '
        'sampled while it is tracked, so a vehicle seen for less than one sampling interval may never be read.'
    ),
    'pose': (
        'Key points of the people in sampled frames are found, on the stills kept for labeling.'
    ),
    'open_vocab': 'Your prompt set is run on the stills kept from new videos.',
}
VIDEO_PRESET_LABELS: Final[Mapping[VideoPresetName, str]] = {
    'full': 'Everything',
    'find_in_videos': 'Find in videos',
    'label_objects': 'Label objects',
    'custom': 'Custom',
}
VIDEO_PRESET_DESCRIPTIONS: Final[Mapping[VideoPresetName, str]] = {
    'full': 'Every task this server can run on a video.',
    'find_in_videos': 'Search by meaning, people and text in videos. No object detector.',
    'label_objects': (
        'Find objects in videos and keep the stills they are in, so they can be sent to a project '
        'and labeled there.'
    ),
    'custom': 'Pick the tasks one by one.',
}
VIDEO_FEATURE_LABELS: Final[Mapping[str, str]] = {
    'video_objects': 'Objects in videos',
    'video_people': 'People in videos',
    'video_meaning': 'Search by meaning in videos',
    'video_text': 'Text in videos',
    'video_plates': 'Plates in videos',
    'video_following': 'Following vehicles in videos',
    'video_poses': 'Poses in videos',
    'video_prompts': 'Prompts on videos',
}
VIDEO_FEATURE_OFF_SENTENCES: Final[Mapping[str, str]] = {
    'video_objects': (
        'Objects are not found in newly analyzed videos, so they cannot be searched by class '
        'or sent for labeling.'
    ),
    'video_people': (
        'Faces are not found in newly analyzed videos, so People does not grow from them.'
    ),
    'video_meaning': 'Newly analyzed videos cannot be found by meaning.',
    'video_text': 'Text in newly analyzed videos is not read, so it cannot be searched.',
    'video_plates': (
        'Plates in newly analyzed videos are not read, so they cannot be found in plate search or followed.'
    ),
    'video_following': (
        'Vehicles in newly analyzed videos are not tracked, so following cannot be checked.'
    ),
    'video_poses': 'Poses are not found in newly analyzed videos.',
    'video_prompts': 'Your prompt set is not run on newly analyzed videos.',
}
VIDEO_BACKFILL_SENTENCES: Final[Mapping[VideoStage, str]] = {
    'detect': 'Find objects in the videos analyzed before.',
    'faces': 'Find faces in the videos analyzed while faces were off.',
    'embed_frame': 'Make whole-frame vectors for the videos analyzed without them.',
    'ocr': 'Read the text of the videos analyzed while text reading was off.',
    'plates': 'Read the plates of the videos analyzed without them.',
}
VIDEO_ENGINE_NOTE: Final = 'No video engine here can run this; videos will wait.'
# What the Processing page says when a video task runs although the photo task of the same name is off.
VIDEO_NOT_FOLLOWED: Final[Mapping[str, str]] = {
    'embed_frame': 'Videos get whole-frame vectors although new photos do not.',
    'ocr': 'Videos read text although new photos do not.',
}


@dataclass(frozen=True)
class FamilyWords[S: str, P: str]:
    """The words of one family of stages: what its rows, presets, features and backfill buttons say."""

    stage_labels: Mapping[S, str]
    stage_descriptions: Mapping[S, str]
    preset_labels: Mapping[P, str]
    preset_descriptions: Mapping[P, str]
    feature_labels: Mapping[str, str]
    feature_off_sentences: Mapping[str, str]


PHOTO: Final[FamilyWords[ProcessingStage, PresetName]] = FamilyWords(
    STAGE_LABELS,
    STAGE_DESCRIPTIONS,
    PRESET_LABELS,
    PRESET_DESCRIPTIONS,
    FEATURE_LABELS,
    FEATURE_OFF_SENTENCES,
)


VIDEO: Final[FamilyWords[VideoStage, VideoPresetName]] = FamilyWords(
    VIDEO_STAGE_LABELS,
    VIDEO_STAGE_DESCRIPTIONS,
    VIDEO_PRESET_LABELS,
    VIDEO_PRESET_DESCRIPTIONS,
    VIDEO_FEATURE_LABELS,
    VIDEO_FEATURE_OFF_SENTENCES,
)

# The switches of a video choice a refusal can name beside its stages.
SWITCH_LABELS: Final[Mapping[str, str]] = {'keep_stills': 'Keeping stills for labeling'}

MODEL_UNREADABLE: Final = 'The manifest of the model {model} cannot be read.'


def refusal(
    reason: ChoiceErrorReason, stage: str | None, words: FamilyWords[Any, Any] = PHOTO
) -> str:
    """The sentence of a refused choice. A stage that has no label (a preset name, an unknown key
    of a hand-edited document) is quoted as it is."""
    label = (
        words.stage_labels.get(stage, SWITCH_LABELS.get(stage, stage)) if stage else 'This stage'
    )
    return REFUSAL_SENTENCES[reason].format(stage=label)
