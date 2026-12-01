"""The wire names the video kit reads and how it compares them with the contract."""

from __future__ import annotations

from typing import Any

from scripts.bench._eval_api import API_PREFIX


ROUTE_ENCODER = '/library/encoder'


ROUTE_BUCKETS = '/library/timeline/buckets'


ROUTE_TIMELINE = '/library/timeline/photos'


ROUTE_VIDEO = '/library/videos/{}'


ROUTE_PHOTO = '/library/photos/{}'


ROUTE_STORYBOARD = '/library/videos/{}/storyboard.vtt'


ROUTE_ANALYSE = '/library/videos/analyse'


ROUTE_SEARCH = '/library/search'


ROUTE_VIDEO_PEOPLE = '/library/videos/{}/people'


ROUTE_CAPTION = '/library/videos/{}/captions/{}.vtt'


ROUTE_PEOPLE = '/library/people'


ROUTE_PERSON = '/library/people/{}'


ROUTE_PERSON_PHOTOS = '/library/people/{}/photos'


ROUTE_EXCLUSIONS = '/library/exclusions'


ROUTE_EXCLUSION = '/library/exclusions/{}'


ROUTE_MEMORIES = '/library/memories'


ROUTE_MEMORY_TIMELINE = '/library/memories/{}/timeline'


ROUTE_PLAYBACK = '/library/videos/{}/playback'


ROUTE_HLS = '/library/videos/{}/hls/{}'


ROUTE_MOTION_PLAYBACK = '/library/photos/{}/motion/playback'


ROUTE_TRIM = '/library/videos/{}/trim'


ROUTE_CLIP = '/library/videos/{}/clip'


ROUTE_STORAGE = '/library/storage'


ROUTE_RENDERS = '/library/memories/{}/renders'


ROUTE_RENDER = '/library/renders/{}'


DERIVED_KINDS = (
    'thumbnails',
    'storyboards',
    'prepared_videos',
    'renders',
    'exports',
)  # INTERFACE D13


NAMES_TO_CONFIRM: tuple[tuple[str, str], ...] = (
    ('VideoDetail', 'file_name'),
    ('VideoDetail', 'duration_s'),
    ('VideoDetail', 'poster_url'),
    ('VideoDetail', 'storyboard_url'),
    ('VideoDetail', 'analysis'),
    ('PhotoTile', 'media_kind'),
    ('PhotoTile', 'duration_s'),
    ('PhotoTile', 'taken_local'),
    ('PhotoTile', 'motion_url'),
    ('PhotoDetail', 'file_name'),
    ('LibraryEncoder', 'encoder'),
    ('SearchTile', 'moment'),
    ('VideoDetail', 'captions'),
    ('CaptionTrack', 'caption_id'),
    ('CaptionTrack', 'source'),
    ('VideoPeople', 'people'),
    ('VideoPerson', 'person_id'),
    ('VideoPerson', 'spans'),
    ('VideoPersonSpan', 'start_s'),
    ('VideoPersonSpan', 'end_s'),
    ('PhotoTile', 'preview_url'),
    ('VideoTrimEdit', 'start_s'),
    ('VideoTrimEdit', 'end_s'),
    ('VideoTrimEdit', 'expected_revision'),
    ('VideoClipRequest', 'source'),
    ('VideoClipState', 'file_url'),
    ('StorageUse', 'roots'),
    ('StorageBar', 'kind'),
    ('StorageBar', 'size_bytes'),
    ('StorageRoot', 'root_id'),
    ('StorageRoot', 'kind'),
    ('StorageRoot', 'bars'),
    ('StorageRoot', 'free_bytes'),
    ('VideoDetail', 'highlight'),
    # Owed: the wire has neither yet; the engine lane that serves them adds them, or the kit changes by a coordinator note.
    ('VideoAnalysis', 'poster_t_s'),
    ('PhotoDetail', 'motion'),
    ('VideoHighlight', 'start_s'),
    ('VideoHighlight', 'end_s'),
    ('TimelineShot', 'clip'),
    ('RenderStarted', 'render_id'),
    ('RenderStarted', 'job_id'),
    ('Render', 'file_url'),
)


ROUTES_TO_CONFIRM: tuple[str, ...] = (
    ROUTE_BUCKETS,
    ROUTE_TIMELINE,
    ROUTE_VIDEO,
    ROUTE_STORYBOARD,
    ROUTE_ANALYSE,
    ROUTE_VIDEO_PEOPLE,
    ROUTE_CAPTION,
    ROUTE_PLAYBACK,
    ROUTE_HLS,
    ROUTE_MOTION_PLAYBACK,
    ROUTE_TRIM,
    ROUTE_CLIP,
    ROUTE_STORAGE,
)


# The engine's video series (OpenMetrics counters, ``x`` is read as ``x_total``): written with the video analysis plan;
# the contract file ``frame_engine_video_v1.json`` lists the final names, ``--check-names`` is not able to read
# them, so the coordinator checks this table against it at the wave.
ENGINE_SERIES = {
    'decoded': 'op_frame_engine_video_decoded_frames',
    'sampled': 'op_frame_engine_video_sampled_frames',
    'decode_seconds': 'op_frame_engine_video_decode_seconds',
    'model_seconds': 'op_frame_engine_video_model_seconds',
    'host_bytes': 'op_frame_engine_video_host_frame_bytes',
    'windows': 'op_frame_engine_video_windows',
}


def _template(route: str) -> str:
    """A route with ``{}`` holes as the contract writes it (``{image_id}``, then ``{caption_id}``)."""
    names = iter(('{image_id}', '{name}' if '/hls/' in route else '{caption_id}'))
    return (
        ''.join(part + next(names, '') for part in route.split('{}')[:-1])
        + route.rsplit('{}', maxsplit=1)[-1]
    )


def check_names(contract: dict[str, Any], models: dict[str, Any] | None = None) -> list[str]:
    """What the generated contracts lack of the names this kit reads (empty when all are there).

    The routes and the app's own models are in ``curation.json``; the gallery's wire models are in
    ``library_models.json`` (``models``), which wins for a model both files carry."""
    schemas = contract.get('components', {}).get('schemas', {}) | (
        (models or {}).get('components', {}).get('schemas', {})
    )
    paths = contract.get('paths', {})
    missing = [
        f'{model}.{name}'
        for model, name in NAMES_TO_CONFIRM
        if name not in schemas.get(model, {}).get('properties', {})
    ]
    for route in ROUTES_TO_CONFIRM:
        full = f'{API_PREFIX}/projects/{{project}}' + _template(route)
        if full not in paths:
            missing.append(full)
    return missing
