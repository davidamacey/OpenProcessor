#!/usr/bin/env python3
"""Video evaluation kit (chapter 14, lane EK14): scores every row of the chapter's gate on a live install.

One script, one library per run. Run it on the PE library and again on the MobileCLIP library of video set V
(the encoder is read from ``GET {L}/encoder``, never typed). ``<kit>`` of the gate is::

    .venv/bin/python -I scripts/bench/library_eval_video.py --project <slug> --work <dir> --row <row> \
        [--api http://localhost:4603] [--set-v <manifest>] [--truth <dir>] [--ffmpeg <path>] \
        [--measurements <json>] [--timing] [--prepare | --score]

Rows: see ``--help``. The kit reads; it never fetches, derives or decodes. DV14's fetch and the MS14 and RV
runs are coordinator steps on the GPU (``chapters/14_lanes/INTERFACE.md`` section 17), so the kit reads their
outputs: set V's manifest (DV14's ``video_set_v.json`` in the dataset manifests folder; ``--set-v``), the judged truth folder
(``--truth``) and the measurements file (``--measurements``: the decode-only rates of the engine and of
ffmpeg's NVDEC and the photo engine's rate of the same session). Frames, SSIM, luma and loudness come from the
ffmpeg CLI of the product (``--ffmpeg``; ``ssim``, ``signalstats``, ``ebur128`` and ``ametadata`` filters,
https://ffmpeg.org/ffmpeg-filters.html); Python opens no picture.

Pre-registered, before anything is scored (``chapters/14_video.md`` section 5; a bar is never moved):

* every bar is a ``Threshold`` below with the source row of the chapter; each is judged on its point estimate
  as the chapter writes it (a rate such as 0.85 is the point). The interval of a rate is reported beside the
  verdict, never used to pass or fail it. A sample below ``min_n`` is ``too_few``, a value that cannot be
  computed is ``not_measured``; neither is a pass.
* the speed formulas (``decode_ratio``, ``sample_ratio``, ``predicted_rate``, ``end_to_end_ratio``,
  ``video_minutes_per_wall_minute``) and the loudness and track formulas sit beside the functions that use them;
* the 20 video minutes per wall minute floor is "to confirm from MS14": ``FLOOR_CONFIRMED_FROM_MS14`` stays
  ``False`` until the coordinator writes the value by a change note; the speed row refuses to score before;
* a timing taken while the 1-minute load average is above ``LOAD_AVERAGE_MAX`` is ``void, re-run alone``.

What the kit reads (one place; DV14's manifest and judge write them, the coordinator supplies the rest):

* ``--set-v``: ``{"root": <folder>, "files": [{id, file, kind, codec_class, duration_s, container?, fps?,
  refusal_code?, live_clip?, caption_truth?: [[source, srt file]]}]}``; ``kind`` is one of ``clip``,
  ``crafted_bad``, ``tombstone``, ``live_still``, ``live_collision``, ``motion_crafted``, ``motion_good``;
* ``--truth``: ``moments.jsonl`` (query_id, query, spans[video, start_s, end_s]), ``frames.jsonl`` (video,
  t_s, file: the judged frames every 2 s), ``text.jsonl`` (video, string, start_s, end_s) and
  ``people.jsonl`` (video, label, start_s, end_s, live_action, stills?: file names of that person's stills);
* ``--measurements``: ``decode`` (codec_class, engine_fps[], ffmpeg_fps[], load_average[]), ``photo``
  (photos_per_s[]), ``kind_dirs`` (storage bar kind to store folders), ``root_paths`` (a local root's id to its folder, for free space) and ``db`` (bytes per video hour);
* the wire names of the routes and models are listed in ``NAMES_TO_CONFIRM`` and ``ENGINE_SERIES``;
  ``--check-names`` compares them with the generated contract.

Two-step rows: ``moments --prepare`` ingests the judged frames as photos into the library given as
``--project`` (run it once per encoder); ``moments`` then takes ``--reference-project``. ``highlight
--prepare`` writes the frames, the loudness and the rubric for the vision judge, ``highlight --score`` reads
the judge's answers; ``memories --prepare`` renders memories with clips and measures them, ``memories
--score`` judges the measurements. The kit changes the library only where a row says so: ``exclusion`` makes
a rule and switches it off again, ``trim`` leaves trims on three clips (use a fresh library), ``--prepare``
makes photos or renders.

Exit codes: 0 every check passed; 1 a bar was missed; 3 a sample was too small, a timing void or a value not
measured; 8 a precondition is missing (``_eval_api.EXIT_PRECONDITION``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx
from prometheus_client.openmetrics.parser import text_string_to_metric_families


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import _video_rubrics as rub
from scripts.bench._eval_api import (
    API_PREFIX,
    EXIT_BARS_MISSED,
    EXIT_TOO_FEW,
    Api,
    HttpApi,
    ingest,
    paged,
    post_when_free,
    refuse,
    report_ingest_failures,
    wait_job,
)
from scripts.bench._eval_stats import rate
from scripts.bench.library_eval_encoder_switch import scan_run


if TYPE_CHECKING:
    from collections.abc import Callable


# --- pre-registered bars ----------------------------------------------------------------------------

Op = Literal['>=', '<=', '==']
_SRC = 'chapters/14_video.md section 5'


@dataclass(frozen=True)
class Threshold:
    """One registered bar: ``value`` compared to ``bar`` with ``op``, on at least ``min_n`` samples."""

    name: str
    op: Op
    bar: float
    source: str
    min_n: int = 0


# Ingest
INGEST_FAILED_FILES = Threshold('ingest_failed_files', '==', 0, f'{_SRC}, row Ingest', 1)
INGEST_INCOMPLETE_ITEMS = Threshold(
    'ingest_items_without_date_length_poster', '==', 0, f'{_SRC}, row Ingest', 1
)
INGEST_RESCAN_NEW_ITEMS = Threshold('rescan_new_items', '==', 0, f'{_SRC}, row Ingest')
INGEST_TOMBSTONES_REGISTERED = Threshold('erased_videos_registered', '==', 0, f'{_SRC}, row Ingest')
INGEST_REFUSAL_CODE_WRONG = Threshold(
    'crafted_files_without_their_refusal_code', '==', 0, f'{_SRC}, row Ingest'
)
INGEST_LIVE_PAIRS_MISSING = Threshold('live_clips_not_members', '==', 0, f'{_SRC}, row Ingest')
# Decode and analysis speed
DECODE_RATIO = Threshold('decode_vs_ffmpeg_nvdec', '>=', 0.9, f'{_SRC}, row Decode speed')
SAMPLE_RATIO = Threshold('sampled_fps_vs_photo_engine', '>=', 0.8, f'{_SRC}, row Analysis speed')
END_TO_END_RATIO = Threshold('end_to_end_vs_predicted', '>=', 0.8, f'{_SRC}, row Analysis speed')
VIDEO_MIN_PER_WALL_MIN = Threshold(
    'video_minutes_per_wall_minute', '>=', 20.0, f'{_SRC}, row Analysis speed'
)
HOST_FRAME_BYTES = Threshold('host_frame_bytes_on_video_gpu', '==', 0, f'{_SRC}, row Zero copy')
# Poster and storyboard
POSTER_MISSING = Threshold(
    'analysed_videos_without_poster', '==', 0, f'{_SRC}, row Poster and storyboard', 1
)
POSTER_SSIM = Threshold(
    'poster_ssim_to_source_frame', '>=', 0.95, f'{_SRC}, row Poster and storyboard'
)
POSTER_LUMA_MIN = Threshold(
    'poster_mean_luma_min', '>=', 16.0, f'{_SRC}, row Poster and storyboard'
)
POSTER_LUMA_MAX = Threshold(
    'poster_mean_luma_max', '<=', 235.0, f'{_SRC}, row Poster and storyboard'
)
STORYBOARD_TILES_WRONG = Threshold(
    'storyboards_with_wrong_tile_count', '==', 0, f'{_SRC}, row Poster and storyboard', 1
)
STORYBOARD_CUES_OUTSIDE = Threshold(
    'storyboard_cues_outside_sheet', '==', 0, f'{_SRC}, row Poster and storyboard'
)
# Search
MOMENT_RECALL_RATIO = Threshold(
    'moment_recall10_vs_photo_reference', '>=', 0.95, f'{_SRC}, row Moment search', 60
)
MOMENT_IN_SPAN = Threshold(
    'served_moment_in_judged_span', '>=', 0.85, f'{_SRC}, row Moment search', 1
)
TEXT_FOUND_AT_MOMENT = Threshold(
    'planted_text_found_within_2s', '>=', 0.90, f'{_SRC}, row Text in video', 1
)
# People
PEOPLE_PURITY = Threshold('track_purity', '>=', 0.99, f'{_SRC}, row People in video', 1)
PEOPLE_APPEARANCES = Threshold(
    'judged_appearances_found', '>=', 0.90, f'{_SRC}, row People in video', 1
)
PEOPLE_JOIN = Threshold(
    'track_joins_person_of_stills', '>=', 0.90, f'{_SRC}, row People in video', 1
)
PEOPLE_COUNT_MISMATCH = Threshold(
    'persons_with_face_count_not_stills_plus_exemplars', '==', 0, f'{_SRC}, row People in video'
)
# Exclusions (leaks counted as 0 or a red)
EXCLUSION_HIDE_LEAKS = Threshold('hide_level_leaks', '==', 0, f'{_SRC}, row Exclusions', 1)
EXCLUSION_BLOCK_LEAKS = Threshold(
    'block_level_created_output_leaks', '==', 0, f'{_SRC}, row Exclusions', 1
)
EXCLUSION_UNTRACKED_ELIGIBLE = Threshold(
    'unanalysed_videos_in_created_output', '==', 0, f'{_SRC}, row Exclusions'
)
EXCLUSION_LOCKED_LEAKS = Threshold('locked_video_leaks', '==', 0, f'{_SRC}, row Exclusions')
# Captions
CAPTION_CUE_MISMATCHES = Threshold(
    'caption_cues_not_equal_to_source', '==', 0, f'{_SRC}, row Captions', 1
)
CAPTION_WORDS_FOUND = Threshold(
    'caption_words_found_by_search', '>=', 0.95, f'{_SRC}, row Captions', 1
)
# Playback
PLAYBACK_MODE_WRONG = Threshold(
    'playback_mode_not_the_decision_table', '==', 0, f'{_SRC}, row Playback'
)
PLAYBACK_NOT_SDR = Threshold('transcodes_without_bt709_tags', '==', 0, f'{_SRC}, row Playback')
HOVER_MAX_SECONDS = Threshold('hover_preview_longest_s', '<=', 6.0, f'{_SRC}, row Playback')
HOVER_MAX_PIXELS = Threshold('hover_preview_widest_px', '<=', 480.0, f'{_SRC}, row Playback')
HOVER_AUDIO_STREAMS = Threshold('hover_previews_with_sound', '==', 0, f'{_SRC}, row Playback')
# Live and motion photos
MOTION_REFUSAL_WRONG = Threshold(
    'crafted_range_files_not_refused_with_code', '==', 0, f'{_SRC}, row Live and motion photos'
)
MOTION_GOOD_NOT_PLAYING = Threshold(
    'good_motion_photos_not_playing', '==', 0, f'{_SRC}, row Live and motion photos'
)
MOTION_WRONG_PAIRS = Threshold('wrong_live_pairs', '==', 0, f'{_SRC}, row Live and motion photos')
# Trim and copy
TRIM_SPAN_WRONG = Threshold('trims_not_the_requested_span', '==', 0, f'{_SRC}, row Trim and copy')
TRIM_COPY_FRAMES_OFF = Threshold(
    'copy_duration_error_frames', '<=', 1.0, f'{_SRC}, row Trim and copy'
)
TRIM_ORIGINAL_CHANGED = Threshold(
    'originals_with_changed_sha256', '==', 0, f'{_SRC}, row Trim and copy'
)
TRIM_LOST_AFTER_RESCAN = Threshold('trims_lost_by_a_rescan', '==', 0, f'{_SRC}, row Trim and copy')
# Highlights and memories with clips
HIGHLIGHT_GOOD = Threshold('highlights_rated_good', '>=', 0.80, f'{_SRC}, row Highlights', 40)
HIGHLIGHT_EXCLUDED_PERSON = Threshold(
    'highlights_in_excluded_persons_span', '==', 0, f'{_SRC}, row Highlights'
)
MEMORY_CLIP_SSIM = Threshold(
    'memory_clip_frame_ssim', '>=', 0.9, f'{_SRC}, row Memories with clips', 10
)
MEMORY_MUSIC_BELOW_SPEECH_DB = Threshold(
    'music_below_clip_speech_db', '>=', 6.0, f'{_SRC}, row Memories with clips', 10
)
MEMORY_SPEECH_AUDIBLE = Threshold(
    'clip_speech_momentary_lufs', '>=', -50.0, f'{_SRC}, row Memories with clips', 10
)
MEMORY_EXCLUDED_CLIPS = Threshold(
    'clips_of_excluded_persons', '==', 0, f'{_SRC}, row Memories with clips'
)
# Storage
STORAGE_BAR_VS_WALK = Threshold(
    'storage_bar_error_vs_walk', '<=', 0.01, f'{_SRC}, row Storage bars'
)
STORAGE_FREE_VS_DF = Threshold('free_space_error_vs_df', '<=', 0.01, f'{_SRC}, row Storage bars')
STORAGE_BUCKET_NOT_UNKNOWN = Threshold(
    'bucket_roots_not_saying_not_known', '==', 0, f'{_SRC}, row Storage bars'
)

# Every registered bar, in the chapter's row order: ``--bars`` prints them before anything is scored.
BARS: tuple[Threshold, ...] = (
    INGEST_FAILED_FILES,
    INGEST_INCOMPLETE_ITEMS,
    INGEST_RESCAN_NEW_ITEMS,
    INGEST_TOMBSTONES_REGISTERED,
    INGEST_REFUSAL_CODE_WRONG,
    INGEST_LIVE_PAIRS_MISSING,
    DECODE_RATIO,
    SAMPLE_RATIO,
    END_TO_END_RATIO,
    VIDEO_MIN_PER_WALL_MIN,
    HOST_FRAME_BYTES,
    POSTER_MISSING,
    POSTER_SSIM,
    POSTER_LUMA_MIN,
    POSTER_LUMA_MAX,
    STORYBOARD_TILES_WRONG,
    STORYBOARD_CUES_OUTSIDE,
    MOMENT_RECALL_RATIO,
    MOMENT_IN_SPAN,
    TEXT_FOUND_AT_MOMENT,
    PEOPLE_PURITY,
    PEOPLE_APPEARANCES,
    PEOPLE_JOIN,
    PEOPLE_COUNT_MISMATCH,
    EXCLUSION_HIDE_LEAKS,
    EXCLUSION_BLOCK_LEAKS,
    EXCLUSION_UNTRACKED_ELIGIBLE,
    EXCLUSION_LOCKED_LEAKS,
    CAPTION_CUE_MISMATCHES,
    CAPTION_WORDS_FOUND,
    PLAYBACK_MODE_WRONG,
    PLAYBACK_NOT_SDR,
    HOVER_MAX_SECONDS,
    HOVER_MAX_PIXELS,
    HOVER_AUDIO_STREAMS,
    MOTION_REFUSAL_WRONG,
    MOTION_GOOD_NOT_PLAYING,
    MOTION_WRONG_PAIRS,
    TRIM_SPAN_WRONG,
    TRIM_COPY_FRAMES_OFF,
    TRIM_ORIGINAL_CHANGED,
    TRIM_LOST_AFTER_RESCAN,
    HIGHLIGHT_GOOD,
    HIGHLIGHT_EXCLUDED_PERSON,
    MEMORY_CLIP_SSIM,
    MEMORY_MUSIC_BELOW_SPEECH_DB,
    MEMORY_SPEECH_AUDIBLE,
    MEMORY_EXCLUDED_CLIPS,
    STORAGE_BAR_VS_WALK,
    STORAGE_FREE_VS_DF,
    STORAGE_BUCKET_NOT_UNKNOWN,
)

# --- judgements of the kit that the chapter leaves open (registered here; they are not bars) ----------

LOAD_AVERAGE_MAX = 2.0  # a timing taken above this 1-minute load average is void; the gate runs under oplock exclusive
TIMING_REPETITIONS = 3
STORYBOARD_EVERY_S = (
    2.0  # INTERFACE D5: one tile every 2 s, at most 200 tiles, packed 10 x 10 per sheet
)
STORYBOARD_MAX_TILES = 200
STORYBOARD_SHEET_COLUMNS = 10
STORYBOARD_SHEET_ROWS = 10
DECODE_CLASSES = ('h264_1080p', 'hevc_4k_10bit', 'av1')  # the codec classes of the decode row
SPEED_CLASS = 'h264_1080p'  # the floor and the end-to-end rate are measured on 1080p30 H.264
JOB_TIMEOUT_S = 7200.0

# "to confirm from MS14": the coordinator sets this True, and the value of VIDEO_MIN_PER_WALL_MIN, by a change note.
FLOOR_CONFIRMED_FROM_MS14 = False


def require_confirmed_floor() -> None:
    """Stop before any speed scoring while the floor is not confirmed from MS14 (exit 8)."""
    if not FLOOR_CONFIRMED_FROM_MS14:
        refuse(
            'the video-minutes-per-wall-minute floor is not confirmed from MS14: '
            'the coordinator writes its value by a change note before any scoring'
        )


# --- the speed formulas -----------------------------------------------------------------------------


def ratio(value: float, reference: float) -> float | None:
    """``value / reference``; ``None`` when the reference is not positive (nothing to compare with)."""
    return value / reference if reference > 0 else None


def predicted_rate(
    decoded_per_video_s: float, decode_rate: float, sampled_per_video_s: float, sample_rate: float
) -> float:
    """Video seconds per wall second the two measured rates predict:
    ``1 / (decoded_frames / decode_rate + sampled_frames / sample_rate)`` per video second."""
    return 1.0 / (decoded_per_video_s / decode_rate + sampled_per_video_s / sample_rate)


def video_minutes_per_wall_minute(video_s: float, wall_s: float) -> float:
    """Video minutes per wall minute: the same number as video seconds per wall second."""
    return video_s / wall_s


# --- verdicts ---------------------------------------------------------------------------------------


def _passes(op: Op, value: float, bar: float) -> bool:
    if op == '>=':
        return value >= bar
    if op == '<=':
        return value <= bar
    return value == bar


def judge_threshold(
    th: Threshold, value: float | None, n: int | None = None, **facts: Any
) -> dict[str, Any]:
    """One check row: the verdict of ``value`` against ``th``; ``n`` is the sample size when it matters."""
    row: dict[str, Any] = {
        'bar': th.name,
        'op': th.op,
        'threshold': th.bar,
        'source': th.source,
        'value': value,
        'n': n,
        **facts,
    }
    if value is None:
        row['verdict'] = 'not_measured'
    elif n is not None and n < th.min_n:
        row['verdict'] = 'too_few'
    else:
        row['verdict'] = 'pass' if _passes(th.op, value, th.bar) else 'fail'
    return row


def judge_rate(th: Threshold, k: int, n: int, **facts: Any) -> dict[str, Any]:
    """A rate bar: ``k`` of ``n``; the Clopper-Pearson bounds are reported, the point estimate judges."""
    stats = rate(k, n)
    return judge_threshold(
        th, stats['rate'], n, k=k, lower95=stats['lower95'], upper95=stats['upper95'], **facts
    )


def void_under_load(row: dict[str, Any], load_average: float) -> dict[str, Any]:
    """A timing row taken above ``LOAD_AVERAGE_MAX`` is void, whatever its verdict: the host was not alone."""
    out = {**row, 'load_average': load_average}
    if load_average > LOAD_AVERAGE_MAX:
        out['verdict'] = 'void'
        out['note'] = 'void, re-run alone'
    return out


def median_of(values: list[float]) -> float:
    return float(statistics.median(values))


def row_exit_code(rows: list[dict[str, Any]]) -> int:
    """1 when any bar was missed; else 3 when any check is incomplete (too few, void, not measured); else 0."""
    verdicts = {r['verdict'] for r in rows}
    if 'fail' in verdicts:
        return EXIT_BARS_MISSED
    if verdicts & {'too_few', 'void', 'not_measured'}:
        return EXIT_TOO_FEW
    return 0


# --- the wire names the rows read ------------------------------------------------------------------
# Routes of chapters/14_lanes/INTERFACE.md section 11 and the models of section 12, read from the source
# or the contract where they exist today. A name the wire-model lane has not written yet is listed in NAMES_TO_CONFIRM;
# ``--check-names`` compares each against contracts/openapi/curation.json, so a rename is a red, not a skip.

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


# --- set V's manifest ------------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoFile:
    """One entry of the manifest: the keys the kit reads (DV14's manifest carries them)."""

    id: str
    file: str
    kind: str  # clip, crafted_bad, tombstone, live_still, ...
    codec_class: str
    duration_s: float
    refusal_code: str | None = None  # crafted_bad: the code the file is refused with
    live_clip: str | None = None  # live_still: the file name of its clip
    container: str = 'mp4'
    fps: float = 30.0
    caption_truth: tuple[tuple[str, str], ...] = ()  # (source, SubRip file) of each caption source

    @property
    def name(self) -> str:
        return Path(self.file).name


@dataclass(frozen=True)
class SetV:
    root: Path
    files: list[VideoFile]

    def of_kind(self, kind: str) -> list[VideoFile]:
        return [f for f in self.files if f.kind == kind]


_REQUIRED = ('id', 'file', 'kind', 'codec_class', 'duration_s')


def load_set_v(path: Path) -> SetV:
    """Read and check set V's manifest; a missing key stops the run (exit 8) naming it."""
    data = json.loads(path.read_text())
    files = []
    for entry in data.get('files', []):
        for key in _REQUIRED:
            if key not in entry:
                refuse(
                    f'{path}: a manifest entry has no "{key}" (the keys the kit reads: {_REQUIRED})'
                )
        files.append(
            VideoFile(
                id=entry['id'],
                file=entry['file'],
                kind=entry['kind'],
                codec_class=entry['codec_class'],
                duration_s=float(entry['duration_s']),
                refusal_code=entry.get('refusal_code'),
                live_clip=entry.get('live_clip'),
                container=entry.get('container', 'mp4'),
                fps=float(entry.get('fps', 30.0)),
                caption_truth=tuple((c[0], c[1]) for c in entry.get('caption_truth', [])),
            )
        )
    return SetV(root=Path(data.get('root', path.parent)), files=files)


# --- the run context -------------------------------------------------------------------------------


class Fetcher(Protocol):
    """What the API serves that is not JSON, and the engine's metrics text; paths are project-relative."""

    def get_text(self, path: str) -> str: ...
    def get_file(self, path: str, dest: Path) -> Path: ...
    def get_url_text(self, url: str) -> str: ...


class HttpFetcher:
    """``Fetcher`` over HTTP with a timeout on every call."""

    def __init__(self, base_url: str, project: str, timeout: float = 60.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)
        self._prefix = f'{API_PREFIX}/projects/{project}'

    def _path(self, path: str) -> str:
        return (
            path if path.startswith(API_PREFIX) else self._prefix + path
        )  # a served url is absolute

    def get_text(self, path: str) -> str:
        r = self._client.get(self._path(path))
        r.raise_for_status()
        return r.text

    def get_file(self, path: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._client.stream('GET', self._path(path)) as r, dest.open('wb') as out:
            r.raise_for_status()
            for chunk in r.iter_bytes():
                out.write(chunk)
        return dest

    def get_url_text(self, url: str) -> str:
        r = httpx.get(url, timeout=self._client.timeout)
        r.raise_for_status()
        return r.text


Cue = tuple[str, int, int, int, int]  # sheet, x, y, w, h


@dataclass
class Ctx:
    """Everything a row reads; the clock, the load and the ffmpeg steps are injectable for tests."""

    api: Any
    fetch: Fetcher
    set_v: SetV | None
    work: Path
    ffmpeg: str = 'ffmpeg'
    timing: bool = False
    measurements: dict[str, Any] = field(default_factory=dict)
    engine_metrics_url: str | None = None
    rescan: Callable[[], None] | None = None
    clock: Callable[[], float] = time.monotonic
    load_average: Callable[[], float] = lambda: os.getloadavg()[0]
    frame_checks: Callable[[Path, Path, float], tuple[float | None, float | None]] | None = None
    storyboard_cues: Callable[[str], list[Cue]] | None = None
    sleep: Callable[[float], None] = time.sleep
    project: str = ''
    ingest_root: str | None = None
    run_ffmpeg: Callable[[list[str]], None] | None = None
    answers: Path | None = None
    store_root: Path | None = None
    truth: Path | None = None
    ref_api: Any = None
    reference_map: Path | None = None
    vtt_cues: Callable[[str], list[SrtCue]] | None = None
    srt_cues: Callable[[Path], list[SrtCue]] | None = None

    def need_set_v(self) -> SetV:
        if self.set_v is None:
            refuse('this row needs --set-v (the manifest of video set V)')
        return self.set_v


# --- reading the library ---------------------------------------------------------------------------


def library_tiles(api: Api) -> list[dict[str, Any]]:
    """Every tile of the library, bucket by bucket (the timeline's own paging)."""
    buckets = api.get(ROUTE_BUCKETS)
    keys = [b['key'] for b in buckets['buckets']]
    if buckets.get('undated_count'):
        keys.append('undated')
    tiles: list[dict[str, Any]] = []
    for key in keys:
        tiles.extend(paged(api, ROUTE_TIMELINE, 'photos', bucket=key))
    return tiles


@dataclass(frozen=True)
class Item:
    """A registered item: its tile, the manifest-facing file name and (for a video) its detail."""

    image_id: str
    name: str
    tile: dict[str, Any]
    detail: dict[str, Any]


def library_items(api: Api, tiles: list[dict[str, Any]]) -> dict[str, Item]:
    """The items by file name; a video's detail is read from the video route, a photo's from the photo route."""
    items: dict[str, Item] = {}
    for tile in tiles:
        route = ROUTE_VIDEO if tile.get('media_kind') == 'video' else ROUTE_PHOTO
        detail = api.get(route.format(tile['image_id']))
        items[detail['file_name']] = Item(tile['image_id'], detail['file_name'], tile, detail)
    return items


def video_count(tiles: list[dict[str, Any]]) -> int:
    return sum(1 for t in tiles if t.get('media_kind') == 'video')


# --- row: ingest ------------------------------------------------------------------------------------


def row_ingest(ctx: Ctx) -> list[dict[str, Any]]:
    """Every file of set V registered with its date, length and poster; crafted files refused with their
    code; erased videos absent; a re-scan registers nothing twice; a Live still carries its clip."""
    set_v = ctx.need_set_v()
    tiles = library_tiles(ctx.api)
    items = library_items(ctx.api, tiles)
    clips = set_v.of_kind('clip')
    missing = [f.name for f in clips if f.name not in items]
    incomplete = [
        f.name for f in clips if f.name in items and not _has_date_length_poster(items[f.name])
    ]
    crafted = set_v.of_kind('crafted_bad')
    wrong_code = [
        f.name
        for f in crafted
        if f.name not in items
        or items[f.name].detail.get('analysis', {}).get('refusal') != f.refusal_code
    ]
    erased = [f.name for f in set_v.of_kind('tombstone') if f.name in items]
    lives = set_v.of_kind('live_still')
    no_clip = [
        f.name for f in lives if f.name not in items or not items[f.name].tile.get('motion_url')
    ]
    rows = [
        judge_threshold(INGEST_FAILED_FILES, len(missing), len(clips), files=missing[:10]),
        judge_threshold(
            INGEST_INCOMPLETE_ITEMS, len(incomplete), len(clips), files=incomplete[:10]
        ),
        judge_threshold(
            INGEST_REFUSAL_CODE_WRONG, len(wrong_code), len(crafted), files=wrong_code[:10]
        ),
        judge_threshold(INGEST_TOMBSTONES_REGISTERED, len(erased), files=erased[:10]),
        judge_threshold(INGEST_LIVE_PAIRS_MISSING, len(no_clip), len(lives), files=no_clip[:10]),
    ]
    rows.append(_rescan_row(ctx, video_count(tiles)))
    return rows


def _has_date_length_poster(item: Item) -> bool:
    return bool(
        item.tile.get('taken_local')
        and item.tile.get('duration_s') is not None
        and item.detail.get('poster_url')
    )


def _rescan_row(ctx: Ctx, before: int) -> dict[str, Any]:
    if ctx.rescan is None:
        return judge_threshold(
            INGEST_RESCAN_NEW_ITEMS, None, note='no --set-root: the re-scan was not run'
        )
    ctx.rescan()
    after = video_count(library_tiles(ctx.api))
    return judge_threshold(INGEST_RESCAN_NEW_ITEMS, after - before, before=before, after=after)


# --- row: poster and storyboard ---------------------------------------------------------------------


def expected_tiles(duration_s: float) -> int:
    """``min(200, ceil(duration / 2))`` tiles (at least one)."""
    return max(1, min(STORYBOARD_MAX_TILES, math.ceil(duration_s / STORYBOARD_EVERY_S)))


def parse_xywh(cue_text: str) -> Cue | None:
    """``sheet#xywh=x,y,w,h`` of a storyboard cue payload; ``None`` for any other shape."""
    sheet, sep, frag = cue_text.strip().partition('#xywh=')
    parts = frag.split(',')
    if not sep or not sheet or len(parts) != 4 or not all(p.isdigit() for p in parts):
        return None
    x, y, w, h = (int(p) for p in parts)
    return (sheet, x, y, w, h)


def cue_inside_sheet(x: int, y: int, w: int, h: int) -> bool:
    """A tile of a 10 x 10 sheet: positive size, on the tile grid, inside ``columns*w`` by ``rows*h``."""
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x % w or y % h:
        return False
    return x + w <= STORYBOARD_SHEET_COLUMNS * w and y + h <= STORYBOARD_SHEET_ROWS * h


def check_storyboard(duration_s: float, cues: list[Cue]) -> tuple[bool, int]:
    """(tile count right, cues outside their sheet) of one video's storyboard."""
    outside = sum(1 for _, x, y, w, h in cues if not cue_inside_sheet(x, y, w, h))
    return (len(cues) == expected_tiles(duration_s), outside)


def read_storyboard_cues(text: str) -> list[Cue]:
    """The cues of a storyboard WebVTT, parsed by webvtt-py (https://github.com/glut23/webvtt-py)."""
    try:
        import webvtt
    except ModuleNotFoundError:
        refuse(
            'the poster row reads WebVTT with webvtt-py, which is not installed in this environment'
        )
    return [parse_xywh(c.text) or ('', -1, -1, 0, 0) for c in webvtt.from_string(text).captions]


def default_frame_checks(
    ctx: Ctx,
) -> Callable[[Path, Path, float], tuple[float | None, float | None]]:
    """(SSIM, mean luma) of a poster against the original's frame at ``t_s`` through the ffmpeg CLI."""

    def check(src: Path, poster: Path, t_s: float) -> tuple[float | None, float | None]:
        scratch = ctx.work / 'poster_check'
        scratch.mkdir(parents=True, exist_ok=True)
        ref, ssim_file, luma_file = scratch / 'ref.png', scratch / 'ssim.txt', scratch / 'luma.txt'
        rub.run_ffmpeg(ctx.ffmpeg, rub.reference_frame_argv(src, t_s, ref))
        rub.run_ffmpeg(ctx.ffmpeg, rub.ssim_argv(poster, ref, ssim_file))
        rub.run_ffmpeg(ctx.ffmpeg, rub.luma_argv(poster, luma_file))
        return rub.parse_ssim_all(ssim_file.read_text()), rub.parse_luma(luma_file.read_text())

    return check


def row_poster(ctx: Ctx) -> list[dict[str, Any]]:
    """Posters of the analysed videos (not blank, like their source frame) and their storyboards."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    checks = ctx.frame_checks or default_frame_checks(ctx)
    cues_of = ctx.storyboard_cues or read_storyboard_cues
    analysed = [
        (f, items[f.name])
        for f in set_v.of_kind('clip')
        if f.name in items and items[f.name].detail.get('analysis', {}).get('state') == 'done'
    ]
    no_poster: list[str] = []
    ssims: list[float] = []
    lumas: list[float] = []
    wrong_tiles: list[str] = []
    outside = 0
    for f, item in analysed:
        url = item.detail.get('poster_url')
        if not url:
            no_poster.append(f.name)
        else:
            poster = ctx.fetch.get_file(url, ctx.work / 'posters' / f'{f.id}.jpg')
            ssim, luma = checks(set_v.root / f.file, poster, item.detail['analysis']['poster_t_s'])
            ssims += [] if ssim is None else [ssim]
            lumas += [] if luma is None else [luma]
        tiles_ok, bad = check_storyboard(
            f.duration_s, cues_of(ctx.fetch.get_text(ROUTE_STORYBOARD.format(item.image_id)))
        )
        outside += bad
        if not tiles_ok:
            wrong_tiles.append(f.name)
    n = len(analysed)
    return [
        judge_threshold(POSTER_MISSING, len(no_poster), n, files=no_poster[:10]),
        judge_threshold(POSTER_SSIM, min(ssims) if ssims else None, len(ssims)),
        judge_threshold(POSTER_LUMA_MIN, min(lumas) if lumas else None, len(lumas)),
        judge_threshold(POSTER_LUMA_MAX, max(lumas) if lumas else None, len(lumas)),
        judge_threshold(STORYBOARD_TILES_WRONG, len(wrong_tiles), n, files=wrong_tiles[:10]),
        judge_threshold(STORYBOARD_CUES_OUTSIDE, outside, n),
    ]


# --- row: decode ------------------------------------------------------------------------------------


def row_decode(ctx: Ctx) -> list[dict[str, Any]]:
    """Engine decode-only frames per second against ffmpeg's NVDEC rate, per codec class, from the
    measurements of the engine's decode test and the baseline run (``--measurements``: ``decode`` entries with ``engine_fps`` and
    ``ffmpeg_fps`` lists, one value per repetition, and ``load_average``)."""
    entries = {e['codec_class']: e for e in ctx.measurements.get('decode', [])}
    rows = []
    for cls in DECODE_CLASSES:
        entry = entries.get(cls)
        if entry is None:
            rows.append(judge_threshold(DECODE_RATIO, None, codec_class=cls, note='no measurement'))
            continue
        engine, ffmpeg = entry['engine_fps'], entry['ffmpeg_fps']
        value = ratio(median_of(engine), median_of(ffmpeg))
        row = judge_threshold(
            DECODE_RATIO, value, codec_class=cls, repetitions=min(len(engine), len(ffmpeg))
        )
        if ctx.timing and row['repetitions'] < TIMING_REPETITIONS:
            row['verdict'] = 'too_few'
        rows.append(void_under_load(row, max(entry.get('load_average', [0.0]))))
    return rows


# --- row: speed -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Counters:
    """The engine's video counters at one moment."""

    decoded: float = 0.0
    sampled: float = 0.0
    decode_seconds: float = 0.0
    model_seconds: float = 0.0
    host_bytes: float = 0.0
    windows_gpu: float = 0.0
    windows_prepared: float = 0.0

    def minus(self, before: Counters) -> Counters:
        return Counters(*(a - b for a, b in zip(self._values(), before._values(), strict=True)))

    def _values(self) -> tuple[float, ...]:
        return (
            self.decoded, self.sampled, self.decode_seconds, self.model_seconds,
            self.host_bytes, self.windows_gpu, self.windows_prepared,
        )  # fmt: skip


def read_counters(text: str) -> Counters:
    """The video series of the engine's OpenMetrics text; a series never counted is 0."""
    totals: dict[tuple[str, str], float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            key = (sample.name, sample.labels.get('route', ''))
            totals[key] = totals.get(key, 0.0) + sample.value
    s = ENGINE_SERIES

    def get(name: str, route: str = '') -> float:
        return totals.get((f'{name}_total', route), 0.0)

    return Counters(
        decoded=get(s['decoded']),
        sampled=get(s['sampled']),
        decode_seconds=get(s['decode_seconds']),
        model_seconds=get(s['model_seconds']),
        host_bytes=get(s['host_bytes'], 'video_gpu'),
        windows_gpu=get(s['windows'], 'video_gpu'),
        windows_prepared=get(s['windows'], 'video_prepared'),
    )


def row_speed(ctx: Ctx) -> list[dict[str, Any]]:
    """Re-analyse the 1080p30 H.264 clips of set V (three repetitions with ``--timing``) and score the
    sampling speed against the photo engine's, the end-to-end rate against its prediction, the floor, and
    the zero-copy counter. The photo engine's rate comes from the same session's MS14 run (``--measurements``:
    ``photo.photos_per_s``)."""
    require_confirmed_floor()
    set_v = ctx.need_set_v()
    if ctx.engine_metrics_url is None:
        refuse('the speed row needs --engine-metrics (the engine metrics URL)')
    names = {f.name: f for f in set_v.of_kind('clip') if f.codec_class == SPEED_CLASS}
    items = library_items(ctx.api, library_tiles(ctx.api))
    ids = [items[n].image_id for n in names if n in items]
    video_s = sum(names[n].duration_s for n in names if n in items)
    reps = [_speed_rep(ctx, ids, video_s) for _ in range(TIMING_REPETITIONS if ctx.timing else 1)]
    photo = ctx.measurements.get('photo', {}).get('photos_per_s')
    photo_rate = median_of(photo) if photo else None
    load = max(r['load'] for r in reps)
    gpu_windows = sum(r['counters'].windows_gpu for r in reps)
    prepared = sum(r['counters'].windows_prepared for r in reps)
    host_bytes = sum(r['counters'].host_bytes for r in reps)
    sample_ratios = [
        ratio(r['sample_rate'], photo_rate) if photo_rate and r['sample_rate'] else None
        for r in reps
    ]
    e2e = [ratio(r['measured'], r['predicted']) if r['predicted'] else None for r in reps]
    timing = [
        judge_threshold(
            SAMPLE_RATIO, _median_or_none(sample_ratios), videos=len(ids), repetitions=len(reps)
        ),
        judge_threshold(
            END_TO_END_RATIO, _median_or_none(e2e), videos=len(ids), repetitions=len(reps)
        ),
        judge_threshold(
            VIDEO_MIN_PER_WALL_MIN,
            median_of([video_minutes_per_wall_minute(video_s, r['wall']) for r in reps]),
            repetitions=len(reps),
        ),
    ]
    zero_copy = judge_threshold(
        HOST_FRAME_BYTES,
        host_bytes if gpu_windows else None,
        video_gpu_windows=int(gpu_windows),
        video_prepared_windows=int(prepared),
    )
    return [*(void_under_load(r, load) for r in timing), zero_copy]


def _median_or_none(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return median_of(known) if known else None


def _speed_rep(ctx: Ctx, image_ids: list[str], video_s: float) -> dict[str, Any]:
    """One re-analysis of the speed clips: wall time, load and the engine counters it moved."""
    assert ctx.engine_metrics_url is not None
    load = ctx.load_average()
    before = read_counters(ctx.fetch.get_url_text(ctx.engine_metrics_url))
    start = ctx.clock()
    ref = post_when_free(ctx.api, ROUTE_ANALYSE, {'image_ids': image_ids}, JOB_TIMEOUT_S)
    status = wait_job(ctx.api, ref['id'], JOB_TIMEOUT_S)
    wall = ctx.clock() - start
    if status != 'completed':
        refuse(f'the analysis job ended {status}: no speed can be scored')
    moved = read_counters(ctx.fetch.get_url_text(ctx.engine_metrics_url)).minus(before)
    decode_rate = moved.decoded / moved.decode_seconds if moved.decode_seconds else None
    sample_rate = moved.sampled / moved.model_seconds if moved.model_seconds else None
    predicted = (
        predicted_rate(moved.decoded / video_s, decode_rate, moved.sampled / video_s, sample_rate)
        if decode_rate and sample_rate and video_s
        else None
    )
    return {
        'load': load,
        'wall': wall,
        'counters': moved,
        'sample_rate': sample_rate,
        'predicted': predicted,
        'measured': video_s / wall if wall else None,
    }


# --- truth files, search and the helpers of the search, people, exclusion and caption rows -------------

MOMENT_SLACK_S = 2.0  # "with 2 s slack": a served moment may sit this far outside a judged span
TEXT_SLACK_S = 2.0  # "moment within 2 s"
CAPTION_TIME_TOLERANCE_S = 0.001  # "times within 1 ms"
MOMENT_RECALL_K = 10
SEARCH_LIMIT = 50  # tiles read from one search page
APPEARANCE_MIN_OVERLAP = (
    0.5  # a judged appearance is found when served spans cover this share of it
)
CAPTION_PROBE_WORDS = 3  # words per video that no other video's captions hold
CAPTION_PROBE_MIN_LENGTH = 5
EXCLUSION_QUERIES = 20  # judged queries searched under a rule


def overlap_s(a0: float, a1: float, b0: float, b1: float) -> float:
    """Seconds two spans share."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def in_span(t_s: float, spans: list[tuple[float, float]], slack_s: float) -> bool:
    """``t_s`` inside a span, or at most ``slack_s`` outside it."""
    return any(start - slack_s <= t_s <= end + slack_s for start, end in spans)


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    """Relevant items in the first ``k`` over ``min(len(relevant), k)``; ``None`` with nothing to find."""
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / min(len(relevant), k)


def mean_of(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def purity_counts(groups: dict[str, list[str | None]]) -> tuple[int, int]:
    """(spans of each person's majority judged label, labelled spans): purity is the first over the second.

    A span no judged appearance overlaps (``None``) is not counted: purity asks whether one person holds
    two judged people, not whether every span was judged."""
    majority = labelled = 0
    for labels in groups.values():
        known = [x for x in labels if x is not None]
        labelled += len(known)
        majority += max((known.count(x) for x in set(known)), default=0)
    return majority, labelled


def label_of_span(start: float, end: float, judged: list[dict[str, Any]]) -> str | None:
    """The judged person that shares most time with ``[start, end]`` (``None`` when none shares any)."""
    best, best_s = None, 0.0
    for row in judged:
        shared = overlap_s(start, end, row['start_s'], row['end_s'])
        if shared > best_s:
            best, best_s = row['label'], shared
    return best


def appearance_found(
    row: dict[str, Any], spans: list[tuple[str, float, float]], person: str | None = None
) -> bool:
    """A judged appearance is found when served spans (of ``person`` when given) cover enough of it."""
    shared = sum(
        overlap_s(s, e, row['start_s'], row['end_s'])
        for pid, s, e in spans
        if person in (None, pid)
    )
    return bool(shared >= APPEARANCE_MIN_OVERLAP * (row['end_s'] - row['start_s']))


def match_person(still_ids: set[str], photos_by_person: dict[str, set[str]]) -> str | None:
    """The person whose photos hold most of a judged person's stills (``None`` when none holds any)."""
    best, best_n = None, 0
    for pid, photos in photos_by_person.items():
        n = len(still_ids & photos)
        if n > best_n:
            best, best_n = pid, n
    return best


SrtCue = tuple[float, float, str]


def compare_cues(
    truth: list[SrtCue], served: list[SrtCue], tol_s: float = CAPTION_TIME_TOLERANCE_S
) -> int:
    """Cues of the source that the served track does not repeat: text exact, both times within ``tol_s``;
    cues missing or added count too."""
    bad = abs(len(truth) - len(served))
    for (t0, t1, text), (s0, s1, said) in zip(truth, served, strict=False):
        if text != said or abs(t0 - s0) > tol_s or abs(t1 - s1) > tol_s:
            bad += 1
    return bad


def probe_words(texts_by_video: dict[str, str]) -> dict[str, list[str]]:
    """Per video the words (``CAPTION_PROBE_WORDS`` of them, at least ``CAPTION_PROBE_MIN_LENGTH`` long)
    that occur in no other video's captions, so a search for the word has one right answer."""
    words = {
        v: {w for w in re.findall(r"[a-z']+", t.lower()) if len(w) >= CAPTION_PROBE_MIN_LENGTH}
        for v, t in texts_by_video.items()
    }
    out: dict[str, list[str]] = {}
    for video, mine in words.items():
        others = set().union(*(w for v, w in words.items() if v != video))
        out[video] = sorted(mine - others)[:CAPTION_PROBE_WORDS]
    return out


def load_truth(folder: Path | None, name: str, required: tuple[str, ...]) -> list[dict[str, Any]]:
    """The rows of ``<truth>/<name>.jsonl`` (DV14's judged truth); a missing file or key stops the run (exit 8)."""
    if folder is None:
        refuse(f'the {name} truth needs --truth (the judged truth folder of video set V)')
    path = folder / f'{name}.jsonl'
    if not path.is_file():
        refuse(f'{path} is missing: the judge has not written the {name} truth yet')
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        for key in required:
            if key not in row:
                refuse(f'{path}: a row has no "{key}" (the keys the kit reads: {required})')
    return rows


def search_tiles(api: Any, q: str) -> list[dict[str, Any]]:
    """The tiles of a library search, best first (photos and videos fused as the product ranks them)."""
    tiles: list[dict[str, Any]] = api.get(ROUTE_SEARCH, q=q, limit=SEARCH_LIMIT)['photos']
    return tiles


def ranked_names(tiles: list[dict[str, Any]], name_of: dict[str, str]) -> list[str]:
    """The distinct names of the tiles ``name_of`` knows, in rank order (a video once, at its best tile)."""
    seen: list[str] = []
    for tile in tiles:
        name = name_of.get(tile['image_id'])
        if name is not None and name not in seen:
            seen.append(name)
    return seen


def video_names(items: dict[str, Item]) -> dict[str, str]:
    """image id to file name, for the video items."""
    return {i.image_id: n for n, i in items.items() if i.tile.get('media_kind') == 'video'}


def reference_path_of(work: Path, project: str) -> Path:
    return work / f'reference_{project}.json'


def prepare_moments(ctx: Ctx) -> int:
    """Ingest the judged frames of set V as photos into this (reference) library and record which video
    each belongs to. The moment bar is a ratio to the score of the same queries over these photos."""
    frames = load_truth(ctx.truth, 'frames', ('video', 't_s', 'file'))
    if ctx.ingest_root is None:
        refuse('--prepare needs --ingest-root (the truth folder as the API sees it)')
    photos = [{'file': f['file'], 'video': f['video']} for f in frames]
    failed = ingest(ctx.api, photos, ctx.ingest_root, 'video_set_v_frames')
    reference_path_of(ctx.work, ctx.project).write_text(
        json.dumps({p['image_id']: p['video'] for p in photos if p.get('image_id')})
    )
    return report_ingest_failures(failed, len(photos))


# --- row: moments and text --------------------------------------------------------------------------


def row_moments(ctx: Ctx) -> list[dict[str, Any]]:
    """Recall at 10 over the judged queries against the photo reference library; the served moment inside
    a judged span (2 s slack) for the hits that are right."""
    queries = load_truth(ctx.truth, 'moments', ('query_id', 'query', 'spans'))
    names = video_names(library_items(ctx.api, library_tiles(ctx.api)))
    ref_names: dict[str, str] | None = (
        json.loads(ctx.reference_map.read_text()) if ctx.reference_map else None
    )
    video_recalls: list[float | None] = []
    ref_recalls: list[float | None] = []
    in_k = in_n = 0
    for q in queries:
        relevant = {sp['video'] for sp in q['spans']}
        tiles = search_tiles(ctx.api, q['query'])
        top = ranked_names(tiles, names)[:MOMENT_RECALL_K]
        video_recalls.append(recall_at_k(top, relevant, MOMENT_RECALL_K))
        if ref_names is not None:
            ref_top = ranked_names(search_tiles(ctx.ref_api, q['query']), ref_names)[
                :MOMENT_RECALL_K
            ]
            ref_recalls.append(recall_at_k(ref_top, relevant, MOMENT_RECALL_K))
        for tile in tiles:
            video, moment = names.get(tile['image_id']), tile.get('moment')
            if video in relevant and video in top and moment:
                spans = [(sp['start_s'], sp['end_s']) for sp in q['spans'] if sp['video'] == video]
                in_n += 1
                in_k += in_span(moment['t_s'], spans, MOMENT_SLACK_S)
    mean_video, mean_ref = mean_of(video_recalls), mean_of(ref_recalls)
    ref_ratio = (
        ratio(mean_video, mean_ref) if mean_video is not None and mean_ref is not None else None
    )
    n = sum(1 for r in video_recalls if r is not None)
    return [
        judge_threshold(
            MOMENT_RECALL_RATIO, ref_ratio, n, video_recall10=mean_video, reference_recall10=mean_ref,
            note=None if ref_names is not None else 'no reference library: run --prepare, then --reference-project',
        ),
        judge_rate(MOMENT_IN_SPAN, in_k, in_n),
    ]  # fmt: skip


def row_text(ctx: Ctx) -> list[dict[str, Any]]:
    """Planted strings found by text search: the video in the first 10 with its moment within 2 s."""
    planted = load_truth(ctx.truth, 'text', ('video', 'string', 'start_s', 'end_s'))
    names = video_names(library_items(ctx.api, library_tiles(ctx.api)))
    found = anywhere = 0
    for row in planted:
        tiles = search_tiles(ctx.api, row['string'])
        hits = [t for t in tiles[:MOMENT_RECALL_K] if names.get(t['image_id']) == row['video']]
        anywhere += bool(hits)
        found += any(
            t.get('moment')
            and in_span(t['moment']['t_s'], [(row['start_s'], row['end_s'])], TEXT_SLACK_S)
            for t in hits
        )
    return [judge_rate(TEXT_FOUND_AT_MOMENT, found, len(planted), found_any_moment=anywhere)]


# --- row: people ------------------------------------------------------------------------------------


def served_spans(api: Any, image_id: str) -> list[tuple[str, float, float]]:
    """(person id, start, end) of every span the people route serves for a video."""
    body = api.get(ROUTE_VIDEO_PEOPLE.format(image_id))
    return [(p['person_id'], s['start_s'], s['end_s']) for p in body['people'] for s in p['spans']]


def persons_of_stills(
    api: Any, items: dict[str, Item], judged: list[dict[str, Any]]
) -> dict[str, str]:
    """label to person id: the person whose photos hold the stills the truth names for that label."""
    still_ids: dict[str, set[str]] = {}
    for row in judged:
        for name in row.get('stills', []):
            if name in items:
                still_ids.setdefault(row['label'], set()).add(items[name].image_id)
    photos = {
        p['person_id']: {
            t['image_id'] for t in paged(api, ROUTE_PERSON_PHOTOS.format(p['person_id']), 'photos')
        }
        for p in paged(api, ROUTE_PEOPLE, 'people')
    }
    matched = {label: match_person(ids, photos) for label, ids in still_ids.items()}
    return {label: pid for label, pid in matched.items() if pid is not None}


def row_people(ctx: Ctx) -> list[dict[str, Any]]:
    """Purity of persons over their video spans, judged appearances found, tracks joining the person of
    the same actor's stills, and each such person's face count equal to stills plus exemplars."""
    judged = load_truth(ctx.truth, 'people', ('video', 'label', 'start_s', 'end_s', 'live_action'))
    items = library_items(ctx.api, library_tiles(ctx.api))
    person_of = persons_of_stills(ctx.api, items, judged)
    served: dict[str, list[tuple[str, float, float]]] = {
        v: served_spans(ctx.api, items[v].image_id)
        for v in {r['video'] for r in judged}
        if v in items
    }
    groups: dict[str, list[str | None]] = {}
    for video, spans in served.items():
        rows = [r for r in judged if r['video'] == video]
        for pid, start, end in spans:
            groups.setdefault(pid, []).append(label_of_span(start, end, rows))
    live = [r for r in judged if r['live_action'] and r['video'] in served]
    found = sum(appearance_found(r, served[r['video']]) for r in live)
    joinable = [r for r in live if r['label'] in person_of]
    joined = sum(appearance_found(r, served[r['video']], person_of[r['label']]) for r in joinable)
    majority, labelled = purity_counts(groups)
    mismatched = _face_count_mismatches(ctx.api, person_of, served)
    return [
        judge_threshold(PEOPLE_PURITY, majority / labelled if labelled else None, labelled),
        judge_rate(PEOPLE_APPEARANCES, found, len(live)),
        judge_rate(PEOPLE_JOIN, joined, len(joinable)),
        judge_threshold(PEOPLE_COUNT_MISMATCH, len(mismatched), len(person_of), persons=mismatched[:10]),
    ]  # fmt: skip


def _face_count_mismatches(
    api: Any,
    person_of: dict[str, str],
    served: dict[str, list[tuple[str, float, float]]],
) -> list[str]:
    """Persons whose served face count is not their still photos plus one exemplar per video span."""
    bad = []
    for label, pid in person_of.items():
        photos = list(paged(api, ROUTE_PERSON_PHOTOS.format(pid), 'photos'))
        stills = sum(1 for t in photos if t.get('media_kind') != 'video')
        exemplars = sum(1 for spans in served.values() for p, _, _ in spans if p == pid)
        if api.get(ROUTE_PERSON.format(pid))['face_count'] != stills + exemplars:
            bad.append(label)
    return bad


# --- row: exclusion ---------------------------------------------------------------------------------


def _leaks(names_seen: set[str], truth_videos: set[str]) -> int:
    return len(names_seen & truth_videos)


def _tile_names(tiles: list[dict[str, Any]], names: dict[str, str]) -> set[str]:
    return {names[t['image_id']] for t in tiles if t['image_id'] in names}


def _view_names(ctx: Ctx, names: dict[str, str], queries: list[str]) -> tuple[set[str], int]:
    """The videos any view still shows under a rule: timeline, the judged searches, every person's list."""
    api = ctx.api
    seen = _tile_names(library_tiles(api), names)
    inspected = len(seen)
    for q in queries:
        seen |= _tile_names(search_tiles(api, q), names)
    for p in paged(api, ROUTE_PEOPLE, 'people'):
        seen |= _tile_names(
            list(paged(api, ROUTE_PERSON_PHOTOS.format(p['person_id']), 'photos')), names
        )
    return seen, inspected


def _created_names(
    ctx: Ctx, items: dict[str, Item], names: dict[str, str]
) -> tuple[set[str], int, list[str]]:
    """The videos memories (their timelines and clips) and highlights hold, how many shots were read, and
    the videos used there that are not analysed."""
    api = ctx.api
    seen: set[str] = set()
    unanalysed: list[str] = []
    shots = 0
    for card in paged(api, ROUTE_MEMORIES, 'memories'):
        for shot in api.get(ROUTE_MEMORY_TIMELINE.format(card['memory_id']))['timeline']['items']:
            shots += 1
            name = names.get(shot['image_id'])
            if name is not None:
                seen.add(name)
                if items[name].detail.get('analysis', {}).get('state') != 'done':
                    unanalysed.append(name)
    return seen, shots, unanalysed


def row_exclusion(ctx: Ctx) -> list[dict[str, Any]]:
    """One person excluded at ``hide`` then ``block``: no video of theirs in the views (hide) or in a created
    output (both levels); a video not yet analysed is not in one while the rule exists."""
    judged = load_truth(ctx.truth, 'people', ('video', 'label', 'start_s', 'end_s', 'live_action'))
    queries = [
        q['query'] for q in load_truth(ctx.truth, 'moments', ('query_id', 'query', 'spans'))
    ][:EXCLUSION_QUERIES]
    items = library_items(ctx.api, library_tiles(ctx.api))
    names = video_names(items)
    person_of = persons_of_stills(ctx.api, items, judged)
    if not person_of:
        refuse('no judged person has stills the library groups into a person: nothing to exclude')
    label, person = sorted(person_of.items())[0]
    truth_videos = {r['video'] for r in judged if r['label'] == label}
    created = ctx.api.post(
        ROUTE_EXCLUSIONS,
        {'subject_kind': 'person', 'subject': {'person_id': person}, 'level': 'hide'},
    )
    rule = created['rule']
    try:
        if created.get('sweep_job_id'):
            wait_job(ctx.api, created['sweep_job_id'], JOB_TIMEOUT_S)
        view, inspected = _view_names(ctx, names, queries)
        hide_made, hide_shots, hide_unanalysed = _created_names(ctx, items, names)
        blocked = ctx.api.patch(
            ROUTE_EXCLUSION.format(rule['rule_id']),
            {'level': 'block', 'expected_revision': rule['revision']},
        )
        block_made, block_shots, block_unanalysed = _created_names(ctx, items, names)
    finally:
        latest = ctx.api.get(ROUTE_EXCLUSION.format(rule['rule_id']))
        ctx.api.patch(
            ROUTE_EXCLUSION.format(rule['rule_id']),
            {'enabled': False, 'expected_revision': latest['revision']},
        )
    created_leaks = _leaks(hide_made, truth_videos) + _leaks(block_made, truth_videos)
    shots = hide_shots + block_shots
    return [
        judge_threshold(EXCLUSION_HIDE_LEAKS, _leaks(view, truth_videos), inspected, label_videos=len(truth_videos)),
        judge_threshold(EXCLUSION_BLOCK_LEAKS, created_leaks, shots, level_after_patch=blocked['level']),
        judge_threshold(EXCLUSION_UNTRACKED_ELIGIBLE, len(hide_unanalysed) + len(block_unanalysed), shots),
        judge_threshold(
            EXCLUSION_LOCKED_LEAKS, None, note='the locked-video state is not served by a route this kit reads'
        ),
    ]  # fmt: skip


# --- row: captions ----------------------------------------------------------------------------------


def _webvtt() -> Any:
    try:
        import webvtt
    except ModuleNotFoundError:
        refuse(
            'the captions row reads WebVTT and SubRip with webvtt-py, which is not installed in this environment'
        )
    return webvtt


def _cues(document: Any) -> list[SrtCue]:
    """(start, end, text) of each caption of a webvtt-py document; times in seconds from the millisecond fields."""
    return [
        (c.start_in_milliseconds / 1000, c.end_in_milliseconds / 1000, c.text)
        for c in document.captions
    ]


def vtt_cues(text: str) -> list[SrtCue]:
    """Cues of a WebVTT text (webvtt-py 0.8.0 ``from_string``; the whole-second ``*_in_seconds`` drop the
    fractions, so the millisecond fields are read)."""
    return _cues(_webvtt().from_string(text))


def srt_cues(path: Path) -> list[SrtCue]:
    """Cues of a SubRip file (webvtt-py ``from_srt``)."""
    return _cues(_webvtt().from_srt(str(path)))


def row_captions(ctx: Ctx) -> list[dict[str, Any]]:
    """Every caption source of set V served as WebVTT whose cues equal the source, and its words searchable."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    read_vtt, read_srt = ctx.vtt_cues or vtt_cues, ctx.srt_cues or srt_cues
    bad = compared = 0
    texts: dict[str, str] = {}
    for f in set_v.of_kind('clip'):
        if not f.caption_truth or f.name not in items:
            continue
        item = items[f.name]
        tracks = item.detail.get('captions', [])
        for source, srt_file in f.caption_truth:
            truth = read_srt(set_v.root / srt_file)
            track = next((t for t in tracks if t.get('source') == source), None)
            served = (
                read_vtt(
                    ctx.fetch.get_text(ROUTE_CAPTION.format(item.image_id, track['caption_id']))
                )
                if track
                else []
            )
            bad += compare_cues(truth, served)
            compared += len(truth)
            texts[f.name] = texts.get(f.name, '') + ' ' + ' '.join(t for _, _, t in truth)
    found = probed = 0
    for video, words in probe_words(texts).items():
        for word in words:
            probed += 1
            found += (
                video
                in ranked_names(search_tiles(ctx.api, word), video_names(items))[:MOMENT_RECALL_K]
            )
    return [
        judge_threshold(CAPTION_CUE_MISMATCHES, bad, compared),
        judge_rate(CAPTION_WORDS_FOUND, found, probed),
    ]


# --- constants and helpers of the playback, motion, trim and storage rows --------------------------------

PLAYBACK_POLL_S = 2.0
PLAYBACK_TIMEOUT_S = 900.0
PREVIEW_SAMPLE = 10  # hover previews fetched and probed
BROWSER_CONTAINERS = frozenset({'mp4', 'm4v', 'webm'})  # containers a browser opens without a remux
SDR_CLASSES = ('prores', 'hevc_hdr10', 'hevc_hlg')  # codec classes a transcode must bring to SDR
TRIM_FROM, TRIM_TO = 0.1, 0.4  # the trim of the row: 10 % to 40 % of the clip
TRIM_FILES = 3


@dataclass(frozen=True)
class Profile:
    """A browser as the player reports it: the codec families it decodes natively."""

    name: str
    decodes: frozenset[str]


# Registered from the MDN web video codec guide (read 1 December 2026): H.264 and VP9 in all three; AV1 in
# Chrome and Firefox, in Safari only on hardware that decodes it (left out: the profile is the common case);
# HEVC in Chrome with a hardware decoder, in Safari, and in Firefox only on recent builds (left out: the
# profile is the one that sends a HEVC file to a transcode).
PROFILES = (
    Profile('chrome', frozenset({'h264', 'hevc', 'vp9', 'av1'})),
    Profile('firefox', frozenset({'h264', 'vp9', 'av1'})),
    Profile('safari', frozenset({'h264', 'hevc', 'vp9'})),
)
_FAMILY_OF_PREFIX = {
    'avc1': 'h264',
    'avc3': 'h264',
    'hvc1': 'hevc',
    'hev1': 'hevc',
    'av01': 'av1',
    'vp09': 'vp9',
}


def codec_family(codec_class: str) -> str:
    """The codec family of a set V codec class (``h264_1080p`` is h264, ``hevc_hlg`` is hevc, ...)."""
    return codec_class.split('_', maxsplit=1)[0]


def content_type_family(content_type: str) -> str | None:
    """The codec family a probe's ``video/mp4; codecs="hvc1...."`` names (``None`` when it names none)."""
    match = re.search(r'codecs="([^",.]+)', content_type)
    return _FAMILY_OF_PREFIX.get(match.group(1)) if match else None


def probe_support(profile: Profile, probe_types: list[dict[str, Any]]) -> list[str]:
    """The probe keys this browser says yes to: the codec of the probe's video string is one it decodes.

    The transcode probe is H.264 HLS: every profile plays it. A probe with no video string is left out
    (the player then relies on ``canPlayType`` alone, which a fixed profile cannot answer)."""
    keys = []
    for probe in probe_types:
        video = probe.get('video')
        family = content_type_family(video['content_type']) if video else None
        if family in profile.decodes:
            keys.append(probe['key'])
    return keys


def expected_mode(codec_class: str, container: str, profile: Profile) -> str:
    """What the decision table gives (Jellyfin's modes: direct play, direct stream, transcode): the file
    as it is when the browser decodes the codec and opens the container, a remux when only the container is
    the problem, a transcode when the codec is not decoded. ProRes is decoded by no browser."""
    if codec_family(codec_class) not in profile.decodes:
        return 'transcode'
    return 'direct' if container in BROWSER_CONTAINERS else 'remux'


def _playback_query(supported: list[str]) -> dict[str, Any]:
    return {'supported': supported, 'failed': []}


def wait_playback_ready(ctx: Ctx, image_id: str, supported: list[str]) -> dict[str, Any]:
    """Poll the playback plan until its state is ``ready`` or ``failed`` (bounded; ``PLAYBACK_TIMEOUT_S``)."""
    deadline = ctx.clock() + PLAYBACK_TIMEOUT_S
    plan: dict[str, Any] = ctx.api.get(
        ROUTE_PLAYBACK.format(image_id), **_playback_query(supported)
    )
    while plan['state'] not in ('ready', 'failed') and ctx.clock() < deadline:
        ctx.sleep(PLAYBACK_POLL_S)
        plan = ctx.api.get(ROUTE_PLAYBACK.format(image_id), **_playback_query(supported))
    return plan


def _sdr_fetch(ctx: Ctx, f: VideoFile, item: Item, supported: list[str]) -> bool | None:
    """Prepare a transcode, fetch its init segment and first segment, and read the colour tags (``None`` if
    the transcode never became ready)."""
    ctx.api.post(ROUTE_PLAYBACK.format(item.image_id), {'mode': 'transcode'})
    plan = wait_playback_ready(ctx, item.image_id, supported)
    if plan['state'] != 'ready':
        return None
    playlist = ctx.fetch.get_text(plan['url'])
    first = next(line for line in playlist.splitlines() if line and not line.startswith('#'))
    folder = ctx.work / 'sdr' / f.id
    init = ctx.fetch.get_file(ROUTE_HLS.format(item.image_id, 'init.mp4'), folder / 'init.mp4')
    seg = ctx.fetch.get_file(ROUTE_HLS.format(item.image_id, first), folder / first)
    whole = folder / 'first.mp4'
    whole.write_bytes(init.read_bytes() + seg.read_bytes())
    probe = rub.run_ffprobe(rub.ffprobe_of(ctx.ffmpeg), rub.colour_argv(whole))
    return rub.is_bt709(rub.parse_colour(probe))


def row_playback(ctx: Ctx) -> list[dict[str, Any]]:
    """The served mode of each codec class in each browser profile equals the decision table; a ProRes
    and an HDR file play after a transcode with SDR tags; a hover preview is at most 6 s, silent, 480 px."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    first_of_class: dict[str, VideoFile] = {}
    for f in set_v.of_kind('clip'):
        if f.name in items:
            first_of_class.setdefault(f.codec_class, f)
    wrong: list[str] = []
    checks = 0
    for cls, f in sorted(first_of_class.items()):
        item = items[f.name]
        for profile in PROFILES:
            supported = probe_support(profile, item.detail.get('probe_types', []))
            plan = ctx.api.get(ROUTE_PLAYBACK.format(item.image_id), **_playback_query(supported))
            checks += 1
            if plan['mode'] != expected_mode(cls, f.container, profile):
                wrong.append(f'{cls}/{profile.name}')
    sdr = [(f, items[f.name]) for cls, f in first_of_class.items() if cls in SDR_CLASSES]
    not_sdr = []
    unready = 0
    for f, item in sdr:
        supported = probe_support(PROFILES[1], item.detail.get('probe_types', []))
        verdict = _sdr_fetch(ctx, f, item, supported)
        if verdict is None:
            unready += 1
        elif not verdict:
            not_sdr.append(f.name)
    rows = [
        judge_threshold(PLAYBACK_MODE_WRONG, len(wrong), checks, cases=wrong[:10]),
        judge_threshold(
            PLAYBACK_NOT_SDR, len(not_sdr) + unready if sdr else None, len(sdr), not_sdr=not_sdr, never_ready=unready
        ),
    ]  # fmt: skip
    return [*rows, *_preview_rows(ctx, items)]


def _preview_rows(ctx: Ctx, items: dict[str, Item]) -> list[dict[str, Any]]:
    facts: list[dict[str, float | int | None]] = []
    for item in items.values():
        url = item.tile.get('preview_url')
        if url and len(facts) < PREVIEW_SAMPLE:
            path = ctx.fetch.get_file(url, ctx.work / 'previews' / f'{item.image_id}.mp4')
            facts.append(
                rub.parse_media(rub.run_ffprobe(rub.ffprobe_of(ctx.ffmpeg), rub.media_argv(path)))
            )
    if not facts:
        note = 'no video has a prepared hover preview yet'
        return [
            judge_threshold(th, None, note=note)
            for th in (HOVER_MAX_SECONDS, HOVER_MAX_PIXELS, HOVER_AUDIO_STREAMS)
        ]
    longest = max((x['duration_s'] or 0.0) for x in facts)
    widest = max((x['width_px'] or 0) for x in facts)
    with_sound = sum(1 for x in facts if x['audio_streams'])
    return [
        judge_threshold(HOVER_MAX_SECONDS, longest, len(facts)),
        judge_threshold(HOVER_MAX_PIXELS, float(widest), len(facts)),
        judge_threshold(HOVER_AUDIO_STREAMS, with_sound, len(facts)),
    ]  # fmt: skip


# --- row: motion ------------------------------------------------------------------------------------


def row_motion(ctx: Ctx) -> list[dict[str, Any]]:
    """Crafted range files refused with their code, good motion photos playing, no pairing of stem collisions."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    crafted = set_v.of_kind('motion_crafted')
    refused_wrong = [
        f.name
        for f in crafted
        if f.name not in items
        or items[f.name].detail.get('motion', {}).get('code') != f.refusal_code
    ]
    good = set_v.of_kind('motion_good')
    not_playing = [
        f.name
        for f in good
        if f.name not in items
        or ctx.api.get(
            ROUTE_MOTION_PLAYBACK.format(items[f.name].image_id), **_playback_query(['original'])
        )['mode']
        == 'none'
    ]
    collisions = set_v.of_kind('live_collision')
    wrong_pairs = [
        f.name for f in collisions if f.name in items and items[f.name].tile.get('motion_url')
    ]
    return [
        judge_threshold(MOTION_REFUSAL_WRONG, len(refused_wrong), len(crafted), files=refused_wrong[:10]),
        judge_threshold(MOTION_GOOD_NOT_PLAYING, len(not_playing), len(good), files=not_playing[:10]),
        judge_threshold(MOTION_WRONG_PAIRS, len(wrong_pairs), len(collisions), files=wrong_pairs[:10]),
    ]  # fmt: skip


# --- row: trim --------------------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    """SHA-256 of a file (hashlib ``file_digest``)."""
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def trim_span(duration_s: float) -> tuple[float, float]:
    """The span the row trims to: 10 % to 40 % of the clip, to the millisecond."""
    return (round(duration_s * TRIM_FROM, 3), round(duration_s * TRIM_TO, 3))


def span_equal(served: dict[str, Any] | None, start_s: float, end_s: float) -> bool:
    """A served trim equals the requested one (times within a millisecond)."""
    return bool(
        served
        and abs(served['start_s'] - start_s) <= CAPTION_TIME_TOLERANCE_S
        and abs(served['end_s'] - end_s) <= CAPTION_TIME_TOLERANCE_S
    )


def frames_off(duration_s: float, expected_s: float, fps: float) -> float:
    """How many frames a copy's length differs from the trim's."""
    return abs(duration_s - expected_s) * fps


def row_trim(ctx: Ctx) -> list[dict[str, Any]]:
    """Trim three clips, save a copy of each, hash the originals before and after, re-scan, read the trims."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    chosen = [f for f in set_v.of_kind('clip') if f.name in items][:TRIM_FILES]
    before = {f.name: sha256_of(set_v.root / f.file) for f in chosen}
    wrong: list[str] = []
    off: list[float] = []
    for f in chosen:
        item = items[f.name]
        start, end = trim_span(f.duration_s)
        revision = item.detail.get('trim', {}).get('revision', 0) if item.detail.get('trim') else 0
        edited = ctx.api.put(
            ROUTE_TRIM.format(item.image_id),
            {'start_s': start, 'end_s': end, 'expected_revision': revision},
        )
        if not span_equal(edited.get('trim'), start, end):
            wrong.append(f.name)
        off.append(_copy_error_frames(ctx, f, item, end - start))
    changed = [f.name for f in chosen if sha256_of(set_v.root / f.file) != before[f.name]]
    lost = _trims_lost_by_rescan(ctx, chosen, items)
    return [
        judge_threshold(TRIM_SPAN_WRONG, len(wrong), len(chosen), files=wrong),
        judge_threshold(TRIM_COPY_FRAMES_OFF, max(off) if off else None, len(off)),
        judge_threshold(TRIM_ORIGINAL_CHANGED, len(changed), len(chosen), files=changed),
        lost,
    ]  # fmt: skip


def _copy_error_frames(ctx: Ctx, f: VideoFile, item: Item, trim_s: float) -> float:
    ref = post_when_free(
        ctx.api, ROUTE_CLIP.format(item.image_id), {'source': 'trim'}, JOB_TIMEOUT_S
    )
    if wait_job(ctx.api, ref['id'], JOB_TIMEOUT_S) != 'completed':
        refuse(f'the clip job of {f.name} did not complete: no saved copy to measure')
    clip = ctx.api.get(ROUTE_CLIP.format(item.image_id))
    path = ctx.fetch.get_file(clip['file_url'], ctx.work / 'clips' / f'{f.id}.mp4')
    facts = rub.parse_media(rub.run_ffprobe(rub.ffprobe_of(ctx.ffmpeg), rub.media_argv(path)))
    return frames_off(float(facts['duration_s'] or 0.0), trim_s, f.fps)


def _trims_lost_by_rescan(
    ctx: Ctx, chosen: list[VideoFile], items: dict[str, Item]
) -> dict[str, Any]:
    if ctx.rescan is None:
        return judge_threshold(
            TRIM_LOST_AFTER_RESCAN, None, note='no --set-root: the re-scan was not run'
        )
    ctx.rescan()
    lost = []
    for f in chosen:
        start, end = trim_span(f.duration_s)
        if not span_equal(
            ctx.api.get(ROUTE_VIDEO.format(items[f.name].image_id)).get('trim'), start, end
        ):
            lost.append(f.name)
    return judge_threshold(TRIM_LOST_AFTER_RESCAN, len(lost), len(chosen), files=lost)


# --- row: storage -----------------------------------------------------------------------------------


def relative_error(served: float, walked: float) -> float:
    """``|served - walked| / walked`` (0 when both are 0, 1 when only the walk is empty)."""
    if walked == 0:
        return 0.0 if served == 0 else 1.0
    return abs(served - walked) / walked


def walk_bytes(root: Path, dirs: list[str]) -> int:
    """Bytes of the regular files under ``root/<dir>`` for each ``dir`` (symbolic links are not followed)."""
    total = 0
    for d in dirs:
        for folder, _, names in os.walk(root / d):
            total += sum(
                (Path(folder) / n).lstat().st_size
                for n in names
                if not (Path(folder) / n).is_symlink()
            )
    return total


def row_storage(ctx: Ctx) -> list[dict[str, Any]]:
    """Each served bar against a walk of the store by kind (``--store-root`` and ``--kind-dirs``), free
    space against ``df``, and a bucket root saying its size is not known. Also reports derived bytes per
    video hour and the database bytes per video hour the coordinator measured (``--measurements``)."""
    use = ctx.api.get(ROUTE_STORAGE)
    kind_dirs: dict[str, list[str]] = ctx.measurements.get('kind_dirs', {})
    root_paths: dict[str, str] = ctx.measurements.get('root_paths', {})
    roots = use['roots']
    local = [r for r in roots if r.get('kind') != 'bucket']
    errors = {
        f'{r["root_id"]}/{b["kind"]}': relative_error(
            b['size_bytes'], walk_bytes(ctx.store_root, kind_dirs[b['kind']])
        )
        for r in local
        for b in r['bars']
        if ctx.store_root and b['kind'] in kind_dirs
    }
    free_errors = {
        r['root_id']: relative_error(
            r['free_bytes'], shutil.disk_usage(root_paths[r['root_id']]).free
        )
        for r in local
        if r['root_id'] in root_paths and r.get('free_bytes') is not None
    }
    buckets = [r for r in roots if r.get('kind') == 'bucket']
    claimed = [r['root_id'] for r in buckets if r.get('free_bytes') is not None]
    hours = (
        sum(f.duration_s for f in ctx.need_set_v().of_kind('clip')) / 3600.0 if ctx.set_v else 0.0
    )
    derived = sum(b['size_bytes'] for r in local for b in r['bars'] if b['kind'] in DERIVED_KINDS)
    return [
        judge_threshold(STORAGE_BAR_VS_WALK, max(errors.values()) if errors else None, len(errors), errors=errors),
        judge_threshold(STORAGE_FREE_VS_DF, max(free_errors.values()) if free_errors else None, len(free_errors)),
        judge_threshold(STORAGE_BUCKET_NOT_UNKNOWN, len(claimed), len(buckets), roots=claimed),
        {
            'bar': 'derived_bytes_per_video_hour',
            'verdict': 'info',
            'value': derived / hours if hours else None,
            'db_bytes_per_video_hour': ctx.measurements.get('db', {}),
        },
    ]  # fmt: skip


# --- highlights and memories with clips: --prepare writes what is judged, --score judges it ----------------

HIGHLIGHT_SAMPLE = 40
MEMORY_SAMPLE = 10
SPAN_FRACTIONS = (0.1, 0.5, 0.9)  # the three frames of a span
JUDGE_FRAME_WIDTH_PX = 640
RENDER_PRESET = 'landscape_1080p'
SHEET_NAME = 'highlight_sheet.jsonl'
ANSWERS_NAME = 'highlight_answers.jsonl'
MEMORIES_NAME = 'memories_prepare.json'


def span_times(start_s: float, end_s: float) -> list[float]:
    """The times of the three frames of a span."""
    return [round(start_s + f * (end_s - start_s), 3) for f in SPAN_FRACTIONS]


def _ffmpeg(ctx: Ctx, argv: list[str]) -> None:
    (ctx.run_ffmpeg or (lambda a: rub.run_ffmpeg(ctx.ffmpeg, a)))(argv)


def _curve(
    ctx: Ctx, src: Path, start_s: float, duration_s: float, out_file: Path
) -> list[tuple[float, float]]:
    """The momentary loudness of a span, through ebur128 and ametadata into ``out_file``."""
    _ffmpeg(ctx, rub.loudness_argv(src, start_s, duration_s, out_file))
    return rub.parse_momentary(out_file.read_text())


def excluded_label(ctx: Ctx, items: dict[str, Item], judged: list[dict[str, Any]]) -> str | None:
    """The judged person the exclusion rows rule out: the first label whose stills the library groups."""
    people = persons_of_stills(ctx.api, items, judged)
    return sorted(people)[0] if people else None


def _excluded_spans(
    judged: list[dict[str, Any]], label: str | None, video: str
) -> list[tuple[float, float]]:
    return [
        (r['start_s'], r['end_s']) for r in judged if r['label'] == label and r['video'] == video
    ]


def _overlaps(start_s: float, end_s: float, spans: list[tuple[float, float]]) -> bool:
    return any(overlap_s(start_s, end_s, s, e) > 0 for s, e in spans)


def prepare_highlight(ctx: Ctx) -> int:
    """Write what the judge reads: three frames of each highlight (the ffmpeg CLI) and the loudness at the
    span's ends (ebur128 into a metadata file), as one sheet row per highlight, with the rubric beside."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    judged = (
        load_truth(ctx.truth, 'people', ('video', 'label', 'start_s', 'end_s', 'live_action'))
        if ctx.truth
        else []
    )
    label = excluded_label(ctx, items, judged) if judged else None
    folder = ctx.work / 'highlight'
    rows: list[dict[str, Any]] = []
    for f in set_v.of_kind('clip'):
        item = items.get(f.name)
        span = item.detail.get('highlight') if item else None
        if not span or len(rows) >= HIGHLIGHT_SAMPLE:
            continue
        src = set_v.root / f.file
        frames = []
        for n, t in enumerate(span_times(span['start_s'], span['end_s'])):
            out = folder / f.id / f'{n}.jpg'
            out.parent.mkdir(parents=True, exist_ok=True)
            _ffmpeg(ctx, rub.reference_frame_argv(src, t, out, JUDGE_FRAME_WIDTH_PX))
            frames.append(str(out))
        curve = _curve(
            ctx,
            src,
            max(0.0, span['start_s'] - 1.0),
            span['end_s'] - span['start_s'] + 2.0,
            folder / f.id / 'loudness.txt',
        )
        rows.append(
            {
                'id': f.id, 'video': f.name, 'start_s': span['start_s'], 'end_s': span['end_s'], 'frames': frames,
                'loud_at_start': rub.loudness_near(curve, span['start_s']),
                'loud_at_end': rub.loudness_near(curve, span['end_s']),
                'in_excluded_span': _overlaps(span['start_s'], span['end_s'], _excluded_spans(judged, label, f.name)) if judged else None,
            }
        )  # fmt: skip
    (ctx.work / SHEET_NAME).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (ctx.work / 'highlight_rubric.txt').write_text(rub.HIGHLIGHT_RUBRIC)
    print(
        f'{len(rows)} highlights written to {ctx.work / SHEET_NAME}; the rubric is highlight_rubric.txt'
    )
    return 0 if len(rows) >= HIGHLIGHT_SAMPLE else EXIT_TOO_FEW


def row_highlight(ctx: Ctx) -> list[dict[str, Any]]:
    """The judge's answers against the rubric: at least 0.80 of the highlights good; none in an excluded
    person's span."""
    sheet = [
        json.loads(line)
        for line in (ctx.work / SHEET_NAME).read_text().splitlines()
        if line.strip()
    ]
    answers_path = ctx.answers or ctx.work / ANSWERS_NAME
    if not answers_path.is_file():
        refuse(f'{answers_path} is missing: the judge has not answered the sheet yet')
    answers = [json.loads(line) for line in answers_path.read_text().splitlines() if line.strip()]
    problems = rub.answer_problems(answers, [r['id'] for r in sheet])
    if problems:
        refuse('the judge file is not valid: ' + '; '.join(problems[:5]))
    good = sum(rub.good_by_rubric(a) for a in answers)
    flagged = [r['in_excluded_span'] for r in sheet]
    return [
        judge_rate(HIGHLIGHT_GOOD, good, len(sheet)),
        judge_threshold(
            HIGHLIGHT_EXCLUDED_PERSON,
            sum(1 for x in flagged if x) if all(x is not None for x in flagged) else None,
            len(sheet),
            note=None if all(x is not None for x in flagged) else 'no judged people truth: --truth was not given to --prepare',
        ),
    ]  # fmt: skip


# --- row: memories with clips -----------------------------------------------------------------------


def clip_measures(
    ctx: Ctx, set_v: SetV, name: str, item: dict[str, Any], render: Path, folder: Path
) -> dict[str, Any]:
    """SSIM of three frames of a clip against the render, and the speech and mix loudness over its span."""
    clip = item['clip']
    src = set_v.root / next(f.file for f in set_v.files if f.name == name)
    ssims = []
    pairs = zip(
        span_times(clip['start_s'], clip['end_s']),
        span_times(item['start_s'], item['start_s'] + item['duration_s']),
        strict=True,
    )
    for n, (t_src, t_render) in enumerate(pairs):
        a, b, stats = folder / f'src{n}.png', folder / f'ren{n}.png', folder / f'ssim{n}.txt'
        _ffmpeg(ctx, rub.reference_frame_argv(src, t_src, a))
        _ffmpeg(ctx, rub.reference_frame_argv(render, t_render, b))
        _ffmpeg(ctx, rub.ssim_argv(a, b, stats))
        ssims.append(rub.parse_ssim_all(stats.read_text()))
    speech = rub.energy_mean_lufs(
        [
            v
            for _, v in _curve(
                ctx, src, clip['start_s'], clip['end_s'] - clip['start_s'], folder / 'speech.txt'
            )
        ]
    )
    mix = rub.energy_mean_lufs(
        [v for _, v in _curve(ctx, render, item['start_s'], item['duration_s'], folder / 'mix.txt')]
    )
    return {
        'video': name, 'with_sound': bool(clip.get('with_sound')),
        'ssim': mean_of(ssims), 'speech_lufs': speech, 'mix_lufs': mix,
    }  # fmt: skip


def prepare_memories(ctx: Ctx) -> int:
    """Render up to ten memories that hold clips and measure every clip: frames against the source span
    (ssim) and the loudness of the speech and of the mix (ebur128); written to ``memories_prepare.json``."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api))
    names = video_names(items)
    judged = (
        load_truth(ctx.truth, 'people', ('video', 'label', 'start_s', 'end_s', 'live_action'))
        if ctx.truth
        else []
    )
    label = excluded_label(ctx, items, judged) if judged else None
    records: list[dict[str, Any]] = []
    for card in paged(ctx.api, ROUTE_MEMORIES, 'memories'):
        shots = ctx.api.get(ROUTE_MEMORY_TIMELINE.format(card['memory_id']))['timeline']['items']
        clips = [s for s in shots if s.get('clip')]
        if not clips or len(records) >= MEMORY_SAMPLE:
            continue
        started = ctx.api.post(ROUTE_RENDERS.format(card['memory_id']), {'preset': RENDER_PRESET})
        if wait_job(ctx.api, started['job_id'], JOB_TIMEOUT_S) != 'completed':
            refuse(f'the render of memory {card["memory_id"]} did not complete')
        render = ctx.api.get(ROUTE_RENDER.format(started['render_id']))
        folder = ctx.work / 'memories' / card['memory_id']
        file = ctx.fetch.get_file(render['file_url'], folder / 'render.mp4')
        measured = []
        for n, shot in enumerate(clips):
            name = names[shot['clip']['image_id']]
            sub = folder / f'clip{n}'
            sub.mkdir(parents=True, exist_ok=True)
            row = clip_measures(ctx, set_v, name, shot, file, sub)
            spans = _excluded_spans(judged, label, name)
            row['in_excluded_span'] = (
                _overlaps(shot['clip']['start_s'], shot['clip']['end_s'], spans) if judged else None
            )
            measured.append(row)
        records.append({'memory_id': card['memory_id'], 'clips': measured})
    (ctx.work / MEMORIES_NAME).write_text(json.dumps(records, indent=2))
    print(f'{len(records)} memories with clips rendered and measured: {ctx.work / MEMORIES_NAME}')
    return 0 if len(records) >= MEMORY_SAMPLE else EXIT_TOO_FEW


def row_memories(ctx: Ctx) -> list[dict[str, Any]]:
    """Each clip's frames match its source span, speech is audible and the music sits at least 6 dB below
    it, and no clip is of an excluded person (the worst clip of the 10 memories decides each bar)."""
    records = json.loads((ctx.work / MEMORIES_NAME).read_text())
    clips = [c for r in records for c in r['clips']]
    sound = [
        c
        for c in clips
        if c['with_sound'] and c['speech_lufs'] is not None and c['mix_lufs'] is not None
    ]
    ducks = [rub.music_below_speech_db(c['speech_lufs'], c['mix_lufs']) for c in sound]
    flagged = [c['in_excluded_span'] for c in clips]
    n = len(records)
    return [
        judge_threshold(MEMORY_CLIP_SSIM, min((c['ssim'] for c in clips if c['ssim'] is not None), default=None), n, clips=len(clips)),
        judge_threshold(MEMORY_MUSIC_BELOW_SPEECH_DB, min(ducks, default=None), n, clips_with_sound=len(sound)),
        judge_threshold(MEMORY_SPEECH_AUDIBLE, min((c['speech_lufs'] for c in sound), default=None), n),
        judge_threshold(
            MEMORY_EXCLUDED_CLIPS,
            sum(1 for x in flagged if x) if clips and all(x is not None for x in flagged) else None,
            n,
        ),
    ]  # fmt: skip


# --- the command line -------------------------------------------------------------------------------

ROWS: dict[str, Callable[[Ctx], list[dict[str, Any]]]] = {
    'ingest': row_ingest,
    'poster': row_poster,
    'decode': row_decode,
    'speed': row_speed,
    'moments': row_moments,
    'text': row_text,
    'people': row_people,
    'exclusion': row_exclusion,
    'captions': row_captions,
    'playback': row_playback,
    'motion': row_motion,
    'trim': row_trim,
    'storage': row_storage,
    'highlight': row_highlight,
    'memories': row_memories,
}


PREPARE_ROWS: dict[str, Callable[[Ctx], int]] = {
    'moments': prepare_moments,
    'highlight': prepare_highlight,
    'memories': prepare_memories,
}
ROW_HELP = {
    'ingest': 'every file of set V registered, crafted files refused with their code, erased videos absent, a re-scan adds nothing',
    'poster': 'poster against the ffmpeg frame at its time (SSIM, luma) and the storyboard tile count and cues',
    'decode': 'engine decode-only rate against ffmpeg NVDEC per codec class (reads --measurements)',
    'speed': 'sampled-frame rate, predicted end-to-end rate, the floor and zero copy (reads the engine metrics)',
    'moments': 'recall at 10 against the same judged frames as photos (--prepare builds that library), served moment in span',
    'text': 'planted strings found by text search with the moment within 2 s',
    'people': 'track purity, judged appearances found, tracks joining the stills person, face counts',
    'exclusion': 'a person excluded at hide then block: no video in views or created outputs',
    'captions': 'embedded and sidecar captions served as WebVTT equal to the source; caption words searchable',
    'playback': 'served mode per codec class and browser profile, SDR tags after a transcode, hover preview limits',
    'motion': 'crafted range files refused with their code, good motion photos play, no wrong Live pairs',
    'trim': 'the served trim, a saved copy within one frame, the original unchanged, the trim kept by a re-scan',
    'storage': 'served bars against a walk of the store, free space against df, bucket roots not known',
    'highlight': '--prepare writes frames and loudness for the vision judge; --score reads its answers against the rubric',
    'memories': '--prepare renders memories with clips and measures frames (ssim) and loudness (ebur128); --score judges them',
}


def build_parser() -> argparse.ArgumentParser:
    rows = '\n'.join(f'  {name:<10} {text}' for name, text in ROW_HELP.items())
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog=f'rows (--row):\n{rows}',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('--row', choices=sorted(ROWS), help='the gate row to score')
    ap.add_argument('--project', help='the library project (one encoder per run)')
    ap.add_argument('--work', type=Path, help='the work folder (pictures and reports of the run)')
    ap.add_argument('--api', default='http://localhost:4603')
    ap.add_argument('--set-v', type=Path, help="set V's manifest (DV14)")
    ap.add_argument(
        '--set-root', help='the folder of set V as the API sees it (the re-scan of the ingest row)'
    )
    ap.add_argument('--ffmpeg', default='ffmpeg', help="the product's ffmpeg (jellyfin-ffmpeg)")
    ap.add_argument(
        '--measurements', type=Path, help='the decode and photo-rate measurements (L-VD1b, MS14)'
    )
    ap.add_argument('--engine-metrics', help="the frame engine's metrics URL")
    ap.add_argument('--store-root', type=Path, help='the store folder the storage row walks')
    ap.add_argument('--truth', type=Path, help='the judged truth folder of set V (DV14)')
    ap.add_argument(
        '--prepare',
        action='store_true',
        help='build what the row scores against (moments: the photo reference library, into --project)',
    )
    ap.add_argument(
        '--score',
        action='store_true',
        help='score what --prepare wrote (the default of a row that has a --prepare)',
    )
    ap.add_argument(
        '--answers',
        type=Path,
        help='highlight --score: the judge answers (default <work>/highlight_answers.jsonl)',
    )
    ap.add_argument('--ingest-root', help='--prepare: the truth folder as the API sees it')
    ap.add_argument(
        '--reference-project',
        help='the reference library prepared by --prepare, for the moment ratio',
    )
    ap.add_argument('--timing', action='store_true', help='three repetitions and the load average')
    ap.add_argument('--bars', action='store_true', help='print every registered bar and exit')
    ap.add_argument('--check-names', type=Path, nargs='?', const=Path('contracts/openapi/curation.json'),
                    help='compare the names the kit reads with the generated contract and exit')  # fmt: skip
    return ap


def bars_table() -> list[dict[str, object]]:
    """The registered bars as plain rows (``--bars`` prints them before anything is scored)."""
    return [asdict(b) for b in BARS]


def _rescan(api: Any, folder: str) -> None:
    scan_run(api, folder)


def _build_ctx(ap: argparse.ArgumentParser, args: argparse.Namespace, api: Any, fetch: Any) -> Ctx:
    if not (args.project and args.work):
        ap.error('--row needs --project and --work')
    args.work.mkdir(parents=True, exist_ok=True)
    api = api or HttpApi(args.api, args.project)
    measurements = json.loads(args.measurements.read_text()) if args.measurements else {}
    return Ctx(
        api=api,
        fetch=fetch or HttpFetcher(args.api, args.project),
        set_v=load_set_v(args.set_v) if args.set_v else None,
        work=args.work,
        ffmpeg=args.ffmpeg,
        timing=args.timing,
        measurements=measurements,
        engine_metrics_url=args.engine_metrics,
        rescan=(lambda: _rescan(api, args.set_root)) if args.set_root else None,
        truth=args.truth,
        project=args.project,
        ingest_root=args.ingest_root,
        store_root=args.store_root,
        answers=args.answers,
        ref_api=HttpApi(args.api, args.reference_project) if args.reference_project else None,
        reference_map=reference_path_of(args.work, args.reference_project)
        if args.reference_project
        else None,
    )


def main(argv: list[str] | None = None, api: Any = None, fetch: Any = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.bars:
        print(json.dumps(bars_table(), indent=2))
        return 0
    if args.check_names:
        models = args.check_names.with_name('library_models.json')
        missing = check_names(
            json.loads(args.check_names.read_text()),
            json.loads(models.read_text()) if models.exists() else None,
        )
        print('\n'.join(missing) or 'every name the kit reads is in the contract')
        return 1 if missing else 0
    if not args.row:
        ap.print_help()
        return 0
    if args.prepare and args.score:
        ap.error('--prepare and --score are two runs: give one')
    if args.prepare and args.row not in PREPARE_ROWS:
        ap.error(f'--prepare is not a step of the {args.row} row')
    ctx = _build_ctx(ap, args, api, fetch)
    if args.prepare:
        return PREPARE_ROWS[args.row](ctx)
    rows = ROWS[args.row](ctx)
    report = {
        'row': args.row,
        'encoder': ctx.api.get(ROUTE_ENCODER)['encoder'],
        'timing': ctx.timing,
        'checks': rows,
    }
    (ctx.work / f'video_eval_{args.row}.json').write_text(json.dumps(report, indent=2, default=str))
    for r in rows:
        bar = f', bar {r["op"]} {r["threshold"]}' if 'op' in r else ''
        print(f'{r["bar"]}: {r["verdict"]} (value {r["value"]}{bar})')
    return row_exit_code(rows)


if __name__ == '__main__':
    sys.exit(main())
