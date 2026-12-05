"""The video kit's pre-registered bars, formulas and verdicts (see library_eval_video.py)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Literal

from scripts.bench._eval_api import EXIT_BARS_MISSED, EXIT_TOO_FEW
from scripts.bench._eval_stats import rate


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


# Engine speed, cards and zero copy (the video engine's rows; rescope section 7.2)
_ENG = '14_video_rescope_deepstream.md section 7.2'


ENGINE_HOURS_PER_WALL_HOUR_1080P = Threshold(
    'engine_video_hours_per_wall_hour_1080p',
    '>=',
    20.0,
    f'{_ENG}, row Engine throughput (1080p30 phone mix)',
)


ENGINE_HOURS_PER_WALL_HOUR_4K = Threshold(
    'engine_video_hours_per_wall_hour_4k',
    '>=',
    8.0,
    f'{_ENG}, row Engine throughput (4K30 HEVC 10-bit)',
)


ENGINE_SHARE_OF_NVDEC_CEILING = Threshold(
    'engine_share_of_nvdec_ceiling',
    '>=',
    0.6,
    f'{_ENG}, row Engine throughput (MS14 ceiling per codec class)',
)


ENGINE_TWO_CARD_SCALING = Threshold('engine_two_card_scaling', '>=', 1.8, f'{_ENG}, row Both cards')


ENGINE_GPU1_PROCESSES = Threshold('engine_gpu1_processes', '==', 0, f'{_ENG}, row Both cards')


HOST_FRAME_BYTES = Threshold(
    'host_frame_bytes_in_every_window', '==', 0, f'{_ENG}, row No host frames'
)


ENGINE_IMAGE_PUSHED = Threshold(
    'engine_image_pushed_before_licence_yes', '==', 0, f'{_ENG}, row Images and licences'
)


ENGINE_LICENCE_FILES = Threshold(
    'engine_licence_files_wrong_for_the_owner_decision', '==', 0, f'{_ENG}, row Images and licences'
)


INT8_RECALL_DROP = Threshold('int8_recall_drop', '<=', 0.01, f'{_ENG}, row FP16 vs INT8')


INT8_STAGE_SPEEDUP = Threshold('int8_stage_speedup', '>=', 1.2, f'{_ENG}, row FP16 vs INT8')


# Objects in video
OBJECTS_RECALL_AT_10 = Threshold(
    'objects_recall_at_10', '>=', 0.85, f'{_ENG}, row Objects in video', 1
)


OBJECTS_PRECISION_AT_10 = Threshold(
    'objects_precision_at_10', '>=', 0.80, f'{_ENG}, row Objects in video', 1
)


OBJECTS_SPAN_IN_CHUNK = Threshold(
    'object_moment_in_judged_chunk', '>=', 0.85, f'{_ENG}, row Objects in video', 1
)


# Transcript, from OpenTranscribe
TRANSCRIPT_CUE_MISMATCHES = Threshold(
    'transcript_cues_not_equal_to_opentranscribe', '==', 0, f'{_ENG}, row Transcript', 1
)


TRANSCRIPT_WORD_AT_MOMENT = Threshold(
    'spoken_word_found_within_2s', '>=', 1.0, f'{_ENG}, row Transcript', 3
)


TRANSCRIPT_PURGE_LEFT = Threshold(
    'opentranscribe_files_left_after_erase', '==', 0, f'{_ENG}, row Transcript', 1
)


TRANSCRIPT_DOWN_WORDS = Threshold(
    'videos_not_not_connected_with_opentranscribe_stopped', '==', 0, f'{_ENG}, row Transcript', 1
)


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


NATURAL_TEXT_FOUND = (
    'natural_text_found_within_2s'  # diagnostic row: no bar, the judged signs and credits
)


# People
PEOPLE_ANY_PERSON_FOUND = 'judged_persons_with_a_face_track'  # diagnostic row: no bar, every judged appearance, face visible or not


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
    ENGINE_HOURS_PER_WALL_HOUR_1080P,
    ENGINE_HOURS_PER_WALL_HOUR_4K,
    ENGINE_SHARE_OF_NVDEC_CEILING,
    ENGINE_TWO_CARD_SCALING,
    ENGINE_GPU1_PROCESSES,
    HOST_FRAME_BYTES,
    ENGINE_IMAGE_PUSHED,
    ENGINE_LICENCE_FILES,
    INT8_RECALL_DROP,
    INT8_STAGE_SPEEDUP,
    OBJECTS_RECALL_AT_10,
    OBJECTS_PRECISION_AT_10,
    OBJECTS_SPAN_IN_CHUNK,
    TRANSCRIPT_CUE_MISMATCHES,
    TRANSCRIPT_WORD_AT_MOMENT,
    TRANSCRIPT_PURGE_LEFT,
    TRANSCRIPT_DOWN_WORDS,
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


LOAD_AVERAGE_MAX = 2.0  # a timing taken above this 1-minute load average is void; the gate runs under oplock exclusive


TIMING_REPETITIONS = 3


STORYBOARD_EVERY_S = (
    2.0  # INTERFACE D5: one tile every 2 s, at most 200 tiles, packed 10 x 10 per sheet
)


STORYBOARD_MAX_TILES = 200


STORYBOARD_SHEET_COLUMNS = 10


STORYBOARD_SHEET_ROWS = 10


PHONE_CLASSES = ('h264_1080p', 'hevc_1080p')  # set V's 1080p30 phone mix


UHD_CLASS = 'hevc_4k_10bit'


ENGINE_CLASSES = (*PHONE_CLASSES, UHD_CLASS)  # the classes the engine row re-analyses, one run each


FORBIDDEN_GPU = 1  # this host's RTX 3080 Ti; no video engine process may be on it


# DeepStream's container licence forbids publishing timings: these bars' values are printed and stored as private.
PRIVATE_BARS = frozenset({
    ENGINE_HOURS_PER_WALL_HOUR_1080P.name, ENGINE_HOURS_PER_WALL_HOUR_4K.name,
    ENGINE_SHARE_OF_NVDEC_CEILING.name, ENGINE_TWO_CARD_SCALING.name,
})  # fmt: skip


JOB_TIMEOUT_S = 7200.0


def ratio(value: float, reference: float) -> float | None:
    """``value / reference``; ``None`` when the reference is not positive (nothing to compare with)."""
    return value / reference if reference > 0 else None


def video_hours_per_wall_hour(video_s: float, wall_s: float) -> float:
    """Video hours analysed per wall hour: the same number as video seconds per wall second."""
    return video_s / wall_s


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


BEYOND_LIMIT = 20


def beyond_bar(th: Threshold, measured: list[tuple[str, float]]) -> dict[str, Any]:
    """The files a per-file bar misses: ``k`` of them and up to ``BEYOND_LIMIT`` as ``{file, value}``, worst first
    (the lowest value for a ``>=`` bar, the highest for a ``<=`` bar), so a failed extreme names its videos."""
    misses = [(name, v) for name, v in measured if not _passes(th.op, v, th.bar)]
    misses.sort(key=lambda m: m[1], reverse=th.op.startswith('<'))
    return {'k': len(misses), 'beyond': [{'file': n, 'value': v} for n, v in misses[:BEYOND_LIMIT]]}


def info_row(name: str, value: float | None, **facts: Any) -> dict[str, Any]:
    """A check row with no bar: a diagnostic (verdict ``info``). It carries the keys every verdict row prints
    (``bar``, ``verdict``, ``value``), so the report prints it like the judged rows."""
    return {'bar': name, 'verdict': 'info', 'value': value, **facts}


def recorded_row(name: str, value: float | None, **facts: Any) -> dict[str, Any]:
    """Like :func:`info_row`, for a number the run keeps (verdict ``recorded``)."""
    return {**info_row(name, value, **facts), 'verdict': 'recorded'}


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
