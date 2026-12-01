"""The video kit's pre-registered bars, formulas and verdicts (see library_eval_video.py)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Literal

from scripts.bench._eval_api import EXIT_BARS_MISSED, EXIT_TOO_FEW, refuse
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
