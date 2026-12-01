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

Exit codes: 0 every check passed; 1 a bar was missed; 3 a sample was too small, a timing void or a value not
measured; 8 a precondition is missing (``_eval_api.EXIT_PRECONDITION``).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from typing import Literal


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
INGEST_FAILED_FILES = Threshold('ingest_failed_files', '==', 0, f'{_SRC}, row Ingest')
INGEST_INCOMPLETE_ITEMS = Threshold(
    'ingest_items_without_date_length_poster', '==', 0, f'{_SRC}, row Ingest'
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
    'analysed_videos_without_poster', '==', 0, f'{_SRC}, row Poster and storyboard'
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
    'storyboards_with_wrong_tile_count', '==', 0, f'{_SRC}, row Poster and storyboard'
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
EXCLUSION_HIDE_LEAKS = Threshold('hide_level_leaks', '==', 0, f'{_SRC}, row Exclusions')
EXCLUSION_BLOCK_LEAKS = Threshold(
    'block_level_created_output_leaks', '==', 0, f'{_SRC}, row Exclusions'
)
EXCLUSION_UNTRACKED_ELIGIBLE = Threshold(
    'unanalysed_videos_in_created_output', '==', 0, f'{_SRC}, row Exclusions'
)
EXCLUSION_LOCKED_LEAKS = Threshold('locked_video_leaks', '==', 0, f'{_SRC}, row Exclusions')
# Captions
CAPTION_CUE_MISMATCHES = Threshold(
    'caption_cues_not_equal_to_source', '==', 0, f'{_SRC}, row Captions'
)
CAPTION_WORDS_FOUND = Threshold(
    'caption_words_found_by_search', '>=', 1.0, f'{_SRC}, row Captions', 1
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


def bars_table() -> list[dict[str, object]]:
    """The registered bars as plain rows (``--bars`` prints them before anything is scored)."""
    return [asdict(b) for b in BARS]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--bars', action='store_true', help='print every registered bar and exit')
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bars:
        print(json.dumps(bars_table(), indent=2))
        return 0
    build_parser().print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())
