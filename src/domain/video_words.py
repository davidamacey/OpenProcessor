"""The words a person reads about video: one served sentence per state word (chapter 14).

The frontend fixes none of these. Each table is keyed by the values of one ``Literal`` of
``src/schemas/curation/library_video_analysis.py`` or ``library_storage.py``;
``tests/schemas/test_library_video_analysis_wire.py`` fails when a value has no sentence. Lanes
append their own sentences here (refusals of the trim route, the progress line of a job, the
highlight's reasons). English, plain words, British spelling.
"""

from __future__ import annotations

from typing import Final


ANALYSIS_STATE_WORDS: Final[dict[str, str]] = {
    'off': (
        'Video analysis is not running on this server, so this video is not searched by what is in it. '
        'To analyze videos, start the video engine; INSTALLATION.md, "Video analysis", says how.'
    ),
    'waiting': 'Waiting to be analyzed.',
    'analysing': 'Analyzing this video.',
    'done': 'Analyzed.',
    'refused': 'This video could not be analyzed.',
}

PEOPLE_WAIT_WORDS: Final = 'People will show here when the analysis has finished.'
PEOPLE_NONE_WORDS: Final = 'No one has been found in this video.'


def people_note(state: str, analysis_words: str) -> str:
    """What an empty list of a video's people says: that nobody was found only once the analysis ended, that
    people will show while it is waiting or running, else where the analysis stands (off, refused)."""
    if state == 'done':
        return PEOPLE_NONE_WORDS
    if state in ('waiting', 'analysing'):
        return PEOPLE_WAIT_WORDS
    return analysis_words


REFUSAL_WORDS: Final[dict[str, str]] = {
    'video_unreadable': 'The file could not be read as a video.',
    'video_codec': 'This video needs a copy in another format before it can be analyzed.',
    'video_too_long': 'This video is too long to analyze.',
    'video_too_large': 'The pictures of this video are too large to analyze.',
    'video_corrupt': 'Too much of this video is damaged to analyze it.',
    'video_engine_failed': 'The analysis stopped this video three times, so it was set aside.',
    'video_choice_invalid': 'The tasks chosen for this video are not valid, so it was not analyzed. Choose its tasks again and analyze it.',
    'model_missing': 'A model this video needs is not installed, so it was not analyzed.',
    'video_engine_lacks_tasks': 'No video engine here can run the tasks chosen for this video, so it waits.',
    'video_tasks_rejected': 'The video engine refused the tasks chosen for this video, so it waits.',
    'would_drop_outputs': 'Analyzing this video again would remove results already stored, so it waits.',
}

LOSS_WORDS: Final[dict[str, str]] = {
    'stage_not_runnable': 'This server can no longer run {stage}, so {videos} would lose what it found.',
    'faces_off': 'Faces are off, so {videos} would lose the faces already found.',
    'detector_replaced': 'Another object detector would replace the objects already found in {videos}.',
    'classes_narrowed': 'Fewer object classes would be kept, so {videos} would lose the objects already found.',
}


def loss_words(kind: str, stage_label: str, videos: int) -> str:
    """The sentence of a loss a re-analysis would cause: ``videos`` is how many videos it touches."""
    noun = '1 video' if videos == 1 else f'{videos} videos'
    return LOSS_WORDS[kind].format(stage=stage_label.lower(), videos=noun)


def waiting_words(reason: str, videos: int) -> str:
    """What the Processing page says about the videos refused for ``reason`` (a re-openable refusal)."""
    noun = '1 video waits' if videos == 1 else f'{videos} videos wait'
    return f'{noun}. {REFUSAL_WORDS.get(reason, reason)}'


UNRECORDED_WORDS: Final = 'Analyzed before choices were recorded.'

MOMENT_WHY_WORDS: Final[dict[str, str]] = {
    'picture': 'What is in the picture matches.',
    'text': 'Words shown in the picture match.',
    'caption': 'Words in the captions match.',
    'object': 'An object in the picture matches.',
    'person': 'The person is seen here.',
    'highlight': 'The best part of the video.',
}

MOMENTS_NONE_WORDS: Final = 'Nothing in this video matches those words.'

TRANSCRIPT_STATE_WORDS: Final[dict[str, str]] = {
    'off': 'Transcripts are off for this library.',
    'not_connected': 'Transcripts: not connected.',
    'no_audio': 'This video has no sound, so there is nothing to transcribe.',
    'waiting': 'Waiting to be transcribed.',
    'transcribing': 'Transcribing the speech.',
    'done': 'Transcribed.',
    'failed': 'The speech could not be transcribed.',
}

TRANSCRIPT_NO_ANALYSIS_WORDS: Final = 'Waiting: a video is transcribed after it was analyzed, and video analysis is not running on this server.'

CAPTION_SOURCE_WORDS: Final[dict[str, str]] = {
    'embedded': 'Subtitles stored in the video',
    'sidecar': 'Subtitle file beside the video',
    'speech': 'Transcript from OpenTranscribe',
}

CAPTION_REFUSAL_WORDS: Final[dict[str, str]] = {
    'caption_too_large': 'This subtitle file is too large to use (the limit is 2 MB).',
    'caption_too_many_cues': 'This subtitle file has too many lines to use (the limit is 20,000).',
    'caption_unreadable': 'This subtitle file could not be read as SRT or WebVTT.',
    'caption_empty': 'This subtitle file has no words in it.',
    'caption_duplicate': 'Another subtitle file beside this video is already used.',
    'caption_too_many_tracks': 'This video has more subtitle tracks than are kept (the limit is 20).',
}


CLIP_NOTHING_WORDS: Final[dict[str, str]] = {
    'trim': 'There is no trim to save a copy of. Trim the video first.',
    'highlight': 'This video has no highlight yet.',
}

CLIP_FILE_WORDS: Final[dict[str, str]] = {'trim': 'trimmed', 'highlight': 'highlight'}
"""The word in the name of a downloaded copy: ``IMG_0042 (highlight).mp4``."""

CLIP_STATE_WORDS: Final[dict[str, str]] = {
    'none': 'No copy saved.',
    'waiting': 'Waiting to save the copy.',
    'running': 'Saving the copy.',
    'done': 'The copy is saved.',
    'failed': 'The copy could not be saved.',
}

TRIM_RANGE_WORDS: Final = (
    'The part to keep must lie inside the video and be at least one second long.'
)
TRIM_BUSY_WORDS: Final = 'This video was trimmed in another window. Reload it and try again.'

HIGHLIGHT_REASON_WORDS: Final[dict[str, str]] = {
    'faces': 'A face in view',
    'sharp': 'Sharp pictures',
    'motion': 'Something is happening',
    'objects': 'Something you can name is in view',
    'sound': 'Clear sound',
}
"""One sentence per reason code ``domain.video_highlight`` stores in ``video_highlights.reasons``."""

STORAGE_KIND_WORDS: Final[dict[str, str]] = {
    'photos': 'Photos',
    'videos': 'Videos',
    'live_clips': 'Live Photo clips',
    'thumbnails': 'Thumbnails',
    'storyboards': 'Video previews',
    'prepared_videos': 'Videos prepared for your browser',
    'renders': 'Memory videos',
    'exports': 'Saved copies and exports',
}

STORAGE_ROOT_WORDS: Final[dict[str, str]] = {
    'local': 'A folder on this server',
    'bucket': 'A bucket; the free space is not known to this server.',
}

STORAGE_FREE_WORDS: Final[dict[str, str]] = {
    'free': '{size} free',
    'bucket': 'The free space of a bucket is not known to this server.',
    'not_shown': 'The free space of the disks is shown to the administrator.',
    'unreadable': 'The free space of this disk could not be read.',
}
STORAGE_STORE_LABEL: Final = 'Where this library keeps its files'
STORAGE_FOLDER_LABEL: Final = 'Watched folder {name}'
STORAGE_NOT_COUNTED_WORDS: Final = 'Storage is not counted yet. Refresh the statistics to count it.'


_MINUTE_S: Final = 60
_HOUR_S: Final = 3600


def format_duration(seconds: float) -> str:
    """A length as a clock reads it: ``0:42``, ``12:05``, ``1:02:05``; whole seconds, rounded.

    The one place a duration becomes words; every tile, detail and clip serves this string
    beside the seconds.
    """
    whole = max(0, int(seconds + 0.5))
    hours, rest = divmod(whole, _HOUR_S)
    minutes, secs = divmod(rest, _MINUTE_S)
    if hours:
        return f'{hours}:{minutes:02d}:{secs:02d}'
    return f'{minutes}:{secs:02d}'


ANALYSIS_TILE_WORDS: Final[dict[str, str]] = {
    'off': 'No preview: not analyzed',
    'waiting': 'Waiting to be analyzed',
    'analysing': 'Analyzing',
    'refused': 'Could not be analyzed',
}
"""The short line a video tile shows while it has no analysis."""

NO_PREVIEW_TILE_WORDS: Final = 'No preview'
"""The line of an analysed video that has no poster (no still was usable, or the photo engine refused it)."""


def time_left_words(seconds: float) -> str:
    """A time left as a person says it: ``less than a minute``, ``2 minutes``, ``about 6 hours`` is the caller's
    ``about``; whole units, rounded up to the next minute below an hour and to the nearest hour above."""
    if seconds < _MINUTE_S:
        return 'less than a minute'
    if seconds < _HOUR_S:
        minutes = -(-int(seconds) // _MINUTE_S)
        return f'{minutes} minute{"" if minutes == 1 else "s"}'
    hours = max(1, round(seconds / _HOUR_S))
    return f'{hours} hour{"" if hours == 1 else "s"}'


def backlog_words(done: int, total: int, eta_s: int | None) -> str:
    """``1,240 of 9,800 videos, about 6 hours left``: the jobs page's line for the analysis backlog."""
    line = f'{done:,} of {total:,} video{"" if total == 1 else "s"}'
    return line if eta_s is None else f'{line}, about {time_left_words(eta_s)} left'


def span_words(start_s: float, end_s: float) -> str:
    """A stretch of a video as clock words: ``0:12 to 0:20``."""
    return f'{format_duration(start_s)} to {format_duration(end_s)}'


def trim_words(start_s: float, end_s: float) -> str:
    """What a trim says: ``Keeps 0:03 to 0:18.``"""
    return f'Keeps {span_words(start_s, end_s)}.'


def highlight_words(start_s: float, end_s: float) -> str:
    """What a highlight says: ``The best 8 seconds, from 1:11.``"""
    seconds = max(1, round(end_s - start_s))
    return (
        f'The best {seconds} second{"" if seconds == 1 else "s"}, from {format_duration(start_s)}.'
    )


def object_words(class_name: str, seen: int) -> str:
    """What one class of object in a video says: ``A dog, seen once.``, ``An owl, seen 3 times.``"""
    article = 'An' if class_name[:1].lower() in 'aeiou' else 'A'
    count = 'once' if seen == 1 else f'{seen} times'
    return f'{article} {class_name}, seen {count}.'


MOTION_WORDS: Final[dict[str, str]] = {
    'unreadable': 'The clip of this photo could not be read.',
}


LINK_STATE_WORDS: Final[dict[str, str]] = {
    'connected': 'Connected to OpenTranscribe.',
    'not_configured': 'Transcripts: not connected. OpenTranscribe is not set up on this server.',
    'unreachable': 'Transcripts: OpenTranscribe did not answer. The video is sent when it does.',
    'refused': 'Transcripts: OpenTranscribe refused this server.',
}
"""The sentence for each state of the connection to OpenTranscribe (``domain/video_transcript.LINK_STATES``)."""

LINK_CODE_WORDS: Final[dict[str, str]] = {
    'missing_user': 'Transcripts: not connected. Set OP_TRANSCRIBE_TOKEN_FILE to an OpenTranscribe service token, or OP_TRANSCRIBE_USERNAME to the OpenTranscribe user for this server.',
    'missing_login': "Transcripts: not connected. Put that user's password in the file OP_TRANSCRIBE_PASSWORD_FILE names (secrets/transcribe/password), or set OP_TRANSCRIBE_TOKEN_FILE to an OpenTranscribe service token.",
    'transcribe_login': 'Transcripts: OpenTranscribe refused the service token in OP_TRANSCRIBE_TOKEN_FILE, or the user name in OP_TRANSCRIBE_USERNAME or the password in OP_TRANSCRIBE_PASSWORD_FILE.',
    'transcribe_mfa': 'Transcripts: this OpenTranscribe user signs in with a second step. Use a user without it for this server.',
    'transcribe_not_allowed': 'Transcripts: OpenTranscribe does not allow this user to transcribe files yet; see its legal and processing settings.',
    'transcribe_delete_scope': 'Connected to OpenTranscribe, but its service token may not delete, so recordings of erased videos are still there. Issue a token with the scopes media:submit, media:read and media:delete and put it in the file OP_TRANSCRIBE_TOKEN_FILE names.',
    'transcribe_delete_file': 'Connected to OpenTranscribe, but it does not let this server delete some recordings of erased videos: they belong to another user or organization there. Delete them in OpenTranscribe.',
    'transcribe_url_remote': 'Transcripts: OP_TRANSCRIBE_URL must be on this server or your own network; it is not, so no sound is sent.',
}
"""The more exact sentence for a connection's refusal, its missing setting or, while connected, the deletions it
refuses (the code the sweep stores)."""

TRANSCRIPT_REASON_WORDS: Final[dict[str, str]] = {
    'uploading': 'Sending the sound to OpenTranscribe.',
    'submitted': 'The sound is with OpenTranscribe, waiting for the transcript.',
    'no_audio': 'This video has no sound, so there is nothing to transcribe.',
    'locked': 'This video is in a locked folder, so its sound is not sent for a transcript.',
    'not_connected': 'Waiting for OpenTranscribe to be connected.',
    'ot_busy': 'Waiting for a free place in OpenTranscribe.',
    'too_large': 'The sound is larger than OpenTranscribe accepts.',
    'not_allowed': 'OpenTranscribe does not allow this user to transcribe files yet.',
    'ot_failed': 'OpenTranscribe could not transcribe this video.',
    'ot_deleted': 'The file was deleted in OpenTranscribe before it was transcribed. Refresh the transcript to send it again.',
    'ot_stuck': 'OpenTranscribe did not finish this video within two days. Refresh the transcript to send it again.',
}
"""One sentence per reason of a ``video_transcript`` ledger row (``domain/video_transcript.REASONS``)."""

TRANSCRIPT_DONE_WORDS: Final[dict[str, str]] = {
    'ot_deleted': 'Transcribed. The copy in OpenTranscribe was deleted, so speaker names here no longer update.',
}
"""A finished transcript with a note on its row."""


def transcripts_left_words(n: int, *, accepted: int = 0, refused: str | None = None) -> str:
    """The erasure job's sentence while OpenTranscribe still holds ``n`` files of the erased videos: it is erasing
    them all (``accepted``), it refuses to (the code ``refused``), or it could not be asked. The photos and videos
    themselves are already erased."""
    if accepted == n:
        return (
            f'OpenTranscribe is deleting {n:,} {"transcript" if n == 1 else "transcripts"}. The videos are erased '
            'here; OpenTranscribe is asked until the recordings are gone.'
        )
    what = 'transcript is' if n == 1 else 'transcripts are'
    why = '' if refused is None else f' {LINK_CODE_WORDS[refused]}'
    return (
        f'{n:,} {what} still in OpenTranscribe. The videos are erased here; OpenTranscribe is asked to delete '
        f'the rest each time it answers.{why}'
    )


NO_VIDEO_WORDS: Final = 'The selection holds no video.'


def already_analysing_words(n: int) -> str:
    """The refusal of a re-analysis whose every chosen video has a live analysis job."""
    return (
        f'{n} video is already waiting for analysis or being analyzed.'
        if n == 1
        else f'{n} videos are already waiting for analysis or being analyzed.'
    )
