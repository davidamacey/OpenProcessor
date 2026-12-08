"""The playback decision (INTERFACE 15.4 item 2): its order, its closed reasons and its sentences.

Jellyfin's modes: direct play, direct stream (remux), transcode
(<https://jellyfin.org/docs/general/clients/codec-support/>).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import pytest

from scripts.bench import _video_eval_rows_play as kit
from scripts.bench._video_set_v_input import codec_class_of
from src.domain.video_codec import (
    BROWSER_AUDIO,
    TRANSCODE_TARGET_FAMILY,
    TRANSCODE_VIDEO_STRING,
    VideoFacts,
    codec_family,
    probe_specs,
)
from src.domain.video_playback import (
    MEDIA_TRANSCODE_MAX_DURATION_S,
    MEDIA_TRANSCODE_MIN_SPEED,
    Decision,
    Mode,
    Reason,
    State,
    Workers,
    decide,
    state_note,
    unavailable_note,
    universal_version,
)


IPHONE = VideoFacts(
    container='mov',
    codec='hev1',
    codec_string='hev1.1.6.L93.B0',
    audio_codec='mp4a.40.2',
    bit_depth=8,
    transfer='sdr',
    width=1920,
    height=1080,
    rotation_deg=0,
    frame_rate=30.0,
    size_bytes=50_000_000,
    duration_s=245.0,
)
PRORES = replace(IPHONE, codec='apch', codec_string='apch', container='mov')
ALL_UP = Workers(remux=True, nvenc=True)
FITS = {'remux': True, 'transcode': True}


def pick(
    supported: list[str],
    *,
    failed: list[str] | None = None,
    facts: VideoFacts = IPHONE,
    present: bool = True,
    workers: Workers = ALL_UP,
    fits: dict[str, bool] | None = None,
) -> Decision:
    return decide(facts, present, supported, failed or [], workers, FITS if fits is None else fits)


def test_a_browser_that_plays_the_original_gets_direct_play() -> None:
    assert pick(['original', 'remux', 'transcode']) == Decision('direct', 'video')


def test_an_original_that_gave_no_picture_is_skipped_for_the_remux() -> None:
    assert pick(['original', 'remux'], failed=['original']) == Decision('remux', 'video')


def test_a_remux_is_chosen_only_with_a_live_remux_worker() -> None:
    down = Workers(remux=False, nvenc=True)
    assert pick(['remux'], workers=ALL_UP) == Decision('remux', 'video')
    assert pick(['remux'], workers=down) == Decision('none', reason='media_service_down')


def test_a_remux_that_cannot_be_made_falls_to_the_transcode_when_the_browser_takes_it() -> None:
    down = Workers(remux=False, nvenc=True)
    assert pick(['remux', 'transcode'], workers=down) == Decision('transcode', 'hls')


def test_a_remux_that_failed_goes_to_the_transcode() -> None:
    assert pick(['remux', 'transcode'], failed=['remux']) == Decision('transcode', 'hls')


def test_a_transcode_needs_a_proven_encoder() -> None:
    assert pick(['transcode']) == Decision('transcode', 'hls')
    none = Workers(remux=True, nvenc=False)
    assert pick(['transcode'], workers=none) == Decision('none', reason='no_encoder')


def test_a_video_over_the_duration_bound_is_too_long() -> None:
    five_hours = replace(IPHONE, duration_s=5 * 3600.0)
    assert pick(['transcode'], facts=five_hours) == Decision('none', reason='too_long')
    edge = replace(IPHONE, duration_s=MEDIA_TRANSCODE_MAX_DURATION_S)
    assert pick(['transcode'], facts=edge) == Decision('transcode', 'hls')


def test_the_duration_bound_is_the_soft_limit_times_the_assumed_speed() -> None:
    assert MEDIA_TRANSCODE_MIN_SPEED == 2.0
    assert MEDIA_TRANSCODE_MAX_DURATION_S == 7_200 * 2.0


def test_a_version_that_does_not_fit_the_cache_is_refused_for_its_mode() -> None:
    assert pick(['remux'], fits={'remux': False}) == Decision('none', reason='too_large_for_cache')
    assert pick(['transcode'], fits={'transcode': False}) == Decision(
        'none', reason='too_large_for_cache'
    )


def test_a_missing_source_beats_every_other_rule() -> None:
    assert pick(['original', 'remux', 'transcode'], present=False) == Decision(
        'none', reason='source_missing'
    )


def test_every_key_failed_is_all_failed() -> None:
    assert pick(['original', 'transcode'], failed=['original', 'transcode']) == Decision(
        'none', reason='all_failed'
    )


def test_nothing_supported_is_browser_cannot_play() -> None:
    assert pick([]) == Decision('none', reason='browser_cannot_play')


def test_prores_is_never_remuxed_even_when_a_client_says_it_can_play_one() -> None:
    assert pick(['remux'], facts=PRORES) == Decision('none', reason='browser_cannot_play')
    assert pick(['remux', 'transcode'], facts=PRORES) == Decision('transcode', 'hls')


def test_when_nothing_works_the_reason_is_the_first_preferred_mode_that_was_refused() -> None:
    nothing = Workers(remux=False, nvenc=False)
    assert pick(['remux', 'transcode'], workers=nothing) == Decision(
        'none', reason='media_service_down'
    )


def test_a_file_the_scan_read_no_container_from_is_never_prepared() -> None:
    """A text file saved as ``x.mp4`` is stored with no container: ``ffmpeg.input_args`` refuses it,
    so no remux or transcode may be offered (it would start a job that can only fail)."""
    unread = replace(IPHONE, container=None, codec=None, codec_string=None, audio_codec=None)
    refused = Decision('none', reason='unsupported_input')
    assert pick(['remux'], facts=unread) == refused
    assert pick(['transcode'], facts=unread) == refused
    assert pick(['remux', 'transcode'], facts=unread) == refused
    assert pick(['original', 'remux', 'transcode'], failed=['original'], facts=unread) == refused
    assert pick(['original', 'remux', 'transcode'], facts=unread) == Decision('direct', 'video')
    assert unavailable_note('unsupported_input', unread) == (
        'This video file could not be read for conversion.'
    )


def test_the_unsupported_modes_never_win_over_a_supported_one_later_in_the_order() -> None:
    assert pick(['transcode', 'original']) == Decision('direct', 'video')


# --- sentences ----------------------------------------------------------------------------------


def test_each_reason_has_its_own_sentence_without_a_path() -> None:
    sentences = {reason: unavailable_note(reason, IPHONE) for reason in get_args(Reason)}
    assert len(set(sentences.values())) == len(sentences)
    for sentence in sentences.values():
        assert '/' not in sentence
        assert sentence.endswith('.')


def test_the_served_sentences_are_the_owner_s_words() -> None:
    assert unavailable_note('no_encoder', IPHONE) == (
        "This browser cannot play this video's format (HEVC (H.265)), and this server has no "
        'working video encoder to convert it.'
    )
    assert unavailable_note('too_long', IPHONE) == (
        'This video is too long to convert here (4 hours at most).'
    )
    assert state_note('remux', 'preparing') == 'Preparing this video for your browser'
    assert state_note('transcode', 'preparing', ready_s=80.0, duration_s=245.0) == (
        'Preparing this video for your browser: 1:20 of 4:05 ready'
    )
    assert state_note('transcode', 'preparing', ready_s=None, duration_s=245.0) == (
        'Waiting for another video to finish preparing'
    )
    assert state_note('transcode', 'failed', failure='unsupported_input') == (
        'This video file could not be read for conversion.'
    )
    assert state_note('transcode', 'failed', failure='timeout') == (
        'Preparing this video took too long. Try again.'
    )


@pytest.mark.parametrize('mode', ['direct', 'remux', 'transcode'])
def test_every_state_and_failure_sentence_is_free_of_paths(mode: Mode) -> None:
    failures = [
        'unsupported_input',
        'timeout',
        'source_unreadable',
        'out_of_space',
        'encoder_unavailable',
        'cancelled',
        'job_lost',
        None,
    ]
    notes = [state_note(mode, 'failed', failure=f) for f in failures]
    notes += [state_note(mode, s, ready_s=3.0, duration_s=9.0) for s in get_args(State)]
    assert all('/' not in note for note in notes)


# --- the table: every codec class of set V against the three browser profiles of the kit ---------------------

_MANIFEST = Path(__file__).parents[2] / 'scripts' / 'datasets' / 'manifests' / 'video_set_v.json'
_QUICKTIME = {'.mp4': 'mp4', '.m4v': 'mp4', '.mov': 'mov'}
_STRINGS = {
    'avc1': 'avc1.640028',
    'hvc1': 'hvc1.1.6.L120.B0',
    'av01': 'av01.0.08M.08',
    'vp09': 'vp09.00.10.08',
    'apch': 'apch',
}
_TRANSFERS = {'smpte2084': 'pq', 'arib-std-b67': 'hlg'}


def _scanned(entry: dict[str, Any]) -> VideoFacts:
    """What the scan stores for a set V file (the facts are ffprobe's; the strings are the ones the scan writes)."""
    probed = entry['facts']
    fourcc = probed['codec_tag']
    deep = '10' in str(probed.get('pix_fmt', ''))
    string = _STRINGS[fourcc]
    if deep and fourcc == 'hvc1':
        string = 'hvc1.2.4.L153.B0'
    audio = probed.get('audio_codec')
    return VideoFacts(
        container=_QUICKTIME[Path(entry['path']).suffix],
        codec=fourcc,
        codec_string=string,
        audio_codec=None if audio is None else ('mp4a.40.2' if audio == 'aac' else audio),
        bit_depth=10 if deep else 8,
        transfer=_TRANSFERS.get(probed.get('transfer'), 'sdr'),
        width=probed['width'],
        height=probed['height'],
        rotation_deg=0,
        frame_rate=probed.get('fps', 30.0),
        size_bytes=50_000_000,
        duration_s=probed['duration_s'],
    )


def _set_v_classes() -> list[tuple[str, VideoFacts]]:
    """One scanned file per (codec class, container) of set V's QuickTime-family videos."""
    seen: dict[tuple[str, str], VideoFacts] = {}
    for entry in json.loads(_MANIFEST.read_text())['files']:
        probed = entry['facts']
        suffix = Path(entry['path']).suffix
        if 'video_codec' not in probed or suffix not in _QUICKTIME or 'codec_tag' not in probed:
            continue
        if probed['codec_tag'] not in _STRINGS:
            continue
        seen.setdefault((codec_class_of(probed), _QUICKTIME[suffix]), _scanned(entry))
    return sorted((f'{cls}.{box}', facts) for (cls, box), facts in seen.items())


def _probe_types(facts: VideoFacts) -> list[dict[str, Any]]:
    """The probes as the player reports them, with the audio each one names."""
    return [
        {
            'key': spec.key,
            'video': None if spec.video is None else {'content_type': spec.video.content_type},
            'audio': None if spec.audio is None else spec.audio.content_type,
        }
        for spec in probe_specs(facts, transcode_on=True)
    ]


def _plays(profile: kit.Profile, probe: dict[str, Any]) -> bool:
    """A browser says yes to a probe when it decodes the video's family and every codec of its sound."""
    video = probe['video']
    if video is None or kit.content_type_family(video['content_type']) not in profile.decodes:
        return False
    audio = probe['audio']
    return audio is None or any(f'"{codec}"' in audio for codec in BROWSER_AUDIO)


def _table(facts: VideoFacts, profile: kit.Profile) -> str:
    """Jellyfin's table written out from the facts, not from the code under test: a family the browser does
    not decode is re-encoded, sound it cannot decode is re-encoded in a copy of the picture, else the file plays."""
    family = codec_family(facts)
    if family is None or family not in profile.decodes:
        return 'transcode'
    odd_sound = facts.audio_codec is not None and facts.audio_codec not in BROWSER_AUDIO
    return 'remux' if odd_sound else 'direct'


def test_the_table_has_every_codec_family_of_the_kit_s_profiles() -> None:
    families = {codec_family(facts) for _, facts in _set_v_classes()}
    assert families >= {'h264', 'hevc', 'av1', 'prores'}


@pytest.mark.parametrize(
    ('name', 'facts'), _set_v_classes(), ids=[name for name, _ in _set_v_classes()]
)
@pytest.mark.parametrize('profile', kit.PROFILES, ids=[p.name for p in kit.PROFILES])
def test_the_served_mode_of_each_codec_class_in_each_browser_profile_is_the_table(
    name: str, facts: VideoFacts, profile: kit.Profile
) -> None:
    supported = [p['key'] for p in _probe_types(facts) if _plays(profile, p)]
    assert pick(supported, facts=facts).mode == _table(facts, profile), name


def test_av1_is_a_decode_class_and_never_an_encode_target() -> None:
    """The cards of this host decode AV1 and HEVC but cannot encode AV1 (INTERFACE fact 4): AV1 plays direct in
    a browser that decodes it, is re-encoded as H.264 for one that does not, and nothing is ever encoded as AV1."""
    av1 = replace(IPHONE, codec='av01', codec_string='av01.0.08M.08', container='mp4')
    assert codec_family(av1) == 'av1'
    chrome, safari = kit.PROFILES[0], kit.PROFILES[2]
    assert pick([p['key'] for p in _probe_types(av1) if _plays(chrome, p)], facts=av1) == Decision(
        'direct', 'video'
    )
    assert pick([p['key'] for p in _probe_types(av1) if _plays(safari, p)], facts=av1) == Decision(
        'transcode', 'hls'
    )
    assert TRANSCODE_TARGET_FAMILY == 'h264'
    assert TRANSCODE_VIDEO_STRING.startswith('avc1.')
    assert all(spec.mime.count('av01') == 0 for spec in probe_specs(av1, transcode_on=True)[1:])


@pytest.mark.parametrize(
    ('changes', 'version'),
    [
        ({'codec': 'avc1', 'codec_string': 'avc1.640028', 'container': 'mp4'}, 'none'),
        ({'codec': 'avc1', 'codec_string': 'avc1.640028', 'container': 'mov'}, 'remux'),
        (
            {
                'codec': 'avc1',
                'codec_string': 'avc1.640028',
                'container': 'mp4',
                'audio_codec': 'pcm_s16le',
            },
            'remux',
        ),
        (
            {'codec': 'avc1', 'codec_string': 'avc1.640028', 'container': 'mp4', 'transfer': 'hlg'},
            'transcode',
        ),
        (
            {'codec': 'avc1', 'codec_string': 'avc1.640028', 'container': 'mp4', 'bit_depth': 10},
            'transcode',
        ),
        ({'container': 'mov'}, 'transcode'),
        ({'codec': 'av01', 'codec_string': 'av01.0.08M.08', 'container': 'mp4'}, 'transcode'),
        ({'codec': 'vp09', 'codec_string': 'vp09.00.10.08', 'container': 'mp4'}, 'transcode'),
        ({'codec': 'apch', 'codec_string': 'apch', 'container': 'mov'}, 'transcode'),
        ({'container': None, 'codec': None, 'codec_string': None}, 'none'),
    ],
)
def test_the_version_made_ahead_is_the_one_every_browser_plays(
    changes: dict[str, Any], version: str
) -> None:
    assert universal_version(replace(IPHONE, **changes)) == version
