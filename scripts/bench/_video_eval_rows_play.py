"""Video kit rows: playback, motion, trim, storage."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _video_rubrics as rub
from scripts.bench._eval_api import post_when_free, refuse, wait_job
from scripts.bench._video_eval_bars import (
    HOVER_AUDIO_STREAMS,
    HOVER_MAX_PIXELS,
    HOVER_MAX_SECONDS,
    JOB_TIMEOUT_S,
    MOTION_GOOD_NOT_PLAYING,
    MOTION_REFUSAL_WRONG,
    MOTION_WRONG_PAIRS,
    PLAYBACK_MODE_WRONG,
    PLAYBACK_NOT_SDR,
    STORAGE_BAR_VS_WALK,
    STORAGE_BUCKET_NOT_UNKNOWN,
    STORAGE_FREE_VS_DF,
    TRIM_COPY_FRAMES_OFF,
    TRIM_LOST_AFTER_RESCAN,
    TRIM_ORIGINAL_CHANGED,
    TRIM_SPAN_WRONG,
    judge_threshold,
)
from scripts.bench._video_eval_ctx import Ctx, Item, library_items, library_tiles
from scripts.bench._video_eval_names import (
    DERIVED_KINDS,
    ROUTE_CLIP,
    ROUTE_HLS,
    ROUTE_MOTION_PLAYBACK,
    ROUTE_PLAYBACK,
    ROUTE_STORAGE,
    ROUTE_TRIM,
    ROUTE_VIDEO,
)
from scripts.bench._video_eval_rows_search import CAPTION_TIME_TOLERANCE_S


if TYPE_CHECKING:
    from scripts.bench._video_set_v_input import VideoFile


PLAYBACK_POLL_S = 2.0


PLAYBACK_TIMEOUT_S = 900.0


PREVIEW_SAMPLE = 10  # hover previews fetched and probed


# The ISO base media family, the only videos chapter 14 accepts (INTERFACE fact 2): the server sends .mov as video/mp4 (the same boxes; MDN media container formats lists
# MP4 in Chrome, Firefox and Safari), so a browser that decodes the codec plays a .mov as it is.
ISO_CONTAINERS = frozenset({'mp4', 'm4v', 'mov', '3gp'})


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


# Sound a browser decodes inside an MP4 (MDN web audio codec guide, read 3 December 2026: AAC, MP3, Opus and FLAC in
# Chrome, Firefox and Safari; PCM only in WAV, so a copy of the picture with PCM sound is not played as it is).
# Two spellings of each: ffprobe's name (the manifest) and the RFC 6381 string a probe names.
BROWSER_AUDIO_FFPROBE = frozenset({'aac', 'mp3', 'opus', 'flac'})
BROWSER_AUDIO_STRINGS = frozenset(
    {'mp4a.40.2', 'mp4a.40.5', 'mp4a.40.29', 'mp4a.6B', 'mp4a.69', 'opus', 'flac'}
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


def audio_decoded(probe: dict[str, Any]) -> bool:
    """A probe's sound is one a browser decodes in MP4 (a probe with no sound is)."""
    audio = probe.get('audio')
    if not audio:
        return True
    match = re.search(r'codecs="([^"]+)"', audio['content_type'])
    return match is not None and match.group(1) in BROWSER_AUDIO_STRINGS


def probe_support(profile: Profile, probe_types: list[dict[str, Any]]) -> list[str]:
    """The probe keys this browser says yes to: the codec of the probe's video string is one it decodes and
    so is the sound it names (the browser's ``canPlayType`` answers for both).

    The transcode probe is H.264 HLS: every profile plays it. A probe with no video string is left out
    (the player then relies on ``canPlayType`` alone, which a fixed profile cannot answer)."""
    keys = []
    for probe in probe_types:
        video = probe.get('video')
        family = content_type_family(video['content_type']) if video else None
        if family in profile.decodes and audio_decoded(probe):
            keys.append(probe['key'])
    return keys


def expected_mode(
    codec_class: str, container: str, profile: Profile, audio_codec: str | None = None
) -> str:
    """What the decision table gives (Jellyfin's modes: direct play, direct stream, transcode): the file
    as it is when the browser decodes the video and the sound, a remux (a copy of the picture, the sound
    re-encoded) when only the sound is the problem, a transcode when the video is not decoded. ProRes is
    decoded by no browser. A file outside the ISO base media family has no container stored (chapter 14 scans
    only that family, INTERFACE fact 2), so the server has nothing to play: mode ``none``."""
    if container not in ISO_CONTAINERS:
        return 'none'
    if codec_family(codec_class) not in profile.decodes:
        return 'transcode'
    if audio_codec is not None and audio_codec not in BROWSER_AUDIO_FFPROBE:
        return 'remux'
    return 'direct'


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
    probe = rub.run_ffprobe(rub.ffprobe_of(ctx.ffmpeg, ctx.ffprobe), rub.colour_argv(whole))
    return rub.is_bt709(rub.parse_colour(probe))


def row_playback(ctx: Ctx) -> list[dict[str, Any]]:
    """The served mode of each codec class in each browser profile equals the decision table; a ProRes
    and an HDR file play after a transcode with SDR tags; a hover preview is at most 6 s, silent, 480 px."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
    first_of_class: dict[tuple[str, str, str | None], VideoFile] = {}
    for f in set_v.of_kind('clip'):
        if f.name in items:
            first_of_class.setdefault((f.codec_class, f.container, f.audio_codec), f)
    wrong: list[str] = []
    checks = 0
    for (cls, _, _), f in sorted(first_of_class.items(), key=lambda kv: tuple(map(str, kv[0]))):
        item = items[f.name]
        for profile in PROFILES:
            supported = probe_support(profile, item.detail.get('probe_types', []))
            plan = ctx.api.get(ROUTE_PLAYBACK.format(item.image_id), **_playback_query(supported))
            checks += 1
            if plan['mode'] != expected_mode(cls, f.container, profile, f.audio_codec):
                wrong.append(f'{f.name}/{profile.name}')
    sdr = [(f, items[f.name]) for (cls, _, _), f in first_of_class.items() if cls in SDR_CLASSES]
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
                rub.parse_media(
                    rub.run_ffprobe(rub.ffprobe_of(ctx.ffmpeg, ctx.ffprobe), rub.media_argv(path))
                )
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


def _motion_mode(ctx: Ctx, image_id: str) -> str:
    """The served playback mode of a motion photo's clip; ``none`` when the route answers 404 (the photo has no clip)."""
    try:
        return str(
            ctx.api.get(ROUTE_MOTION_PLAYBACK.format(image_id), **_playback_query(['original']))[
                'mode'
            ]
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return 'none'
        raise


def row_motion(ctx: Ctx) -> list[dict[str, Any]]:
    """Crafted range files refused with their code, good motion photos playing, no pairing of stem collisions."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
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
        if f.name not in items or _motion_mode(ctx, items[f.name].image_id) == 'none'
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
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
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
    facts = rub.parse_media(
        rub.run_ffprobe(rub.ffprobe_of(ctx.ffmpeg, ctx.ffprobe), rub.media_argv(path))
    )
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
