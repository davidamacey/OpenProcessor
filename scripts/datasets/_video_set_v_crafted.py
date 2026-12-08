"""Video set V: crafted bad videos, Android motion photos and Live Photo pairs."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Final

from scripts.bench._eval_sets_ch9 import ExifToolSession, Source as MotionSource, WorkTree
from scripts.bench._eval_sets_media import CRAFTED, MOTION_GOOD, make_motion, write_motion_photo
from scripts.datasets._common import FetchError
from scripts.datasets._video_set_v_core import (
    EXIFTOOL_TIMEOUT_S,
    LIVE_COLLISIONS,
    LIVE_PAIRS,
    MOTION_GOOD_TOTAL,
    SOURCES,
    new_entry,
    probe_facts,
)
from scripts.datasets._video_set_v_ffmpeg import run_ffmpeg
from scripts.lib.ffmpeg_run import run_tool


CRAFTED_BASE_ARGS: Final = [
    *('-hide_banner', '-nostdin', '-y', '-loglevel', 'error', '-f', 'lavfi', '-i'),
    'testsrc2=size=640x360:rate=30:duration=2', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
]  # fmt: skip


SEVEN_HOURS_S: Final = 7 * 3600


FRAME_SIDE: Final = 20000


MAX_SAMPLE: Final = 0x80000000


def iter_boxes(
    data: bytes, start: int = 0, end: int | None = None
) -> list[tuple[str, int, int, int]]:
    """``(type, offset, size, header length)`` of the boxes in ``data[start:end]``; a box that runs past ``end``
    is clipped to it, so a truncated file still shows its last box."""
    stop = len(data) if end is None else end
    found = []
    pos = start
    while pos + 8 <= stop:
        size = int.from_bytes(data[pos : pos + 4], 'big')
        kind = data[pos + 4 : pos + 8].decode('latin-1')
        header = 8
        if size == 1 and pos + 16 <= stop:
            size, header = int.from_bytes(data[pos + 8 : pos + 16], 'big'), 16
        elif size == 0:
            size = stop - pos
        if size < header:
            break
        found.append((kind, pos, min(size, stop - pos), header))
        pos += size
    return found


def find_box(data: bytes, path: tuple[str, ...]) -> tuple[int, int, int] | None:
    """``(offset, size, header length)`` of the box at ``path`` (``moov``, ``trak``, ... ``stco``), first match."""
    start, end = 0, len(data)
    box: tuple[int, int, int] | None = None
    for name in path:
        hit = next(((o, s, h) for k, o, s, h in iter_boxes(data, start, end) if k == name), None)
        if hit is None:
            return None
        box = hit
        start, end = hit[0] + hit[2], hit[0] + hit[1]
    return box


def _u32(buf: bytearray | bytes, at: int) -> int:
    return int.from_bytes(buf[at : at + 4], 'big')


def _put32(buf: bytearray, at: int, value: int) -> None:
    buf[at : at + 4] = value.to_bytes(4, 'big')


def _payload(data: bytes, path: tuple[str, ...]) -> int:
    box = find_box(data, path)
    if box is None:
        raise FetchError(f'the base file has no {"/".join(path)} box')
    return box[0] + box[2]


TRAK = ('moov', 'trak')


PATHS: Final = {
    'mvhd': ('moov', 'mvhd'), 'tkhd': (*TRAK, 'tkhd'), 'mdhd': (*TRAK, 'mdia', 'mdhd'),
    'stsd': (*TRAK, 'mdia', 'minf', 'stbl', 'stsd'), 'stsz': (*TRAK, 'mdia', 'minf', 'stbl', 'stsz'),
    'stco': (*TRAK, 'mdia', 'minf', 'stbl', 'stco'),
}  # fmt: skip


def set_durations(data: bytes, seconds: int) -> bytes:
    """mvhd, tkhd (movie timescale) and mdhd (track timescale) durations of a version 0 file, in seconds."""
    buf = bytearray(data)
    mvhd, tkhd, mdhd = (_payload(data, PATHS[k]) for k in ('mvhd', 'tkhd', 'mdhd'))
    if buf[mvhd] or buf[tkhd] or buf[mdhd]:
        raise FetchError(
            'the base file uses 64-bit box versions; the patches here are for version 0'
        )
    movie_scale, track_scale = _u32(buf, mvhd + 12), _u32(buf, mdhd + 12)
    _put32(buf, mvhd + 16, seconds * movie_scale)
    _put32(buf, tkhd + 20, seconds * movie_scale)
    _put32(buf, mdhd + 16, seconds * track_scale)
    return bytes(buf)


def set_frame(data: bytes, side: int) -> bytes:
    """The picture size in the track header (16.16 fixed point) and in the sample entry (two 16-bit fields)."""
    buf = bytearray(data)
    tkhd = _payload(data, PATHS['tkhd'])
    _put32(buf, tkhd + 76, side << 16)
    _put32(buf, tkhd + 80, side << 16)
    entry = (
        _payload(data, PATHS['stsd']) + 8
    )  # past version/flags and the entry count: the first sample entry
    buf[entry + 32 : entry + 36] = side.to_bytes(2, 'big') * 2
    return bytes(buf)


def craft_video(case: str, base: bytes) -> bytes:
    """The bytes of one crafted bad video made from the valid ``base``."""
    if case == 'not_a_video':
        return b'This is plain text, not a video.\n' * 8
    moov = find_box(base, ('moov',))
    if moov is None:
        raise FetchError('the base file has no moov box')
    if case == 'truncated_moov':
        return base[: moov[0] + moov[1] // 2]
    if case == 'no_moov':
        return base[: moov[0] + 4] + b'free' + base[moov[0] + 8 :]
    if case == 'duration_zero':
        return set_durations(base, 0)
    if case == 'duration_seven_hours':
        return set_durations(base, SEVEN_HOURS_S)
    if case == 'frame_20000_square':
        return set_frame(base, FRAME_SIDE)
    buf = bytearray(base)
    if case == 'sample_offset_past_end':
        _put32(buf, _payload(base, PATHS['stco']) + 8, len(base) + 4096)
    elif case == 'sample_size_2gib':
        stsz = _payload(base, PATHS['stsz'])
        _put32(buf, stsz + 4 if _u32(base, stsz + 4) else stsz + 12, MAX_SAMPLE)
    else:
        raise FetchError(f'unknown crafted case {case!r}')
    return bytes(buf)


CRAFTED_VIDEOS: Final = {
    'not_a_video': 'video_unreadable', 'truncated_moov': 'video_unreadable', 'no_moov': 'video_unreadable',
    'sample_offset_past_end': 'video_unreadable', 'sample_size_2gib': 'video_unreadable',
    'duration_zero': 'video_unreadable', 'frame_20000_square': 'video_too_large',
    'duration_seven_hours': 'video_too_long',
}  # fmt: skip


def crafted_facts(data: bytes) -> dict[str, Any]:
    """What a crafted file claims, read back from its boxes (the check ``--verify`` makes)."""
    facts: dict[str, Any] = {'has_moov': find_box(data, ('moov',)) is not None}
    if not facts['has_moov'] or any(find_box(data, PATHS[k]) is None for k in PATHS):
        return facts
    mvhd, tkhd = _payload(data, PATHS['mvhd']), _payload(data, PATHS['tkhd'])
    facts.update(
        duration_s=_u32(data, mvhd + 16) / max(_u32(data, mvhd + 12), 1),
        width=_u32(data, tkhd + 76) >> 16,
        height=_u32(data, tkhd + 80) >> 16,
        first_chunk_offset=_u32(data, _payload(data, PATHS['stco']) + 8),
        file_size=len(data),
    )
    stsz = _payload(data, PATHS['stsz'])
    facts['first_sample_size'] = _u32(data, stsz + 4) or _u32(data, stsz + 12)
    return facts


def _moov_runs_past_the_end(data: bytes) -> bool:
    moov = find_box(data, ('moov',))
    return moov is not None and _u32(data, moov[0]) > len(data) - moov[0]


def crafted_holds(case: str, data: bytes) -> bool:
    """Whether ``data`` shows the property its case promises."""
    facts = crafted_facts(data)
    checks = {
        'not_a_video': lambda: data.startswith(b'This is plain text') and not facts['has_moov'],
        'truncated_moov': lambda: facts['has_moov'] and _moov_runs_past_the_end(data),
        'no_moov': lambda: not facts['has_moov'],
        'sample_offset_past_end': lambda: facts.get('first_chunk_offset', 0) > len(data),
        'sample_size_2gib': lambda: facts.get('first_sample_size') == MAX_SAMPLE,
        'duration_zero': lambda: facts.get('duration_s') == 0,
        'frame_20000_square': lambda: (
            (facts.get('width'), facts.get('height')) == (FRAME_SIDE, FRAME_SIDE)
        ),
        'duration_seven_hours': lambda: facts.get('duration_s') == SEVEN_HOURS_S,
    }
    return bool(checks[case]())


def build_crafted_videos(root: Path, ffmpeg: str) -> list[dict[str, Any]]:
    """Eight crafted bad videos cut from one small valid file made by the product ffmpeg."""
    folder = root / 'crafted'
    folder.mkdir(parents=True, exist_ok=True)
    base_path = folder / 'partial_base.mp4'
    run_ffmpeg(ffmpeg, [*CRAFTED_BASE_ARGS, str(base_path)])
    base = base_path.read_bytes()
    base_path.unlink()
    src = SOURCES['crafted']
    entries = []
    for case, refusal in CRAFTED_VIDEOS.items():
        data = craft_video(case, base)
        if not crafted_holds(case, data):
            raise FetchError(f'crafted case {case} does not show its property')
        path = folder / f'{case}.mp4'
        path.write_bytes(data)
        entries.append(new_entry(f'crafted_{case}', path, root, 'video_crafted', src, source_url=src.page,
                                 licence_text='CC0 1.0', expected_refusal=refusal, case=case))  # fmt: skip
        entries[-1]['truth_ok'] = False
    return entries


APPLE_MODEL: Final = 'iPhone 15 Pro'


MOTION_CASE_REFUSAL: Final = {
    'length_past_the_file': 'outside_file', 'length_is_the_file_size': 'outside_file',
    'length_is_the_file_size_plus_one': 'outside_file', 'start_inside_the_jpeg_data': 'image_end',
    'start_ten_bytes_before_the_jpeg_end': 'image_end', 'length_minus_one': 'bad_directory',
    'length_minus_one_thousand': 'bad_directory', 'length_int64_max': 'too_large',
    'length_wraps_32_bits': 'too_large', 'length_zero': 'empty', 'length_not_a_number': 'bad_directory',
    'padding_past_the_end': 'outside_file',
    # the older MicroVideo form (a Pixel 2 and 3 file) counts the clip from the end of the file
    'micro_offset_past_the_file': 'outside_file', 'micro_offset_zero': 'empty',
}  # fmt: skip


MICRO_PAST_FILE: Final = 60_000_000


def legacy_packet(offset: int) -> str:
    """The XMP of the older Pixel form: ``GCamera:MicroVideo`` and the clip's length counted from the file end."""
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
        'xmlns:GCamera="http://ns.google.com/photos/1.0/camera/" GCamera:MicroVideo="1" '
        f'GCamera:MicroVideoVersion="1" GCamera:MicroVideoOffset="{offset}" '
        'GCamera:MicroVideoPresentationTimestampUs="0"/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    )


def apple_makernote(content_id: str) -> bytes:
    """An Apple maker note holding only tag 0x0011 ``ContentIdentifier`` (https://exiftool.org/TagNames/Apple.html):
    the ``Apple iOS`` header, a big-endian IFD of one ASCII entry, its value after the IFD; offsets count from the
    start of the note. ExifTool cannot create the tag in a file without a maker note, so the note is written whole."""
    value = content_id.encode('ascii') + b'\x00'
    entry = (
        (0x0011).to_bytes(2, 'big')
        + (2).to_bytes(2, 'big')
        + len(value).to_bytes(4, 'big')
        + (32).to_bytes(4, 'big')
    )
    return b'Apple iOS\x00\x00\x01MM' + (1).to_bytes(2, 'big') + entry + bytes(4) + value


def live_ids(n: int) -> list[str]:
    """``n`` stable content identifiers (UUIDs, upper case as an iPhone writes them)."""
    return [str(uuid.uuid5(uuid.NAMESPACE_URL, f'video_set_v/live/{i}')).upper() for i in range(n)]


def exiftool_still_args(exiftool: str, still: str, note: str) -> list[str]:
    # -m (ignoreMinorErrors, exiftool.org/exiftool_pod.html): some Commons stills carry an InteropIFD pointer that
    # ExifTool reports as a minor error and would otherwise refuse to rewrite (IMG_0020, 1 Dec 2026).
    return [
        exiftool,
        '-m',
        '-overwrite_original',
        '-Make=Apple',
        f'-Model={APPLE_MODEL}',
        f'-MakerNotes<={note}',
        still,
    ]


def exiftool_clip_args(exiftool: str, clip: str, content_id: str) -> list[str]:
    return [exiftool, '-overwrite_original', f'-Keys:ContentIdentifier={content_id}', clip]


def motion_plan() -> list[tuple[str, str | None, int, str]]:
    """``(file name, case, clip index, form)`` of every Android file in the order the stills are given out. The
    first 20 are what chapter 9's ``make_motion`` writes (8 good, its crafted cases, the padding case); the rest
    are good files up to ``MOTION_GOOD_TOTAL``, then two good and two crafted files of the older ``MicroVideo`` form."""
    plan: list[tuple[str, str | None, int, str]] = [
        (f'good{i:02d}MP.jpg', None, 0, 'make') for i in range(MOTION_GOOD)
    ]
    plan += [(f'bad_{case}MP.jpg', case, 0, 'make') for case in (*CRAFTED, 'padding_past_the_end')]
    plan += [
        (f'good{i:02d}MP.jpg', None, i, 'android') for i in range(MOTION_GOOD, MOTION_GOOD_TOTAL)
    ]
    plan += [(f'legacy_good{i:02d}MP.jpg', None, i, 'micro') for i in range(2)]
    plan += [
        (f'bad_{case}MP.jpg', case, 0, 'micro')
        for case in ('micro_offset_past_the_file', 'micro_offset_zero')
    ]
    return plan


def micro_offset(case: str | None, clip_len: int) -> int:
    """The ``MicroVideoOffset`` of an older-form file: the clip's length, or a crafted claim."""
    return {'micro_offset_past_the_file': MICRO_PAST_FILE, 'micro_offset_zero': 0}.get(
        case or '', clip_len
    )


def _licence_fields(parents: list[dict[str, Any]]) -> dict[str, Any]:
    first = parents[0]
    return {
        'author': '; '.join(dict.fromkeys(p['author'] for p in parents)), 'licence': first['licence'],
        'basis': first['licence_basis'], 'licence_text': first['licence_text'],
        'also_licences': list(dict.fromkeys(p['licence'] for p in parents[1:] if p['licence'] != first['licence'])),
    }  # fmt: skip


def _file_entry(
    root: Path, path: Path, entry_id: str, kind: str, parents: list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    fields = _licence_fields(parents)
    entry = new_entry(entry_id, path, root, kind, SOURCES[parents[0]['source_id']], source_url=parents[0]['source_url'],
                      derived_from=[p['id'] for p in parents], **fields, **extra)  # fmt: skip
    entry['truth_ok'] = False
    return entry


def build_android(
    root: Path, stills: list[dict[str, Any]], clips: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The motion-photo files of ``motion_plan``: chapter 9's ``make_motion`` writes the first 20 (good files and
    its crafted range cases), ``write_motion_photo`` the other good ones, and the older form is written here."""
    plan = motion_plan()
    paths = [root / s['path'] for s in stills[: len(plan)]]
    clip_bytes = [(root / c['path']).read_bytes() for c in clips]
    tree = WorkTree(root / 'live_motion')
    sources = [
        MotionSource(
            'commons-stills', 'https://commons.wikimedia.org/', 'per file; see the set manifest'
        )
    ]
    with ExifToolSession() as exif:
        make_motion(
            tree, paths[: MOTION_GOOD + len(CRAFTED) + 1], root / clips[0]['path'], sources, exif
        )
        for index, (name, case, clip, form) in enumerate(plan):
            if form == 'android':
                write_motion_photo(tree, exif, paths[index], clip_bytes[clip], name, None)
            elif form == 'micro':
                out = tree.copy(paths[index], 'motion', 'photos', name)
                exif.write_xmp(
                    out, legacy_packet(micro_offset(case, len(clip_bytes[clip]))).encode()
                )
                with out.open('ab') as handle:
                    handle.write(clip_bytes[clip])
    folder = tree.under('motion', 'photos')
    return [
        _file_entry(root, folder / name, f'm_{Path(name).stem}', 'motion' if case is None else 'motion_crafted',
                    [stills[index], clips[clip]], case=case,
                    expected_refusal=MOTION_CASE_REFUSAL[case] if case else None, form=form)
        for index, (name, case, clip, form) in enumerate(plan)
    ]  # fmt: skip


def build_live(
    root: Path, stills: list[dict[str, Any]], clips: list[dict[str, Any]], exiftool: str
) -> list[dict[str, Any]]:
    """30 Live Photo pairs (one ``ContentIdentifier`` in the still's Apple maker note and the clip's ``Keys``) and
    10 stem collisions: a still and a clip of the same stem with different identifiers."""
    ids = live_ids(LIVE_PAIRS + 2 * LIVE_COLLISIONS)
    scratch = root / 'live' / 'partial_note.bin'
    entries = []
    for n in range(LIVE_PAIRS + LIVE_COLLISIONS):
        pair = n < LIVE_PAIRS
        folder = root / 'live' / ('pairs' if pair else 'collisions')
        folder.mkdir(parents=True, exist_ok=True)
        stem = f'IMG_{n + 1:04d}'
        still_id = ids[n] if pair else ids[LIVE_PAIRS + 2 * (n - LIVE_PAIRS)]
        clip_id = ids[n] if pair else collision_clip_id(ids, n)
        still_path, clip_path = folder / f'{stem}.JPG', folder / f'{stem}.MOV'
        still_path.write_bytes((root / stills[n]['path']).read_bytes())
        clip_path.write_bytes((root / clips[n]['path']).read_bytes())
        scratch.write_bytes(apple_makernote(still_id))
        run_exiftool(exiftool_still_args(exiftool, str(still_path), str(scratch)))
        run_exiftool(exiftool_clip_args(exiftool, str(clip_path), clip_id))
        group = {'live_group': stem, 'stem_collision': not pair}
        entries.append(
            _file_entry(
                root,
                still_path,
                f'l_{stem}_still',
                'live_still',
                [stills[n]],
                content_identifier=still_id,
                **group,
            )
        )
        entries.append(
            _file_entry(
                root,
                clip_path,
                f'l_{stem}_clip',
                'live_clip',
                [clips[n]],
                content_identifier=clip_id,
                **group,
            )
        )
    scratch.unlink(missing_ok=True)
    return entries


def collision_clip_id(ids: list[str], n: int) -> str:
    """The clip identifier of stem collision ``n`` (the one after the still's)."""
    return ids[LIVE_PAIRS + 2 * (n - LIVE_PAIRS) + 1]


def build_live_motion(
    root: Path, doc: dict[str, Any], exiftool: str, ffmpeg: str
) -> list[dict[str, Any]]:
    files = doc['files']
    stills = sorted((e for e in files if e['kind'] == 'still'), key=lambda e: e['path'])
    need = len(motion_plan()) + LIVE_PAIRS + LIVE_COLLISIONS
    if len(stills) < need:
        raise FetchError(
            f'the motion and Live files need {need} Commons stills, the manifest has {len(stills)}'
        )
    motion = sorted(
        (e for e in files if e.get('derive', {}).get('op') == 'motion_clip'), key=lambda e: e['id']
    )
    live = sorted(
        (e for e in files if e.get('derive', {}).get('op') == 'live_clip'), key=lambda e: e['id']
    )
    entries = build_android(root, stills[: len(motion_plan())], motion)
    live_entries = build_live(root, stills[len(motion_plan()) :], live, exiftool)
    for entry in live_entries:
        if entry['kind'] == 'live_clip':
            entry['facts'] = probe_facts(ffmpeg, root / entry['path'])
    return [*entries, *live_entries]


def run_exiftool(args: list[str]) -> None:
    done = run_tool(args, EXIFTOOL_TIMEOUT_S)
    if done.returncode != 0:
        raise FetchError(f'exiftool failed: {done.stderr[-300:]}')
