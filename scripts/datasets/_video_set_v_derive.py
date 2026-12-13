"""Video set V: subtitles and the derived encodes (ffmpeg argument lists, the job list, the derive stage)."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from scripts.datasets._common import FetchError, seeded_sample
from scripts.datasets._video_set_v_core import (
    LIVE_COLLISIONS,
    LIVE_PAIRS,
    MOTION_CLIP_S,
    MOTION_GOOD_TOTAL,
    PROBE_TIMEOUT_S,
    SEED,
    SOURCES,
    load_manifest,
    new_entry,
    probe_facts,
    save_manifest,
)
from scripts.datasets._video_set_v_crafted import build_crafted_videos, build_live_motion
from scripts.datasets._video_set_v_fetch import (
    DEFAULT_SAMPLE_BYTES,
    BudgetExceededError,
    merge_entries,
    select_sample,
)
from scripts.datasets._video_set_v_ffmpeg import (
    PLANTED_STRINGS,
    av1_1080p,
    burned_text,
    dashcam_h264,
    fps60,
    hdr10_excerpt,
    live_clip,
    motion_clip,
    mov_text,
    open_gop_h264,
    phone_h264,
    phone_hevc,
    pick_av1_encoder,
    rot90,
    run_ffmpeg,
    sidecar_video,
    speech,
    uhd4k,
    vfr_h264,
)
from scripts.lib.ffmpeg_run import ffmpeg_version, run_tool


if TYPE_CHECKING:
    import argparse
    from pathlib import Path


@dataclass(frozen=True)
class Cue:
    start_s: float
    end_s: float
    text: str


_TIME = re.compile(r'(\d+):(\d\d):(\d\d)[,.](\d{3})')


def _seconds(text: str) -> float:
    m = _TIME.fullmatch(text.strip())
    if m is None:
        raise FetchError(f'bad cue time {text!r}')
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000


def parse_srt(text: str) -> list[Cue]:
    """The cues of an SRT file (the caption truth of the films)."""
    cues = []
    for block in re.split(r'\n\s*\n', text.replace('\r\n', '\n').strip()):
        lines = [ln for ln in block.split('\n') if ln.strip()]
        timing = next((i for i, ln in enumerate(lines) if '-->' in ln), None)
        if timing is None:
            continue
        start, end = (_seconds(p) for p in lines[timing].split('-->'))
        cues.append(Cue(start, end, '\n'.join(lines[timing + 1 :])))
    return cues


def rebase_cues(cues: list[Cue], start_s: float, length_s: float) -> list[Cue]:
    """The cues of the window ``[start_s, start_s + length_s)``, clipped to it and shifted to its start."""
    out = []
    for c in cues:
        lo, hi = max(c.start_s, start_s), min(c.end_s, start_s + length_s)
        if hi > lo:
            out.append(Cue(round(lo - start_s, 3), round(hi - start_s, 3), c.text))
    return out


def _stamp(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    return (
        f'{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}'
    )


def format_srt(cues: list[Cue]) -> str:
    return ''.join(
        f'{i}\n{_stamp(c.start_s, ",")} --> {_stamp(c.end_s, ",")}\n{c.text}\n\n'
        for i, c in enumerate(cues, 1)
    )


def format_vtt(cues: list[Cue]) -> str:
    body = ''.join(
        f'{_stamp(c.start_s, ".")} --> {_stamp(c.end_s, ".")}\n{c.text}\n\n' for c in cues
    )
    return f'WEBVTT\n\n{body}'


def pick_windows(cues: list[Cue], n: int, length_s: float, min_cues: int = 3) -> list[float]:
    """Start times of ``n`` windows of ``length_s`` holding at least ``min_cues`` cues, in order, not overlapping
    while the film has room, then overlapping by half and then by three quarters of a window (the 12-minute Tears of
    Steel holds only 11 half-overlapping windows; each clip is still its own file with its own cues)."""
    starts: list[float] = []
    for step in (length_s, length_s / 2, length_s / 4):
        starts = []
        edge = 0.0
        for c in sorted(cues, key=lambda x: x.start_s):
            if c.start_s < edge:
                continue
            begin = c.start_s
            if len(rebase_cues(cues, begin, length_s)) >= min_cues:
                starts.append(round(begin, 3))
                edge = begin + step
            if len(starts) == n:
                return starts
    return starts


MBPS: Final = {
    'phone_h264': 4.0, 'phone_hevc': 2.5, 'av1_1080p': 2.0, 'rot90': 4.0, 'fps60': 6.0, 'uhd4k': 12.0,
    'hdr10_excerpt': 18.0, 'motion_clip': 4.0, 'live_clip': 4.0, 'text_h264': 4.0, 'mov_text': 2.5, 'sidecar_video': 2.5, 'speech': 1.5,
    'dashcam_h264': 6.0, 'dashcam_h264_long': 6.0, 'open_gop_h264': 3.0, 'vfr_h264': 3.0,
}  # fmt: skip


COUNTS: Final = {
    'phone_hevc': 60, 'av1_1080p': 10, 'rot90': 20, 'fps60': 10, 'uhd4k': 10, 'text_h264': 30, 'mov_text': 20,
    'sidecar_video': 20, 'speech': 30,
}  # fmt: skip


CAPTION_WINDOW_S: Final = 30.0
CAPTION_MIN_CUES: Final = 2
"""30 s clips holding two or more cues: the real subtitles of the two films (Tears of Steel 76 cues, Sintel's French
26) give 31 + 11 such windows, 42 for the 40 clips; 60 s with three cues gave 20 + 7 (counted 1 Dec 2026)."""


UHD_CLIP_S: Final = 10.0


AV1_CLIP_S: Final = 20.0


HDR_START_S: Final = 60.0


HDR_LENGTH_S: Final = 60.0


BURN_FILM: Final = 'sintel_1080p'
"""The film the burn-in clips are cut from (1080p, with sound, about 15 minutes)."""
BURN_CLIPS: Final = (
    ('dashcam_h264', 60.0, 60.0),
    ('dashcam_h264_long', 0.0, 600.0),
    ('open_gop_h264', 120.0, 20.0),
    ('vfr_h264', 150.0, 20.0),
)
"""``(op, start in the film, seconds)`` of the four clips of the video burn-in's checks (plan 15 section 4.11, rows W8
and W9): the 1-minute and 10-minute dash-camera encodes of the speed bar, an open-GOP and a variable-frame-rate
file that must take the full path."""


@dataclass
class DeriveJob:
    """One ffmpeg run: its output, inputs (manifest ids), argument list, size estimate and the files around it."""

    id: str
    op: str
    rel: str
    args: list[str]
    inputs: list[str]
    est_bytes: int
    support: dict[str, str] = field(default_factory=dict)
    sidecar: tuple[str, str] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _est(op: str, seconds: float) -> int:
    return int(MBPS[op] * 1e6 / 8 * seconds)


def _clip_seconds(entry: dict[str, Any]) -> float:
    return float(entry['facts'].get('duration_s') or 0.0)


class DerivePlanner:
    """Builds the card's derive jobs from the manifest's source entries; pure, no file is touched."""

    def __init__(self, files: list[dict[str, Any]], root: Path, *, encoder: str, threads: int, font: str,
                 films: dict[str, list[Cue]]) -> None:  # fmt: skip
        self.by_id = {e['id']: e for e in files}
        self.root, self.encoder, self.threads, self.font, self.films = (
            root,
            encoder,
            threads,
            font,
            films,
        )
        self.commons = sorted(
            e['id'] for e in files if e['source_id'] == 'commons' and e['kind'] == 'source'
        )

    def path(self, rel: str) -> str:
        return str(self.root / rel)

    def src(self, entry_id: str) -> str:
        return self.path(self.by_id[entry_id]['path'])

    def pick(self, ids: list[str], n: int, salt: int) -> list[str]:
        return sorted(seeded_sample(sorted(ids), n, SEED + salt))

    def phone(self) -> list[DeriveJob]:
        jobs = [
            DeriveJob(f'd_h264_{c}', 'phone_h264', f'derived/phone_h264/{c}.mp4',
                phone_h264(self.src(c), self.path(f'derived/phone_h264/{c}.mp4'), self.threads), [c],
                _est('phone_h264', _clip_seconds(self.by_id[c])))
            for c in self.commons
        ]  # fmt: skip
        for c in self.pick(self.commons, COUNTS['phone_hevc'], 1):
            rel = f'derived/phone_hevc/{c}.mov'
            jobs.append(DeriveJob(f'd_hevc_{c}', 'phone_hevc', rel, phone_hevc(self.src(c), self.path(rel), self.threads), [c],
                            _est('phone_hevc', _clip_seconds(self.by_id[c]))))  # fmt: skip
        return jobs

    def tos(self) -> list[DeriveJob]:
        tos = 'sintel_1080p'  # the AV1 class needs a 1080p source; the Tears of Steel file is 720p
        jobs = []
        for i in range(COUNTS['av1_1080p']):
            start = 30.0 + i * 55
            rel = f'derived/av1/tos_{i:02d}.mp4'
            jobs.append(DeriveJob(f'd_av1_{i:02d}', 'av1_1080p', rel,
                            av1_1080p(self.src(tos), start, AV1_CLIP_S, self.path(rel), self.encoder, self.threads),
                            [tos], _est('av1_1080p', AV1_CLIP_S), meta={'time_offset_s': start, 'encoder': self.encoder}))  # fmt: skip
        for i in range(COUNTS['uhd4k']):
            start = 60.0 + i * 50
            rel = f'derived/uhd4k/tos_{i:02d}.mp4'
            jobs.append(DeriveJob(f'd_uhd_{i:02d}', 'uhd4k', rel, uhd4k(self.src(tos), start, UHD_CLIP_S, self.path(rel), self.threads),
                            [tos], _est('uhd4k', UHD_CLIP_S),
                            meta={'time_offset_s': start, 'note': 'upscaled from 1080p; a decode class, not a detail test'}))  # fmt: skip
        return jobs

    def hdr(self) -> list[DeriveJob]:
        out = []
        for e in sorted(
            (
                e
                for e in self.by_id.values()
                if e['source_id'] == 'netflix' and e['kind'] == 'source'
            ),
            key=lambda e: e['id'],
        ):
            rel = f'derived/hdr10/{e["id"]}.mp4'
            out.append(DeriveJob(f'd_hdr_{e["id"]}', 'hdr10_excerpt', rel,
                           hdr10_excerpt(self.src(e['id']), HDR_START_S, HDR_LENGTH_S, self.path(rel), self.threads),
                           [e['id']], _est('hdr10_excerpt', HDR_LENGTH_S),
                           meta={'time_offset_s': HDR_START_S,
                                 'note': 'HDR10 PQ, BT.2020 container, P3-D65 mastering display, 1000 nit'}))  # fmt: skip
        return out

    def _caption_split(self) -> dict[str, list[float]]:
        """Window starts per film: the sparse film gives what it has up to half of the clips, the rest is filled
        from the other; refuses, with the counts, when the two films together cannot give them all."""
        total = 2 * COUNTS['mov_text']
        sintel = pick_windows(self.films['sintel'], total // 2, CAPTION_WINDOW_S, CAPTION_MIN_CUES)
        tos = pick_windows(
            self.films['tos'], total - len(sintel), CAPTION_WINDOW_S, CAPTION_MIN_CUES
        )
        if len(sintel) + len(tos) < total:
            raise FetchError(
                f'only {len(tos)} tos + {len(sintel)} sintel caption windows, {total} needed'
            )
        return {'tos': tos, 'sintel': sintel}

    def captions(self) -> list[DeriveJob]:
        """Embedded ``mov_text`` and sidecar ``.srt``/``.vtt`` clips: ``COUNTS['mov_text']`` of each in total.

        Sintel (sparse French subtitles) gives what it has up to half of the clips and Tears of Steel fills the
        rest. Inside a film the two kinds alternate; the kind counts are balanced across films."""
        jobs: list[DeriveJob] = []
        per_kind = COUNTS['mov_text']
        windows = self._caption_split()
        embedded = {'sintel': (len(windows['sintel']) + 1) // 2}
        embedded['tos'] = per_kind - embedded['sintel']
        for film, source_id in (('tos', 'tos_720p'), ('sintel', 'sintel_1080p')):
            cues = self.films[film]
            starts = windows[film]
            n_emb = embedded[film]
            seen_emb = seen_side = 0
            for i, start in enumerate(starts):
                window = rebase_cues(cues, start, CAPTION_WINDOW_S)
                caps = [{'start_s': c.start_s, 'end_s': c.end_s, 'text': c.text} for c in window]
                meta = {'time_offset_s': start, 'captions': caps}
                if (i + 1) * n_emb // len(starts) > i * n_emb // len(starts):
                    k = seen_emb
                    seen_emb += 1
                    srt_rel = f'derived/support/{film}_{k:02d}.srt'
                    rel = f'derived/mov_text/{film}_{k:02d}.mp4'
                    jobs.append(DeriveJob(f'd_movtext_{film}_{k:02d}', 'mov_text', rel,
                                    mov_text(self.src(source_id), start, CAPTION_WINDOW_S, self.path(srt_rel), self.path(rel), self.threads),
                                    [source_id], _est('mov_text', CAPTION_WINDOW_S), support={srt_rel: format_srt(window)},
                                    meta={**meta, 'caption_track': 'embedded'}))  # fmt: skip
                else:
                    j = seen_side
                    seen_side += 1
                    rel = f'derived/sidecar/{film}_{j:02d}.mp4'
                    ext = 'srt' if j % 2 == 0 else 'vtt'
                    text = format_srt(window) if ext == 'srt' else format_vtt(window)
                    jobs.append(DeriveJob(f'd_sidecar_{film}_{j:02d}', 'sidecar_video', rel,
                                    sidecar_video(self.src(source_id), start, CAPTION_WINDOW_S, self.path(rel), self.threads),
                                    [source_id], _est('sidecar_video', CAPTION_WINDOW_S),
                                    sidecar=(f'derived/sidecar/{film}_{j:02d}.{ext}', text),
                                    meta={**meta, 'caption_track': ext}))  # fmt: skip
        return jobs

    def speech_jobs(self) -> list[DeriveJob]:
        flacs = sorted(
            (
                e
                for e in self.by_id.values()
                if e['source_id'] == 'librispeech' and e['kind'] == 'audio'
            ),
            key=lambda e: e['id'],
        )
        clips = pick_speech_clips([self.by_id[c] for c in self.commons], COUNTS['speech'])
        jobs = []
        for clip, flac in zip(clips, flacs, strict=False):
            rel = f'derived/speech/{clip["id"]}__{flac["id"]}.mp4'
            jobs.append(DeriveJob(f'd_speech_{clip["id"]}', 'speech', rel,
                            speech(self.src(clip['id']), self.path(flac['path']), self.path(rel), self.threads),
                            [clip['id'], flac['id']], _est('speech', 35.0), meta={'transcript': flac.get('transcript', '')}))  # fmt: skip
        return jobs

    def stage_two(self, phone_ids: list[str]) -> list[DeriveJob]:
        """Jobs that read a phone-like file: rotation, 60 fps and the burned-in strings."""
        by_clip = {j.split('d_h264_', 1)[1]: j for j in phone_ids}
        jobs = []
        for c in self.pick(list(by_clip), COUNTS['rot90'], 2):
            rel = f'derived/rot90/{c}.mp4'
            jobs.append(DeriveJob(f'd_rot90_{c}', 'rot90', rel, rot90(self.path(f'derived/phone_h264/{c}.mp4'), self.path(rel)),
                            [by_clip[c]], _est('rot90', _clip_seconds(self.by_id[c])), meta={'rotation_deg': 90}))  # fmt: skip
        for c in self.pick(list(by_clip), COUNTS['fps60'], 3):
            rel = f'derived/fps60/{c}.mp4'
            jobs.append(DeriveJob(f'd_fps60_{c}', 'fps60', rel, fps60(self.path(f'derived/phone_h264/{c}.mp4'), self.path(rel), self.threads),
                            [by_clip[c]], _est('fps60', _clip_seconds(self.by_id[c]))))  # fmt: skip
        for i, c in enumerate(self.pick(list(by_clip), COUNTS['text_h264'], 4)):
            text = PLANTED_STRINGS[i]
            span = (1.0 + i % 4, 6.0 + i % 4)
            rel, txt = f'derived/text/{c}.mp4', f'derived/support/text_{i:02d}.txt'
            jobs.append(DeriveJob(f'd_text_{c}', 'text_h264', rel,
                            burned_text(self.path(f'derived/phone_h264/{c}.mp4'), self.path(txt), self.font, span, self.path(rel), self.threads),
                            [by_clip[c]], _est('text_h264', _clip_seconds(self.by_id[c])), support={txt: text},
                            meta={'text_spans': [{'text': text, 'start_s': span[0], 'end_s': span[1]}]}))  # fmt: skip
        return jobs

    def media_clips(self) -> list[DeriveJob]:
        """Three-second clips for the Android motion photos and the Live Photo pairs."""
        jobs = []
        for c in self.pick(self.commons, MOTION_GOOD_TOTAL, 5):
            rel = f'derived/motion_clip/{c}.mp4'
            jobs.append(DeriveJob(f'd_motion_{c}', 'motion_clip', rel, motion_clip(self.src(c), 1.0, self.path(rel), self.threads),
                            [c], _est('motion_clip', MOTION_CLIP_S), meta={'time_offset_s': 1.0}))  # fmt: skip
        for c in self.pick(self.commons, LIVE_PAIRS + LIVE_COLLISIONS, 6):
            rel = f'derived/live_clip/{c}.mov'
            jobs.append(DeriveJob(f'd_live_{c}', 'live_clip', rel, live_clip(self.src(c), 1.0, self.path(rel), self.threads),
                            [c], _est('live_clip', MOTION_CLIP_S), meta={'time_offset_s': 1.0}))  # fmt: skip
        return jobs

    def burn_clips(self) -> list[DeriveJob]:
        """The clips of the video burn-in's checks (:data:`BURN_CLIPS`)."""
        builders = {'dashcam_h264': dashcam_h264, 'dashcam_h264_long': dashcam_h264,
                    'open_gop_h264': open_gop_h264, 'vfr_h264': vfr_h264}  # fmt: skip
        jobs = []
        for op, start, length in BURN_CLIPS:
            rel = f'derived/burn/{op}.mp4'
            args = builders[op](self.src(BURN_FILM), start, length, self.path(rel), self.threads)
            jobs.append(DeriveJob(f'd_{op}', op, rel, args, [BURN_FILM], _est(op, length),
                                  meta={'time_offset_s': start}))  # fmt: skip
        return jobs

    def stage_one(self) -> list[DeriveJob]:
        return [
            *self.phone(),
            *self.tos(),
            *self.hdr(),
            *self.captions(),
            *self.speech_jobs(),
            *self.media_clips(),
            *self.burn_clips(),
        ]


def pick_speech_clips(commons: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """CC0 and public-domain clips first (the card asks for 30 CC0 clips), then the others by id."""
    free = sorted((c for c in commons if c['licence'] in {'CC0-1.0', 'PD'}), key=lambda c: c['id'])
    rest = sorted(
        (c for c in commons if c['licence'] not in {'CC0-1.0', 'PD'}), key=lambda c: c['id']
    )
    return [*free, *rest][:n]


def portable(args: list[str], root: Path) -> list[str]:
    """The argument list with the data folder written as ``$ROOT`` (the manifest never names a disk)."""
    return [a.replace(str(root), '$ROOT') for a in args]


def check_derive_budget(jobs: list[DeriveJob], max_bytes: int) -> int:
    total = sum(j.est_bytes for j in jobs)
    print(
        f'planned derives: {len(jobs)} files, about {total} bytes, budget {max_bytes} bytes',
        flush=True,
    )
    if total > max_bytes:
        raise BudgetExceededError(
            f'the derives are about {total} bytes, above --max-bytes {max_bytes}'
        )
    return total


def run_job(job: DeriveJob, root: Path, ffmpeg: str) -> None:
    out = root / job.rel
    if out.is_file() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for rel, text in job.support.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding='utf-8')
    partial = out.with_name(f'partial_{out.name}')
    run_ffmpeg(ffmpeg, [*job.args[:-1], str(partial)])
    partial.replace(out)
    if job.sidecar is not None:
        (root / job.sidecar[0]).write_text(job.sidecar[1], encoding='utf-8')


def derived_entries(
    job: DeriveJob, root: Path, by_id: dict[str, dict[str, Any]], ffmpeg: str
) -> list[dict[str, Any]]:
    """The manifest entries of one finished job: the file and, for a sidecar job, its caption file."""
    parents = [by_id[i] for i in job.inputs]
    first = parents[0]
    licences = list(dict.fromkeys(p['licence'] for p in parents))
    source = SOURCES[first['source_id']]
    path = root / job.rel
    entry = new_entry(
        job.id, path, root, 'derived', source, source_url=first['source_url'], licence_text=first['licence_text'],
        author='; '.join(dict.fromkeys(p['author'] for p in parents)), licence=licences[0],
        basis=first['licence_basis'], derived_from=job.inputs, also_licences=licences[1:],
        derive={'op': job.op, 'args': portable(job.args, root)}, **job.meta,
    )  # fmt: skip
    entry['truth_ok'] = all(p['truth_ok'] for p in parents)
    entry['facts'] = probe_facts(ffmpeg, path)
    out = [entry]
    if job.sidecar is not None:
        side = root / job.sidecar[0]
        out.append(new_entry(f'{job.id}_cues', side, root, 'sidecar', source, source_url=first['source_url'],
                             licence_text=first['licence_text'], author=entry['author'], licence=licences[0],
                             basis=first['licence_basis'], derived_from=[job.id], captions=job.meta['captions']))  # fmt: skip
        out[-1]['truth_ok'] = entry['truth_ok']
    return out


def run_stage(jobs: list[DeriveJob], root: Path, ffmpeg: str, workers: int) -> None:
    """Run one stage's jobs on a bounded pool; the first failure stops the stage with its ffmpeg message."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(run_job, j, root, ffmpeg) for j in jobs]:
            future.result()


def cmd_derive(args: argparse.Namespace) -> int:
    doc = load_manifest(args.manifest)
    root: Path = args.data_root
    encoder = pick_av1_encoder(
        run_tool([args.ffmpeg, '-hide_banner', '-encoders'], PROBE_TIMEOUT_S).stdout
    )
    films = {
        'tos': parse_srt((root / 'films/TOS-en.srt').read_text(encoding='utf-8', errors='replace')),
        'sintel': parse_srt(
            (root / 'films/sintel_fr.srt').read_text(encoding='utf-8', errors='replace')
        ),
    }
    planner = DerivePlanner(
        doc['files'], root, encoder=encoder, threads=args.threads, font=args.font, films=films
    )
    one = planner.stage_one()
    two = planner.stage_two([j.id for j in one if j.op == 'phone_h264'])
    check_derive_budget([*one, *two], args.max_bytes)
    if args.plan_only:
        return 0
    for stage in (one, two):
        run_stage(stage, root, args.ffmpeg, args.jobs)
        by_id = {e['id']: e for e in doc['files']}
        for job in stage:
            merge_entries(doc, derived_entries(job, root, by_id, args.ffmpeg))
    merge_entries(doc, build_crafted_videos(root, args.ffmpeg))
    merge_entries(doc, build_live_motion(root, doc, args.exiftool, args.ffmpeg))
    doc['tools'] = {**doc.get('tools', {}), 'ffmpeg': ffmpeg_version(args.ffmpeg) or 'unknown',
                    'av1_encoder': encoder}  # fmt: skip
    doc['sample'] = select_sample(doc['files'], DEFAULT_SAMPLE_BYTES)
    save_manifest(args.manifest, doc)
    return 0
