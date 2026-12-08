#!/usr/bin/env python3
"""Rebuild the fixture files of the `tracks` tests. They are made here, not downloaded, so each one
is public by construction (synthetic test pattern and tone from ffmpeg's lavfi sources, a hand-built
GoPro GPMF track), and each holds exactly what its test checks.

    python3 make_fixtures.py            # needs ffmpeg with libx264 and libx265, run in this folder

- gpmf_18hz.mp4   a metadata-only MP4 with a `gpmd` track: 5 samples of 1 s, each holding 18 GPS5
                  fixes and one GPSU time (the GoPro layout, github.com/gopro/gpmf-parser)
- gpmf_1hz.mp4    the same with one fix per sample, 6 samples
- hevc_hlg.mp4    10-bit HEVC (`hvc1`), BT.2100 HLG, AAC-LC audio
- hev1_sdr.mp4    8-bit HEVC left as `hev1`, no audio
- avc_portrait.mov  H.264 High with a 90 degree display rotation, QuickTime brand, AAC audio
- long_subtitle.mp4  1 s of H.264 and AAC with a `mov_text` track whose cue runs 6 s, so the movie header says 6 s
                  and the picture plays 1 s
"""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def klv(key, typ, size, repeat, payload):
    pad = (-len(payload)) % 4
    return key + typ + bytes([size]) + struct.pack('>H', repeat) + payload + b'\0' * pad


def container(key, inner):
    return klv(key, b'\0', 1, len(inner), inner)


def sample(i, n_fix, lat0=48.0, lon0=11.0):
    fixes = b''
    for k in range(n_fix):
        t = i * n_fix + k
        fixes += struct.pack(
            '>iiiii',
            int((lat0 + t * 1e-5) * 1e7),
            int((lon0 + t * 1e-5) * 1e7),
            500000 + t * 10,
            1500 + t,
            1600 + t,
        )
    secs = i
    gpsu = f'23101012{(secs // 60):02d}{(secs % 60):02d}.000'.encode()
    stream = (
        klv(b'STNM', b'c', 1, 5, b'GPS5\0')
        + klv(b'SCAL', b'l', 4, 5, struct.pack('>iiiii', 10**7, 10**7, 1000, 1000, 100))
        + klv(b'GPSF', b'L', 4, 1, struct.pack('>I', 3))
        + klv(b'GPSP', b'S', 2, 1, struct.pack('>H', 100))
        + klv(b'GPSU', b'U', 16, 1, gpsu)
        + klv(b'GPS5', b'l', 20, n_fix, fixes)
    )
    return container(
        b'DEVC', klv(b'DVID', b'L', 4, 1, struct.pack('>I', 1)) + container(b'STRM', stream)
    )


def box(t, payload):
    return struct.pack('>I', 8 + len(payload)) + t + payload


def fullbox(t, ver, payload):
    return box(t, struct.pack('>I', ver << 24) + payload)


def build(n_samples, n_fix):
    dur_per, timescale = 1000, 1000
    samples = [sample(i, n_fix) for i in range(n_samples)]
    ftyp = box(b'ftyp', b'mp41' + struct.pack('>I', 0) + b'mp41')
    mdat_payload = b''.join(samples)
    mdat = box(b'mdat', mdat_payload)
    mdat_off = len(ftyp) + 8
    total = n_samples * dur_per
    mvhd = fullbox(
        b'mvhd',
        0,
        struct.pack('>IIII', 0, 0, timescale, total)
        + struct.pack('>IH', 0x10000, 0x100)
        + b'\0' * 10
        + struct.pack('>9I', 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
        + b'\0' * 24
        + struct.pack('>I', 2),
    )
    tkhd = fullbox(
        b'tkhd',
        0,
        struct.pack('>IIIII', 0, 0, 1, 0, total)
        + b'\0' * 8
        + struct.pack('>hhhH', 0, 0, 0, 0)
        + struct.pack('>9I', 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
        + struct.pack('>II', 0, 0),
    )
    tkhd = tkhd[:8] + struct.pack('>I', 0x000003) + tkhd[12:]
    mdhd = fullbox(
        b'mdhd', 0, struct.pack('>IIII', 0, 0, timescale, total) + struct.pack('>HH', 0x55C4, 0)
    )
    hdlr = fullbox(b'hdlr', 0, struct.pack('>I', 0) + b'meta' + b'\0' * 12 + b'GoPro MET\0')
    nmhd = fullbox(b'nmhd', 0, b'')
    dinf = box(b'dinf', fullbox(b'dref', 0, struct.pack('>I', 1) + fullbox(b'url ', 1, b'')))
    entry = box(b'gpmd', b'\0' * 6 + struct.pack('>H', 1))
    stsd = fullbox(b'stsd', 0, struct.pack('>I', 1) + entry)
    stts = fullbox(b'stts', 0, struct.pack('>III', 1, n_samples, dur_per))
    stsc = fullbox(b'stsc', 0, struct.pack('>IIII', 1, 1, n_samples, 1))
    stsz = fullbox(
        b'stsz',
        0,
        struct.pack('>II', 0, n_samples) + b''.join(struct.pack('>I', len(s)) for s in samples),
    )
    stco = fullbox(b'stco', 0, struct.pack('>II', 1, mdat_off))
    stbl = box(b'stbl', stsd + stts + stsc + stsz + stco)
    minf = box(b'minf', nmhd + dinf + stbl)
    mdia = box(b'mdia', mdhd + hdlr + minf)
    trak = box(b'trak', tkhd + mdia)
    moov = box(b'moov', mvhd + trak)
    return ftyp + mdat + moov


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', *args], check=True)


def lavfi(rate, seconds, size):
    return ['-f', 'lavfi', '-i', f'testsrc=size={size}:rate={rate}:duration={seconds}']


def tone(seconds):
    return ['-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}']


if __name__ == '__main__':
    Path('gpmf_18hz.mp4').write_bytes(build(5, 18))
    Path('gpmf_1hz.mp4').write_bytes(build(6, 1))
    x265 = ['-c:v', 'libx265', '-x265-params', 'log-level=error']
    ffmpeg(
        *lavfi(24, 1, '64x48'),
        *tone(1),
        *x265,
        '-pix_fmt',
        'yuv420p10le',
        '-tag:v',
        'hvc1',
        '-color_primaries',
        'bt2020',
        '-color_trc',
        'arib-std-b67',
        '-colorspace',
        'bt2020nc',
        '-c:a',
        'aac',
        '-shortest',
        'hevc_hlg.mp4',
    )
    ffmpeg(*lavfi(24, 1, '64x48'), *x265, '-pix_fmt', 'yuv420p', 'hev1_sdr.mp4')
    ffmpeg(
        '-noautorotate',
        '-display_rotation',
        '270',
        *lavfi(30, 1, '64x48'),
        *tone(1),
        '-c:v',
        'libx264',
        '-profile:v',
        'high',
        '-pix_fmt',
        'yuv420p',
        '-c:a',
        'aac',
        '-shortest',
        'avc_portrait.mov',
    )
    with tempfile.TemporaryDirectory() as tmp:
        srt = Path(tmp) / 'cue.srt'
        srt.write_text('1\n00:00:00,000 --> 00:00:06,000\nlonger than the picture\n')
        ffmpeg(
            *lavfi(24, 1, '64x48'),
            *tone(1),
            '-i',
            str(srt),
            '-c:v',
            'libx264',
            '-pix_fmt',
            'yuv420p',
            '-c:a',
            'aac',
            '-c:s',
            'mov_text',
            'long_subtitle.mp4',
        )
    sys.exit(0)
