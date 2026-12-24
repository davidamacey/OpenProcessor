"""Write the clip lists of the video rows, with paths as the engine sees them (under ``/bench-data``).

    .venv/bin/python scripts/bench/engine_speed/make_clips.py VIDEO_DATA OUT_DIR

``VIDEO_DATA`` is the public video set that ``engine_up.sh`` mounts. ``ffprobe`` must be installed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def probe(root: Path, rel: str) -> dict[str, object]:
    """The clip list entry of one file of the video set."""
    out = subprocess.run(  # nosec B603 B607  fixed argv list, no shell, ffprobe from PATH
        [
            'ffprobe',
            '-v',
            'error',
            '-select_streams',
            'v:0',
            '-show_entries',
            'stream=r_frame_rate,codec_name,width,height:stream_side_data=rotation:format=duration',
            '-of',
            'json',
            str(root / rel),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    doc = json.loads(out)
    stream = doc['streams'][0]
    num, den = stream['r_frame_rate'].split('/')
    rotation = 0
    for side in stream.get('side_data_list', []):
        rotation = int(side.get('rotation', 0)) % 360
    return {
        'path': f'/bench-data/{rel}',
        'duration_s': float(doc['format']['duration']),
        'frame_rate': float(num) / float(den),
        'rotation_deg': rotation,
    }


def clip_sets(root: Path) -> dict[str, list[str]]:
    """The files of each video row set, relative to the video set."""

    def folder(name: str, count: int) -> list[str]:
        files = sorted((root / 'derived' / name).iterdir())[:count]
        return [f'derived/{name}/{path.name}' for path in files]

    return {
        'h264_720p24_film': ['films/tears_of_steel_720p.mov'],
        'h264_720p24_film_x4': ['films/tears_of_steel_720p.mov'] * 4,
        'h264_1080p24_film': ['films/Sintel.2010.1080p.mkv'],
        'h264_4k24_film': ['netflix/Chimera_DCI4k2398p_HDR_P3PQ.mp4'],
        'h264_4k60_film': ['netflix/Meridian_UHD4k5994_HDR_P3PQ.mp4'],
        'h264_1080p30_phone16': folder('phone_h264', 16),
        'hevc_1080p30_phone16': folder('phone_hevc', 16),
        'hevc10_1080p_2': [
            'derived/hdr10/netflix_meridian.mp4',
            'derived/hdr10/netflix_chimera.mp4',
        ],
        'h264_1080p60_10': folder('fps60', 10),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('video_data', type=Path, help='the public video set')
    parser.add_argument('out_dir', type=Path, help='the folder the clip lists go to')
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rels in clip_sets(args.video_data).items():
        clips = [probe(args.video_data, rel) for rel in rels]
        (args.out_dir / f'{name}.json').write_text(json.dumps(clips, indent=1))
        seconds = sum(float(str(clip['duration_s'])) for clip in clips)
        print(name, len(clips), round(seconds, 1), 's')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
