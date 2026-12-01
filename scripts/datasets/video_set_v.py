#!/usr/bin/env python3
"""Video set V: one public video set, pinned by a manifest, for every research run and gate row of chapter 14.

Real people, speech, text, HDR, phone-like encodes, Live and motion photos, crafted bad files and judged
truth. Nothing private; every file carries its source, licence, author and SHA-256 in
``manifests/video_set_v.json``. Only CC0, public domain, CC BY, CC BY-SA (and the repository licence of the
GoPro samples, never used for truth) pass the allow-list; NC and ND are refused by name.

    video_set_v.py --fetch [--plan-only] [--data-root DIR] [--max-bytes 30G]
    video_set_v.py --sample-to DIR [--sample-max-bytes 5G]
    video_set_v.py --derive [--ffmpeg /opt/ffmpeg/ffmpeg] [--jobs 2]
    video_set_v.py --truth-prepare | --truth-collect
    video_set_v.py --verify

Heavy steps (fetch, derive, truth-prepare) are run by the coordinator, never by a lane. ``--fetch`` prints the
planned total and refuses a plan above ``--max-bytes`` before it downloads anything. The data folder is named by the caller
(``--data-root`` or ``$VIDEO_SET_V_ROOT``: the coordinator puts it on the NAS bench area because the NVMe disk is
too full; no host path is written in the tree);
``--sample-to`` copies a small decode-timing sample of at most ``--sample-max-bytes`` (default 5 GB, a fixed
list of the manifest) to a local disk for timing runs. Derives use the
jellyfin-ffmpeg of the product (``/opt/ffmpeg/ffmpeg`` in the media image), whose ``-version`` line is
recorded in the manifest.

Documentation read for this script:
- Commons ``prop=imageinfo`` (``iiprop`` ``url|size|mime|user|sha1|extmetadata|metadata``, ``iiextmetadatafilter``;
  https://www.mediawiki.org/wiki/API:Imageinfo) and the licence fields of CommonsMetadata
  (https://www.mediawiki.org/wiki/Extension:CommonsMetadata);
- ffmpeg ``drawtext`` (``textfile`` avoids the escaping layers, ``enable`` is the timeline option;
  https://ffmpeg.org/ffmpeg-filters.html#drawtext-1), ``-display_rotation`` (an input option that sets the
  display matrix, https://ffmpeg.org/ffmpeg.html) and the ``mov_text`` encoder (``ffmpeg -h encoder=mov_text``);
- Android Motion Photo format 1.0 (https://developer.android.com/media/platform/motion-photo-format);
- ExifTool tag pages: QuickTime ``Keys:ContentIdentifier`` (https://exiftool.org/TagNames/QuickTime.html) and
  Apple maker note 0x0011 ``ContentIdentifier`` (https://exiftool.org/TagNames/Apple.html).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from scripts.datasets._common import FetchError, MissingUpstreamError
from scripts.datasets._video_set_v_core import (
    DATA_ROOT_ENV,
    DEFAULT_FFMPEG,
    DEFAULT_MAX_BYTES,
    EXISTING_ROOT_ENV,
    MANIFEST_PATH,
    load_manifest,
    parse_size,
)
from scripts.datasets._video_set_v_derive import cmd_derive
from scripts.datasets._video_set_v_fetch import DEFAULT_SAMPLE_BYTES, cmd_fetch, copy_sample
from scripts.datasets._video_set_v_ffmpeg import DEFAULT_FONT
from scripts.datasets._video_set_v_truth import cmd_truth_collect, cmd_truth_prepare
from scripts.datasets._video_set_v_verify import cmd_verify


def env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def require_root(args: argparse.Namespace) -> None:
    """Fail closed: the data folder is named by the caller; no host path is written in the tree."""
    if args.data_root is None:
        raise FetchError(f'name the data folder with --data-root or ${DATA_ROOT_ENV}')
    if args.fetch and args.existing_root is None and not args.plan_only:
        raise FetchError(
            f'name the folder of the old public clips with --existing-root or ${EXISTING_ROOT_ENV}'
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ('fetch', 'derive', 'verify', 'truth-prepare', 'truth-collect'):
        action.add_argument(f'--{name}', action='store_true')
    action.add_argument(
        '--sample-to', type=Path, metavar='DIR', help='copy the decode-timing sample to DIR'
    )
    parser.add_argument(
        '--data-root', type=Path, default=env_path(DATA_ROOT_ENV),
        help=f'the data folder, never in git (default: ${DATA_ROOT_ENV})',
    )  # fmt: skip
    parser.add_argument(
        '--existing-root', type=Path, default=env_path(EXISTING_ROOT_ENV),
        help=f'the folder holding the old public clips (default: ${EXISTING_ROOT_ENV})',
    )  # fmt: skip
    parser.add_argument('--manifest', type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        '--max-bytes', type=parse_size, default=DEFAULT_MAX_BYTES, help='fetch budget, e.g. 30G'
    )
    parser.add_argument('--sample-max-bytes', type=parse_size, default=DEFAULT_SAMPLE_BYTES)
    parser.add_argument(
        '--plan-only', action='store_true', help='print the plan and its total, download nothing'
    )
    parser.add_argument(
        '--ffmpeg', default=DEFAULT_FFMPEG, help='the product ffmpeg (jellyfin-ffmpeg)'
    )
    parser.add_argument('--exiftool', default='exiftool', help='derive: the ExifTool program')
    parser.add_argument('--threads', type=int, default=4, help='derive: ffmpeg threads per job')
    parser.add_argument('--jobs', type=int, default=2, help='derive: jobs at once')
    parser.add_argument(
        '--font', default=DEFAULT_FONT, help='derive: font of the burned-in strings'
    )
    parser.add_argument('--override-url', action='append', default=[], metavar='ID=URL')
    parser.add_argument(
        '--stage',
        choices=('fetch', 'all'),
        default='all',
        help='verify: how much of the card to check',
    )
    parser.add_argument('--quick', action='store_true', help='verify: sizes only, no SHA-256')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_root(args)
        if args.fetch:
            return cmd_fetch(args)
        if args.derive:
            return cmd_derive(args)
        if args.truth_prepare:
            return cmd_truth_prepare(args)
        if args.truth_collect:
            return cmd_truth_collect(args)
        if args.sample_to is not None:
            doc = load_manifest(args.manifest)
            for path in copy_sample(args.data_root, args.sample_to, doc, args.sample_max_bytes):
                print(path)
            return 0
        return cmd_verify(args)
    except (FetchError, MissingUpstreamError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
