#!/usr/bin/env python3
"""A stand-in for ffmpeg in unit tests: every behaviour is chosen by a ``--fake-*`` argument.

The runner passes its own flags first (``-nostdin ... -progress pipe:1``); they are ignored. Stdlib
only, so it runs under the scrubbed environment of the runner.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PATH = Path(__file__).resolve()


def write_hls(playlist: Path, segments: int, gap_s: float) -> None:
    """What ffmpeg's hls muxer does: each segment through a ``.tmp`` rename, the event playlist
    rewritten after each one (also through a rename) and closed with ``#EXT-X-ENDLIST``."""
    head = '#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:6\n#EXT-X-PLAYLIST-TYPE:EVENT\n'
    head += '#EXT-X-MAP:URI="init.mp4"\n'
    (playlist.parent / 'init.mp4').write_bytes(b'init')
    text = head
    for number in range(segments):
        name = f'seg_{number:05d}.m4s'
        (playlist.parent / (name + '.tmp')).write_bytes(b'0123456789')
        (playlist.parent / (name + '.tmp')).rename(playlist.parent / name)
        text += f'#EXTINF:6.000000,\n{name}\n'
        tmp = playlist.with_name(playlist.name + '.tmp')
        tmp.write_text(text)
        tmp.rename(playlist)
        sys.stdout.write(f'out_time_us={(number + 1) * 6_000_000}\nprogress=continue\n')
        sys.stdout.flush()
        if gap_s:
            time.sleep(gap_s)
    playlist.write_text(text + '#EXT-X-ENDLIST\n')


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        '--fake-progress', type=int, default=0, help='progress lines, 1 s apart in media time'
    )
    parser.add_argument('--fake-exit', type=int, default=0)
    parser.add_argument('--fake-stdout', default='')
    parser.add_argument('--fake-stderr', default='')
    parser.add_argument('--fake-stderr-bytes', type=int, default=0)
    parser.add_argument('--fake-sleep', type=float, default=0.0)
    parser.add_argument(
        '--fake-grandchild', help='file that receives the pid of a sleeping grandchild'
    )
    parser.add_argument('--fake-pid', help='file that receives this process id')
    parser.add_argument('--fake-write', help='output file to write')
    parser.add_argument('--fake-dump-env', help='file that receives the environment as JSON')
    parser.add_argument('--fake-stdin-eof', help='file that receives whether stdin is at EOF')
    parser.add_argument('--fake-argv', help='file that receives the whole argv as JSON')
    parser.add_argument(
        '--fake-hls',
        type=int,
        default=0,
        help='HLS segments written one by one beside the playlist',
    )
    parser.add_argument('--fake-hls-gap', type=float, default=0.0, help='seconds between segments')
    parser.add_argument(
        '--fake-fail-with-arg', help='exit 1 with --fake-stderr, writing nothing, when argv has it'
    )
    args, _ = parser.parse_known_args()

    if args.fake_fail_with_arg and args.fake_fail_with_arg in sys.argv:
        sys.stderr.write(args.fake_stderr + '\n')
        sys.stderr.flush()
        return 1
    if args.fake_pid:
        with Path(args.fake_pid).open('w') as out:
            out.write(str(os.getpid()))
    if args.fake_argv:
        with Path(args.fake_argv).open('w') as out:
            json.dump(sys.argv[1:], out)
    if args.fake_dump_env:
        with Path(args.fake_dump_env).open('w') as out:
            json.dump(dict(os.environ), out)
    if args.fake_stdin_eof:
        with Path(args.fake_stdin_eof).open('w') as out:
            out.write('eof' if sys.stdin.read(1) == '' else 'data')
    if args.fake_grandchild:
        child = subprocess.Popen(['sleep', '60'])
        with Path(args.fake_grandchild).open('w') as out:
            out.write(str(child.pid))
    if args.fake_stdout:
        sys.stdout.write(args.fake_stdout + '\n')
        sys.stdout.flush()
    if args.fake_stderr_bytes:
        sys.stderr.write('x' * args.fake_stderr_bytes)
        sys.stderr.flush()
    if args.fake_stderr:
        sys.stderr.write(args.fake_stderr + '\n')
        sys.stderr.flush()
    for second in range(1, args.fake_progress + 1):
        sys.stdout.write(f'out_time_us=N/A\nout_time_us={second * 1_000_000}\nprogress=continue\n')
        sys.stdout.flush()
    if args.fake_hls:
        write_hls(Path(sys.argv[-1]), args.fake_hls, args.fake_hls_gap)
    if args.fake_write:
        with Path(args.fake_write).open('wb') as out:
            out.write(b'fake-output')
    if args.fake_sleep:
        time.sleep(args.fake_sleep)
    return args.fake_exit


if __name__ == '__main__':
    sys.exit(main())
