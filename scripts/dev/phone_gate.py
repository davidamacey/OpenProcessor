"""The inputs and the run of the phone apps' end-to-end gates (``phone/*/scripts/gate_e2e.sh``) against an install of
a test round; tiers ``ios-gate`` and ``android-gate`` of ``scripts/test/tiers.toml`` call these in order.

    python -m scripts.dev.phone_gate seed --platform ios|android --source DIR --out DIR
    python -m scripts.dev.phone_gate account --install DIR --keys DIR --base-url https://localhost:PORT --out DIR
    python -m scripts.dev.phone_gate old --platform ios|android [--tag v0.7.0] --cache DIR --out LINK [--host H]
    python -m scripts.dev.phone_gate run --platform ios|android --install DIR --project NAME --seed DIR
        --account DIR --old DIR --results DIR [--host H] [--timeout SECONDS]
    python -m scripts.dev.phone_gate junit --platform ios|android --results DIR --out FILE

``--source`` is a folder of public photos (``data/samples/coco_va/images``). ``--keys`` holds ``owner.email`` and
``owner.password``. ``run`` removes the ``--account`` folder when it ends. Test stacks only.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scripts.dev._phone_gate_install import GateError, Install, write_account
from scripts.dev._phone_gate_old import build_old
from scripts.dev._phone_gate_report import PLATFORMS, write_junit
from scripts.dev._phone_gate_run import Run, run_gate
from scripts.dev._phone_gate_seed import FILM_BYTES, make_seed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='phone_gate', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)
    host = os.environ.get('OP_MAC_HOST', 'macstudio')

    seed = commands.add_parser('seed')
    seed.add_argument('--platform', choices=PLATFORMS, required=True)
    seed.add_argument('--source', type=Path, required=True)
    seed.add_argument('--out', type=Path, required=True)
    seed.add_argument('--film-bytes', type=int, default=FILM_BYTES)

    account = commands.add_parser('account')
    for name in ('install', 'keys', 'out'):
        account.add_argument(f'--{name}', type=Path, required=True)
    account.add_argument('--base-url', required=True)

    old = commands.add_parser('old')
    old.add_argument('--platform', choices=PLATFORMS, required=True)
    old.add_argument('--tag', default='v0.7.0')
    old.add_argument('--cache', type=Path, required=True)
    old.add_argument('--out', type=Path, required=True)
    old.add_argument('--host', default=host)
    old.add_argument('--timeout', type=int, default=3600)

    run = commands.add_parser('run')
    run.add_argument('--platform', choices=PLATFORMS, required=True)
    for name in ('install', 'seed', 'account', 'old', 'results'):
        run.add_argument(f'--{name}', type=Path, required=True)
    run.add_argument('--project', required=True)
    run.add_argument('--host', default=host)
    run.add_argument('--timeout', type=int, default=10800)

    junit = commands.add_parser('junit')
    junit.add_argument('--platform', choices=PLATFORMS, required=True)
    junit.add_argument('--results', type=Path, required=True)
    junit.add_argument('--out', type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    given = _parser().parse_args(argv)
    try:
        if given.command == 'seed':
            make_seed(given.platform, given.source, given.out, given.film_bytes)
        elif given.command == 'account':
            write_account(given.install, given.keys, given.base_url, given.out)
        elif given.command == 'old':
            build_old(given.platform, given.tag, given.cache, given.out, given.host, given.timeout)
        elif given.command == 'run':
            return run_gate(
                Run(
                    platform=given.platform,
                    install=Install(given.install, given.project),
                    account=given.account.resolve(),
                    seed=given.seed.resolve(),
                    old=given.old.absolute(),
                    results=given.results.resolve(),
                    host=given.host,
                    timeout_s=given.timeout,
                )
            )
        else:
            bad = write_junit(given.platform, given.results, given.out)
            for line in bad:
                print(f'FAILED {line}', file=sys.stderr)
            return 1 if bad else 0
    except GateError as error:
        print(f'phone gate: {error}', file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
