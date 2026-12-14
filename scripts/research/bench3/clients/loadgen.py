"""L1 client: ``op-fe-loadgen engine`` for one pass, as a ``{"value", "unit", "raw"}`` line.

    python -m scripts.research.bench3.clients.loadgen --binary <op-fe-loadgen> --timeout-s 300 -- \\
        engine --url 127.0.0.1:6905 --list photos.txt --plan-file plan.json --in-flight 8 ...

Everything after ``--`` goes to the binary unchanged. The value is the row's ``photos_per_s`` (higher is better); the
whole row (p50 and p99, failed count, cgroup CPU, GPU window, model-server counters) is kept under ``raw``. A row with
failed photos or none measured is an error, not a number: a stack that fails photos has not done the work.
"""

from __future__ import annotations

import argparse
import sys

from scripts.research.bench3.clients import common


UNIT = 'photos/s'


def row_value(row: dict[str, object]) -> float:
    """``photos_per_s`` of a loadgen row, refusing a row with failed photos or no photos."""
    if row.get('schema') != 'op-fe-loadgen/1':
        raise common.ClientError(f'unknown loadgen row schema {row.get("schema")!r}')
    if row.get('failed') != 0 or not row.get('photos'):
        raise common.ClientError(
            f'loadgen: {row.get("failed")} failed of {row.get("photos")} photos'
        )
    value = row.get('photos_per_s')
    if not isinstance(value, int | float):
        raise common.ClientError('loadgen: the row has no photos_per_s')
    return float(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--binary', required=True)
    ap.add_argument('--timeout-s', type=float, default=300.0)
    ap.add_argument('rest', nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    rest = args.rest[1:] if args.rest[:1] == ['--'] else args.rest
    try:
        done = common.run([args.binary, *rest], args.timeout_s)
        if done.code != 0:
            raise common.ClientError(f'op-fe-loadgen exited {done.code}: {done.stderr[-500:]}')
        row = common.last_json_object(done.stdout, 'op-fe-loadgen')
        common.emit(row_value(row), UNIT, row)
    except common.ClientError as exc:
        print(f'loadgen client: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
