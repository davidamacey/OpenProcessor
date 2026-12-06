"""Hold a fixed amount of VRAM on one card so the stack under test sees only its budget free.

Run it inside the ``openprocessor-ml`` image (it has PyTorch) with ``CUDA_VISIBLE_DEVICES`` set to the
test card (0 or 2, never 1). It allocates once, sleeps and frees on SIGTERM or SIGINT:

    CUDA_VISIBLE_DEVICES=0 python scripts/bench/vram_ballast.py --leave-free-gib 3.2

``--leave-free-gib`` holds everything but that much of the card's currently free memory;
``--hold-gib`` holds that much. The A6000 then stands in for a 4 GB laptop card as Windows leaves it
(3.2 GiB free), or for an 8 or 12 GB card. Plan: docs/design/deployment_profiles_plan.md section 11.2.
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from typing import Final


GIB: Final = 1024**3
EXIT_USAGE: Final = 2


def bytes_to_hold(*, free: int, hold_gib: float | None, leave_free_gib: float | None) -> int:
    """Bytes to allocate. Exactly one of the two sizes is given; holding more than is free, or leaving
    more free than there is, is refused rather than clamped."""
    if (hold_gib is None) == (leave_free_gib is None):
        msg = 'give exactly one of --hold-gib and --leave-free-gib'
        raise ValueError(msg)
    want = int(hold_gib * GIB) if hold_gib is not None else free - int((leave_free_gib or 0) * GIB)
    if want <= 0:
        msg = f'nothing to hold: {free / GIB:.2f} GiB free is already at or below the target'
        raise ValueError(msg)
    if want > free:
        msg = f'cannot hold {want / GIB:.2f} GiB: only {free / GIB:.2f} GiB is free'
        raise ValueError(msg)
    return want


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('--hold-gib', type=float, default=None)
    p.add_argument('--leave-free-gib', type=float, default=None)
    args = p.parse_args(argv)
    import torch

    if not torch.cuda.is_available():
        print('no CUDA device is visible', file=sys.stderr)
        return EXIT_USAGE
    free, _total = torch.cuda.mem_get_info()
    try:
        want = bytes_to_hold(free=free, hold_gib=args.hold_gib, leave_free_gib=args.leave_free_gib)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return EXIT_USAGE
    held = torch.empty(want, dtype=torch.uint8, device='cuda')
    done = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: done.set())
    print(
        f'holding {held.numel() / GIB:.2f} GiB; {(free - want) / GIB:.2f} GiB left free', flush=True
    )
    done.wait()
    del held
    torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    sys.exit(main())
