"""Pure logic for the Full-pipeline ingest sweep probes: host CPU share,
GPU busy share from the engine's model statistics, py-spy stack aggregation, sweep bookkeeping.

No network, no subprocess, no filesystem: everything the sweep tables report goes through a
function here that a unit test pins down. The probes that touch the machine are in
``ingest_sweep_probes.py`` and the phases in ``ingest_sweep_suite.py``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def parse_points(spec: str) -> list[tuple[int, int]]:
    """``'32x4,8x16'`` -> ``[(32, 4), (8, 16)]`` as (batch size, client concurrency)."""
    points = []
    for part in filter(None, (p.strip() for p in spec.split(','))):
        batch, _, conc = part.partition('x')
        if not (batch.isdigit() and conc.isdigit()):
            msg = f'point {part!r} must be <batch>x<concurrency>'
            raise ValueError(msg)
        points.append((int(batch), int(conc)))
    return points


# ---------------------------------------------------------------- host and GPU shares


def parse_proc_stat(text: str) -> tuple[int, int]:
    """(busy jiffies, total jiffies) from the aggregate ``cpu`` line of ``/proc/stat``."""
    fields = [int(x) for x in text.splitlines()[0].split()[1:]]
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)  # idle + iowait
    total = sum(fields[:8])  # user nice system idle iowait irq softirq steal
    return total - idle, total


def host_busy_pct(before: tuple[int, int], after: tuple[int, int]) -> float:
    """Whole-host CPU busy share over a window, percent."""
    busy, total = after[0] - before[0], after[1] - before[1]
    return 100.0 * busy / total if total > 0 else 0.0


def engine_gpu_busy(delta: dict[str, dict[str, Any]], wall_s: float) -> dict[str, float]:
    """Seconds of model execution per model and in total, as a share of wall time.

    ``delta`` is :func:`suite_lib.engine_stats_delta` output; the share can exceed 1.0 when
    instances overlap on the GPU, so it is an upper bound of "busy" and a lower bound of load.
    """
    per_model = {
        m: d['exec_infer_ms'] * d['executions'] / 1000.0 / wall_s for m, d in delta.items()
    }
    return {**{f'busy_{m}': v for m, v in per_model.items()}, 'busy_total': sum(per_model.values())}


def clock_summary(samples: list[dict[str, float]]) -> dict[str, float]:
    """Mean/min SM clock, mean power and the share of samples with a throttle reason set."""
    if not samples:
        return {}
    clocks = [s['sm_mhz'] for s in samples]
    return {
        'samples': len(samples),
        'sm_mhz_mean': sum(clocks) / len(clocks),
        'sm_mhz_min': min(clocks),
        'power_w_mean': sum(s['power_w'] for s in samples) / len(samples),
        'power_w_max': max(s['power_w'] for s in samples),
        'throttled_share': sum(1 for s in samples if s['throttled']) / len(samples),
    }


def parse_clock_line(line: str) -> dict[str, float] | None:
    """One ``nvidia-smi --query-gpu=index,clocks.sm,power.draw,clocks_throttle_reasons.active``
    CSV line (no units) -> ``{'gpu', 'sm_mhz', 'power_w', 'throttled'}`` or ``None``.

    A throttle mask of 0x0 or 0x1 (GPU idle) is not throttling; any other bit counts.
    """
    parts = [p.strip() for p in line.split(',')]
    if len(parts) != 4:
        return None
    try:
        mask = int(parts[3], 16)
        return {
            'gpu': float(parts[0]),
            'sm_mhz': float(parts[1]),
            'power_w': float(parts[2]),
            'throttled': float(mask & ~0x1 != 0),
        }
    except ValueError:
        return None


# ---------------------------------------------------------------- py-spy attribution

BUCKETS = (
    ('image_decode_encode', ('cv2', 'PIL', 'imdecode', 'imencode', 'turbojpeg')),
    ('numpy_tensor_build', ('numpy', 'preprocess', 'letterbox', 'normalize')),
    ('engine_client_grpc', ('grpc', 'frame_engine', 'model_client', 'model_pool')),
    ('json_serialization', ('json', 'serializer', 'orjson', 'pydantic')),
    ('event_loop_wait', ('selectors', 'asyncio', 'uvloop', 'anyio')),
)


def classify_frame(frame: str) -> str:
    """Bucket of one py-spy frame ``'func (path:line)'`` by function and module path."""
    low = frame.lower()
    for name, needles in BUCKETS:
        if any(n.lower() in low for n in needles):
            return name
    return 'other_python'


def aggregate_collapsed(lines: list[str]) -> dict[str, Any]:
    """Aggregate py-spy ``--format raw`` lines (``frame;frame;... count``).

    Returns total samples, the leaf-frame buckets (where the CPU is when sampled), and the top
    leaf and inclusive frames. Each non-idle sample is one thread that was on CPU or holding the
    GIL, so the counts are proportional to CPU time of the Python processes.
    """
    leaf_buckets: Counter[str] = Counter()
    leaf: Counter[str] = Counter()
    inclusive: Counter[str] = Counter()
    total = 0
    for line in lines:
        stack, _, count = line.rstrip().rpartition(' ')
        if not stack or not count.isdigit():
            continue
        n = int(count)
        frames = stack.split(';')
        total += n
        leaf[frames[-1]] += n
        leaf_buckets[classify_frame(frames[-1])] += n
        for frame in set(frames):
            inclusive[frame] += n
    return {
        'samples': total,
        'leaf_bucket_share': {k: v / total for k, v in leaf_buckets.most_common()} if total else {},
        'top_leaf': [(f, c / total) for f, c in leaf.most_common(25)] if total else [],
        'top_inclusive': [(f, c / total) for f, c in inclusive.most_common(40)] if total else [],
    }


# ---------------------------------------------------------------- binding resource
