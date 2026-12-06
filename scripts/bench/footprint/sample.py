"""The one sampler of a running stack: memory, card memory, host floor, broker and queue.

Defined once and used by ``scripts/bench/scale_run.py``, ``footprint/run.py`` and
``scripts/bench/final/ingest_holds.py`` (plan section 11.1, "The RAM metric").

- **Stack memory** is the sum, over the containers of one compose project, of the cgroup working set:
  ``memory.current`` minus the ``inactive_file`` entry of ``memory.stat`` (cgroup v2 documentation,
  "Memory Interface Files"). That is what ``docker stats`` reports on cgroup v2 and what the kubelet
  uses. ``docker stats --no-stream`` is the cross-check and the fallback where the cgroup files cannot
  be read.
- **VRAM per container** comes from NVML (``nvidia-ml-py``, ``nvmlDeviceGetComputeRunningProcesses``),
  each process mapped to its container through ``/proc/<pid>/cgroup``. Where NVML reports no per-process
  figure (WSL2), only the card's used memory is recorded.
- **VM floor** is ``MemAvailable`` of ``/proc/meminfo``.
- Valkey ``used_memory`` and ``maxmemory`` (``INFO memory``) and the length of the ``periodic`` list are
  read inside the Valkey container, so the password never leaves it.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.bench.host_pressure import PRESSURE_IO, pressure_io
from scripts.lib.ffmpeg_run import run_tool


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

CGROUP_ROOT: Final = Path('/sys/fs/cgroup')
PROJECT_LABEL: Final = 'com.docker.compose.project'
TOOL_TIMEOUT_S: Final = 60.0
MIB: Final = 1024**2
_UNITS: Final = {
    'b': 1,
    'kb': 1000,
    'mb': 1000**2,
    'gb': 1000**3,
    'tb': 1000**4,
    'kib': 1024,
    'mib': 1024**2,
    'gib': 1024**3,
    'tib': 1024**4,
}
_SIZE: Final = re.compile(r'^\s*([0-9]*\.?[0-9]+)\s*([A-Za-z]+)\s*$')
_CONTAINER_ID: Final = re.compile(r'docker[-/]([0-9a-f]{64})')


def parse_size(text: str) -> int:
    """Bytes of a ``docker stats`` size such as ``1.5GiB``, ``512MiB``, ``80.2kB`` or ``0B``."""
    m = _SIZE.match(text)
    unit = _UNITS.get(m.group(2).lower()) if m else None
    if m is None or unit is None:
        msg = f'not a docker size: {text!r}'
        raise ValueError(msg)
    return round(float(m.group(1)) * unit)


def parse_docker_stats(text: str, names: Sequence[str]) -> dict[str, int]:
    """Working set in bytes of each container in ``names`` from ``docker stats --format '{{json .}}'``.

    On cgroup v2 ``docker stats`` already subtracts the page cache, so ``MemUsage`` is the working set.
    """
    out: dict[str, int] = {}
    for line in text.splitlines():
        try:
            row = json.loads(line)
            name = str(row['Name'])
            used = parse_size(str(row['MemUsage']).split('/')[0])
        except (ValueError, KeyError):
            continue
        if name in names:
            out[name] = used
    return out


def working_set_bytes(current: int, stat_text: str) -> int:
    """``memory.current`` minus ``inactive_file`` of ``memory.stat`` (never below zero)."""
    inactive = 0
    for line in stat_text.splitlines():
        key, _, value = line.partition(' ')
        if key == 'inactive_file':
            inactive = int(value)
            break
    return max(0, current - inactive)


def cgroup_dirs(container_id: str, root: Path = CGROUP_ROOT) -> list[Path]:
    """Where cgroup v2 puts a container: the systemd driver, then the cgroupfs driver."""
    return [root / 'system.slice' / f'docker-{container_id}.scope', root / 'docker' / container_id]


def read_working_set(container_id: str, root: Path = CGROUP_ROOT) -> int | None:
    """Working set of a container from its cgroup files, or None when they cannot be read."""
    for directory in cgroup_dirs(container_id, root):
        try:
            current = int((directory / 'memory.current').read_text())
            return working_set_bytes(current, (directory / 'memory.stat').read_text())
        except (OSError, ValueError):
            continue
    return None


def container_id_from_cgroup(text: str) -> str | None:
    """The 64-hex container id in the contents of ``/proc/<pid>/cgroup``, if the process is in one."""
    m = _CONTAINER_ID.search(text)
    return m.group(1) if m else None


def vram_by_container(
    procs: Sequence[Mapping[str, Any]],
    id_to_name: Mapping[str, str],
    cgroup_text: Callable[[int], str],
) -> dict[str, int]:
    """Card memory (MiB) per stack container: ``procs`` rows are ``{'pid', 'mib'}``; a process whose
    cgroup is not one of the stack's containers is not counted."""
    out: dict[str, int] = {}
    for proc in procs:
        cid = container_id_from_cgroup(cgroup_text(int(proc['pid'])))
        name = id_to_name.get(cid) if cid else None
        if name is not None:
            out[name] = out.get(name, 0) + int(proc['mib'])
    return out


def meminfo(path: Path = Path('/proc/meminfo')) -> dict[str, int]:
    """``/proc/meminfo`` as key -> kB."""
    kv: dict[str, int] = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(':')
        parts = value.split()
        if parts and parts[0].isdigit():
            kv[key] = int(parts[0])
    return kv


def parse_valkey(text: str) -> dict[str, int]:
    """``used_memory``, ``maxmemory`` and ``periodic_queue_len`` from the probe's output (``INFO memory``
    lines, then the ``LLEN`` integer on its own line)."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, _, value = line.strip().partition(':')
        if key in ('used_memory', 'maxmemory') and value.isdigit():
            out[f'valkey_{key}'] = int(value)
        elif line.strip().isdigit():
            out['periodic_queue_len'] = int(line.strip())
    return out


def tool_stdout(argv: list[str], timeout: float = TOOL_TIMEOUT_S) -> str:
    """The stdout of a sampler probe, empty when the tool is missing, fails to start or times out."""
    try:
        return run_tool(argv, timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ''


def compose_containers(project: str) -> dict[str, str]:
    """Container id (64 hex) -> name for every container of the compose project."""
    out = tool_stdout(
        [
            'docker',
            'ps',
            '--no-trunc',
            '--filter',
            f'label={PROJECT_LABEL}={project}',
            '--format',
            '{{.ID}} {{.Names}}',
        ]
    )
    rows = (ln.split(None, 1) for ln in out.splitlines() if ln.strip())
    return {r[0]: r[1] for r in rows if len(r) == 2}


def container_memory(containers: Mapping[str, str]) -> dict[str, int]:
    """Working set per container name: cgroup files first, ``docker stats`` for any that cannot be read."""
    out: dict[str, int] = {}
    for cid, name in containers.items():
        ws = read_working_set(cid)
        if ws is not None:
            out[name] = ws
    missing = [n for n in containers.values() if n not in out]
    if missing:
        stats = tool_stdout(['docker', 'stats', '--no-stream', '--format', '{{json .}}', *missing])
        out.update(parse_docker_stats(stats, missing))
    return out


def read_gpu() -> dict[str, Any]:
    """Cards (util %, used and total MiB) and compute processes (pid, card, MiB) through NVML.

    ``nvidia-ml-py`` is the NVIDIA-maintained binding (https://pypi.org/project/nvidia-ml-py/). A process
    with no per-process figure (WSL2) is left out; the card's used memory is still read. An absent
    driver gives empty lists.
    """
    try:
        import pynvml
    except ImportError:
        return {'cards': [], 'procs': []}
    cards: list[dict[str, int]] = []
    procs: list[dict[str, int]] = []
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return {'cards': cards, 'procs': procs}
    try:
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            cards.append(
                {
                    'index': index,
                    'util': int(util.gpu),
                    'used_mib': int(mem.used) // MIB,
                    'total_mib': int(mem.total) // MIB,
                }
            )
            procs.extend(
                {'pid': int(p.pid), 'card': index, 'mib': int(p.usedGpuMemory) // MIB}
                for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                if p.usedGpuMemory is not None
            )
    except pynvml.NVMLError:
        pass
    finally:
        pynvml.nvmlShutdown()
    return {'cards': cards, 'procs': procs}


def _proc_cgroup(pid: int) -> str:
    try:
        return Path(f'/proc/{pid}/cgroup').read_text()
    except OSError:
        return ''


def read_valkey(containers: Mapping[str, str]) -> dict[str, int]:
    """Valkey memory and the ``periodic`` list length, read inside the Valkey container."""
    name = next((n for n in containers.values() if '-valkey-' in n), None)
    if name is None:
        return {}
    probe = (
        'export REDISCLI_AUTH="$(cat /run/secrets/op_valkey/password)"; '
        'valkey-cli INFO memory; valkey-cli LLEN periodic'
    )
    return parse_valkey(tool_stdout(['docker', 'exec', name, 'sh', '-c', probe]))


def _cpu_pct(prev: tuple[int, int] | None) -> tuple[float, tuple[int, int]]:
    fields = [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
    cur = (sum(fields), fields[3] + fields[4])
    if prev is None:
        return 0.0, cur
    dt, di = cur[0] - prev[0], cur[1] - prev[1]
    return (100.0 * (dt - di) / dt if dt > 0 else 0.0), cur


def io_stall_fields(path: Path = PRESSURE_IO) -> dict[str, float]:
    """Cumulative host IO stall seconds, so a window's stall is the difference of two samples."""
    some, full = pressure_io(path)
    return {'io_some_stall_s': some / 1e6, 'io_full_stall_s': full / 1e6}


def take_sample(
    project: str, cpu_prev: tuple[int, int] | None
) -> tuple[dict[str, Any], tuple[int, int]]:
    """One sample of the compose project ``project`` and the host. Returns it with the CPU counters."""
    cpu, cpu_now = _cpu_pct(cpu_prev)
    kv = meminfo()
    containers = compose_containers(project)
    working = container_memory(containers)
    gpu = read_gpu()
    sample: dict[str, Any] = {
        't': time.time(),
        'gpu_util': [c['util'] for c in gpu['cards']],
        'gpu_mem_mib': [c['used_mib'] for c in gpu['cards']],
        'vram_by_container_mib': vram_by_container(gpu['procs'], containers, _proc_cgroup),
        'host_cpu_pct': cpu,
        'host_mem_used_gb': (kv['MemTotal'] - kv['MemAvailable']) / 1024**2,
        'mem_available_mib': kv['MemAvailable'] // 1024,
        'load1': float(Path('/proc/loadavg').read_text().split()[0]),
        **io_stall_fields(),
        'containers': {n: {'working_set_bytes': b} for n, b in working.items()},
        'stack_working_set_bytes': sum(working.values()),
        **read_valkey(containers),
    }
    return sample, cpu_now


def periodic_waits(queue_lengths: Sequence[int], every_s: float) -> list[float]:
    """Seconds each run of consecutive non-empty looks at the ``periodic`` list lasted.

    A tick the worker takes at once never shows in a look; a tick that waits shows in every look until
    a worker starts it, so the run's length bounds the start lag from below, in steps of ``every_s``.
    """
    waits: list[float] = []
    run = 0
    for length in queue_lengths:
        if length > 0:
            run += 1
        elif run:
            waits.append(run * every_s)
            run = 0
    if run:
        waits.append(run * every_s)
    return waits


class Sampler(threading.Thread):
    """Samples the project every ``every`` seconds into ``path`` (JSON lines) and ``samples``."""

    def __init__(self, path: Path, project: str, every: float):
        super().__init__(daemon=True)
        self.path, self.project = path, project
        self.every, self._stop_evt = every, threading.Event()
        self.samples: list[dict[str, Any]] = []

    def run(self) -> None:
        prev = None
        with self.path.open('a') as fh:
            while not self._stop_evt.is_set():
                s, prev = take_sample(self.project, prev)
                self.samples.append(s)
                fh.write(json.dumps({'kind': 'sample', **s}) + '\n')
                fh.flush()
                self._stop_evt.wait(self.every)

    def stop(self) -> None:
        self._stop_evt.set()
