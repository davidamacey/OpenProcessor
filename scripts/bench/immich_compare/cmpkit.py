"""Shared parts of the Immich vs OpenProcessor comparison tools.

The locations every tool is given (data root, work folder, report folder), the pre-run gate (GPU idle, the
app's CPUs quiet, uptime recorded), the 1 s resource sampler (``docker stats`` for one compose project,
``nvidia-smi`` for one card by UUID), JSONL rows, psql through a container's own environment (no credential
is read out of any file), the photo count of a folder, the reading of the engine's metrics text and the
Immich version check. Machine-specific values (paths, GPU ids, CPU lists, process ids) are arguments; none
is written here. Standard library plus ``prometheus_client`` (for the metrics text), so the tools run under
``python -I``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess  # nosec B404
import threading
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prometheus_client.openmetrics.parser import text_string_to_metric_families


if TYPE_CHECKING:
    import argparse


PHOTO_EXTENSIONS = frozenset({'.jpg', '.jpeg', '.png', '.webp', '.heic', '.tif', '.tiff'})
CMD_TIMEOUT_S = 60
GIB = 1024**3


GH_TIMEOUT_S = 30
METRICS_TIMEOUT_S = 10
IMMICH_REPO = 'immich-app/immich'
REFUSED_EXIT = 3


def now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds')


def run(argv: list[str], *, timeout: float = CMD_TIMEOUT_S, stdin: str | None = None) -> str:
    done = subprocess.run(  # nosec B603  fixed argv lists
        argv, input=stdin, capture_output=True, text=True, timeout=timeout, check=False
    )
    if done.returncode != 0:
        msg = f'{argv[:4]} exited {done.returncode}: {done.stderr.strip()[:400]}'
        raise RuntimeError(msg)
    return done.stdout


def loadavg() -> dict[str, float]:
    one, five, fifteen = Path('/proc/loadavg').read_text().split()[:3]
    return {'load1': float(one), 'load5': float(five), 'load15': float(fifteen)}


def gpu_state(uuid: str) -> dict[str, Any]:
    line = run(
        [
            'nvidia-smi', f'--id={uuid}',
            '--query-gpu=index,pci.bus_id,name,memory.used,memory.total,utilization.gpu',
            '--format=csv,noheader,nounits',
        ]
    ).strip()  # fmt: skip
    index, bus, name, used, total, util = (part.strip() for part in line.split(','))
    apps = run(
        [
            'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
            '--format=csv,noheader,nounits',
        ]
    )  # fmt: skip
    procs = [
        dict(zip(('pid', 'name', 'mib'), (p.strip() for p in row.split(',')[1:]), strict=False))
        for row in apps.splitlines()
        if row.split(',')[0].strip() == uuid
    ]
    return {
        'uuid': uuid, 'index': int(index), 'bus': bus, 'name': name, 'mem_used_mib': int(used),
        'mem_total_mib': int(total), 'util_pct': int(util), 'processes': procs,
    }  # fmt: skip


def project_container_ids(project: str) -> list[str]:
    out = run(['docker', 'compose', '-p', project, 'ps', '-q'])
    return [line.strip() for line in out.splitlines() if line.strip()]


def pid_container(pid: str, ids: list[str]) -> bool:
    try:
        cgroup = Path(f'/proc/{pid}/cgroup').read_text()
    except OSError:
        return False
    return any(cid[:12] in cgroup for cid in ids)


ENV_DATA_ROOT = 'OP_CMP_DATA_ROOT'
ENV_WORK_DIR = 'OP_CMP_WORK_DIR'
ENV_REPORT_DIR = 'OP_CMP_REPORT_DIR'
#: The public sets, as folders under the data root (the layout of the data folder the dataset scripts of
#: ``scripts/datasets/`` write).
SET_SUBDIRS = {
    's1': 'op-bench-v1/images/coco',
    's2': 'coco_val2017/val2017',
    's4': 'eval_faces/lfw/images',
    's6': 'ocr_text/images',
}
SET_NAMES = ('s1', 's2', 's4', 's6', 'shake50', 'pre300')
CPU_SAMPLE_S = 5.0


def add_location_arguments(parser: argparse.ArgumentParser, *, work: bool = False) -> None:
    """``--data-root`` and ``--report-dir`` (and ``--work-dir`` when ``work``), each falling back to its
    environment variable; ``locations`` refuses a missing one."""
    parser.add_argument('--data-root', type=Path, default=os.environ.get(ENV_DATA_ROOT),
                        help=f'folder holding the public sets (default: ${ENV_DATA_ROOT})')  # fmt: skip
    parser.add_argument('--report-dir', type=Path, default=os.environ.get(ENV_REPORT_DIR),
                        help=f'folder whose runs/ receives the rows (default: ${ENV_REPORT_DIR})')  # fmt: skip
    if work:
        parser.add_argument('--work-dir', type=Path, default=os.environ.get(ENV_WORK_DIR),
                            help=f'scratch folder of the Immich stack and its state (default: ${ENV_WORK_DIR})')  # fmt: skip


def location(value: Path | str | None, option: str) -> Path:
    """The folder an option names, resolved; a clear exit when the option was not given."""
    if not value:
        raise SystemExit(f'{option} is required (or its environment variable)')
    return Path(value).expanduser().resolve()


def set_dirs(data_root: Path, work_dir: Path | None = None) -> dict[str, Path]:
    """Set name to host folder: the public sets under ``data_root``, ``shake50`` (the 50-photo shakedown
    set) under ``work_dir``, and ``pre300`` (a manifest of 300 val2017 photos, none in S1)."""
    out = {name: data_root / sub for name, sub in SET_SUBDIRS.items()}
    out['pre300'] = out['s2']
    if work_dir is not None:
        out['shake50'] = work_dir / 'shake50'
    return out


def parse_cpus(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(','):
        lo, _, hi = part.partition('-')
        out += range(int(lo), int(hi or lo) + 1)
    return out


def _cpu_ticks(cpus: list[int]) -> tuple[int, int]:
    busy = total = 0
    wanted = {f'cpu{c}' for c in cpus}
    for line in Path('/proc/stat').read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in wanted:
            ticks = [int(v) for v in fields[1:9]]  # user nice system idle iowait irq softirq steal
            idle = ticks[3] + ticks[4]
            busy += sum(ticks) - idle
            total += sum(ticks)
    return busy, total


def _proc_ticks() -> dict[str, tuple[int, int, str]]:
    """pid -> (utime + stime ticks, the CPU it last ran on, command name) for every process."""
    out = {}
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            raw = stat.read_text()
        except OSError:
            continue
        name = raw[raw.index('(') + 1 : raw.rindex(')')]
        fields = raw[raw.rindex(')') + 2 :].split()
        out[stat.parent.name] = (int(fields[11]) + int(fields[12]), int(fields[36]), name)
    return out


def cpu_busy(
    cpus: list[int], seconds: float = CPU_SAMPLE_S, top: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    """Mean busy percent of ``cpus`` over ``seconds`` from /proc/stat (iowait counts as idle), and the processes
    that used the most CPU in the window while last seen on those CPUs (percent of one core)."""
    hz = os.sysconf('SC_CLK_TCK')
    b0, t0 = _cpu_ticks(cpus)
    p0 = _proc_ticks()
    time.sleep(seconds)  # the measuring window itself
    b1, t1 = _cpu_ticks(cpus)
    p1 = _proc_ticks()
    wanted = set(cpus)
    used: list[dict[str, Any]] = [
        {
            'pid': pid,
            'name': name,
            'cpu': cpu,
            'pct_core': round(100.0 * (ticks - p0[pid][0]) / hz / seconds, 1),
        }
        for pid, (ticks, cpu, name) in p1.items()
        if pid in p0 and cpu in wanted and ticks > p0[pid][0]
    ]
    used.sort(key=lambda row: row['pct_core'], reverse=True)
    return round(100.0 * (b1 - b0) / max(1, t1 - t0), 1), used[:top]


def gate(
    uuid: str,
    *,
    max_cpu_pct: float,
    max_mem_mib: int,
    max_util: int = 5,
    project: str | None = None,
    cpus: str,
    allowed_pids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The pre-run gate: the app's CPUs (``cpus``, the card's NUMA node) average at most ``max_cpu_pct``
    busy over 5 s, the card is at most ``max_util`` busy, and processes that are neither the app's own
    (containers of ``project``) nor in ``allowed_pids`` (an idle process of the host that is left alone)
    hold at most ``max_mem_mib`` on the card. The global load average is recorded as context only. The
    state is returned for the row."""
    cpu_list = parse_cpus(cpus)
    state: dict[str, Any] = {
        'at': now_iso(), 'uptime': run(['uptime']).strip(), **loadavg(),
        'cpus': cpus, 'gpu': gpu_state(uuid),
    }  # fmt: skip
    state['cpus_busy_pct'], state['cpus_top_processes'] = cpu_busy(cpu_list)
    ids = project_container_ids(project) if project else []
    procs = state['gpu']['processes']
    own = [p for p in procs if pid_container(p['pid'], ids)]
    allowed = [p for p in procs if p not in own and p['pid'] in allowed_pids]
    foreign = [p for p in procs if p not in own and p not in allowed]

    def mib(rows: list[dict[str, str]]) -> int:
        return sum(int(p['mib']) for p in rows)

    state['gpu'].update(own_mib=mib(own), allowed_mib=mib(allowed), foreign_mib=mib(foreign))
    # Processes in other PID namespaces can be invisible to nvidia-smi: memory not explained by the
    # listed processes counts as foreign too.
    unexplained = max(0, state['gpu']['mem_used_mib'] - mib(procs))
    reasons = []
    if state['cpus_busy_pct'] > max_cpu_pct:
        reasons.append(f'CPUs {cpus} {state["cpus_busy_pct"]}% busy > {max_cpu_pct}')
    if mib(foreign) + unexplained > max_mem_mib:
        reasons.append(
            f'GPU memory of other processes {mib(foreign) + unexplained} MiB > {max_mem_mib}'
        )
    if state['gpu']['util_pct'] > max_util:
        reasons.append(f'GPU busy {state["gpu"]["util_pct"]}% > {max_util}')
    state['gate'] = {
        'max_cpu_pct': max_cpu_pct, 'max_mem_mib': max_mem_mib, 'max_util': max_util, 'project': project,
        'allowed_pids': list(allowed_pids), 'allowed_present': [p['pid'] for p in allowed],
        'unexplained_mib': unexplained, 'refused': reasons,
    }  # fmt: skip
    return state


GATE_RETRY_S = 30.0


def add_gate_arguments(parser: argparse.ArgumentParser) -> None:
    """The gate's arguments, shared by both apps' ``run``."""
    parser.add_argument(
        '--gpu', required=True, help='GPU UUID the app uses (for the gate and sampler)'
    )
    parser.add_argument(
        '--cpus', required=True, help='the CPU list both apps are pinned to, e.g. 0-11,24-35'
    )
    parser.add_argument('--allow-gpu-pid', action='append', default=[], metavar='PID',
                        help='a process id the gate lets hold the card (an idle process left alone)')  # fmt: skip
    parser.add_argument(
        '--max-cpu-pct', type=float, default=20.0, help='busy %% allowed on the app CPUs (5 s mean)'
    )
    parser.add_argument('--max-mem-mib', type=int, default=1024)
    parser.add_argument(
        '--max-util', type=int, default=5, help='GPU use percent allowed at the gate'
    )
    parser.add_argument(
        '--gate-wait-s', type=float, default=600.0, help='ask a refusing gate again for this long'
    )


def gate_with_wait(args: Any, project: str) -> dict[str, Any]:
    """The gate, asked again every 30 s for up to ``args.gate_wait_s`` while it refuses (a passing spike of
    the host's background); every refused try is kept in the answer."""
    deadline = time.monotonic() + args.gate_wait_s
    tries: list[dict[str, Any]] = []
    while True:
        state = gate(
            args.gpu, max_cpu_pct=args.max_cpu_pct, max_mem_mib=args.max_mem_mib, max_util=args.max_util,
            project=project, cpus=args.cpus, allowed_pids=tuple(args.allow_gpu_pid),
        )  # fmt: skip
        if not state['gate']['refused'] or time.monotonic() + GATE_RETRY_S > deadline:
            state['gate']['refused_tries'] = tries
            return state
        tries.append({'at': state['at'], 'refused': state['gate']['refused'],
                      'top': state['cpus_top_processes'][:5]})  # fmt: skip
        time.sleep(GATE_RETRY_S)


def gate_record(
    uuid: str, project: str | None, cpus: str, allowed_pids: tuple[str, ...] = ()
) -> dict[str, Any]:
    """The same snapshot with nothing refused (after a block, and for idle rows)."""
    return gate(uuid, max_cpu_pct=100, max_mem_mib=1 << 30, max_util=100, project=project, cpus=cpus,
                allowed_pids=allowed_pids)  # fmt: skip


def count_photos(folder: Path) -> int:
    return sum(
        1
        for _root, _dirs, files in os.walk(folder)
        for name in files
        if Path(name).suffix.lower() in PHOTO_EXTENSIONS
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class Jsonl:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, sort_keys=True, default=str)
        with self._lock, self.path.open('a') as handle:
            handle.write(line + '\n')


def compose_containers(project: str) -> list[dict[str, str]]:
    """The running containers of a compose project: name, service, state."""
    out = run(['docker', 'compose', '-p', project, 'ps', '--format', 'json'])
    rows: list[dict[str, str]] = []
    for raw in out.splitlines():
        if not raw.strip():
            continue
        parsed = json.loads(raw)
        rows.extend(
            {'name': item['Name'], 'service': item['Service'], 'state': item['State']}
            for item in (parsed if isinstance(parsed, list) else [parsed])
        )
    return rows


def container_of(project: str, service: str) -> str:
    for row in compose_containers(project):
        if row['service'] == service:
            return row['name']
    msg = f'no running container for service {service} in compose project {project}'
    raise SystemExit(msg)


def psql(container: str, sql: str, *, timeout: float = 30) -> list[list[str]]:
    """Rows of ``sql`` run by psql inside ``container`` as its own POSTGRES_USER on POSTGRES_DB."""
    out = run(
        ['docker', 'exec', '-i', container, 'sh', '-c',
         'psql -X -q -A -t -F "|" -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f -'],
        stdin=sql, timeout=timeout,
    )  # fmt: skip
    return [line.split('|') for line in out.splitlines() if line]


_UNITS = {
    'B': 1,
    'KB': 1e3,
    'MB': 1e6,
    'GB': 1e9,
    'TB': 1e12,
    'KIB': 1024,
    'MIB': 1024**2,
    'GIB': GIB,
}


def parse_size(text: str) -> float:
    text = text.strip()
    for unit in sorted(_UNITS, key=len, reverse=True):
        if text.upper().endswith(unit):
            return float(text[: -len(unit)]) * _UNITS[unit]
    return float(text)


class Sampler:
    """1 s samples into ``out``: ``docker stats`` of every container of ``project`` and ``nvidia-smi`` of
    one card. Rows: ``{"kind":"docker", t, name, cpu_pct, mem_bytes}`` and ``{"kind":"gpu", t, util_pct,
    mem_used_mib}``. Start and stop around a block; ``summary`` gives peaks and means."""

    def __init__(self, out: Path, project: str, gpu_uuid: str, period_s: float = 1.0) -> None:
        self.rows = Jsonl(out)
        self.project = project
        self.uuid = gpu_uuid
        self.period = period_s
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.docker: list[dict[str, Any]] = []
        self.gpu: list[dict[str, Any]] = []

    def _docker_loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                names = [c['name'] for c in compose_containers(self.project)]
                out = (
                    run(
                        ['docker', 'stats', '--no-stream', '--format', '{{json .}}', *names],
                        timeout=20,
                    )
                    if names
                    else ''
                )
            except (RuntimeError, subprocess.TimeoutExpired):
                out = ''
            t = time.time()
            for line in out.splitlines():
                item = json.loads(line)
                row = {
                    'kind': 'docker', 't': t, 'name': item['Name'],
                    'cpu_pct': float(item['CPUPerc'].rstrip('%') or 0),
                    'mem_bytes': parse_size(item['MemUsage'].split('/')[0]),
                }  # fmt: skip
                self.docker.append(row)
                self.rows.write(row)
            self._stop.wait(max(0.0, self.period - (time.monotonic() - started)))

    def _gpu_loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                line = run(
                    ['nvidia-smi', f'--id={self.uuid}', '--query-gpu=utilization.gpu,memory.used',
                     '--format=csv,noheader,nounits'], timeout=10,
                ).strip()  # fmt: skip
                util, used = (int(v) for v in line.split(','))
                row = {'kind': 'gpu', 't': time.time(), 'util_pct': util, 'mem_used_mib': used}
                self.gpu.append(row)
                self.rows.write(row)
            except (RuntimeError, ValueError, subprocess.TimeoutExpired):
                pass
            self._stop.wait(max(0.0, self.period - (time.monotonic() - started)))

    def start(self) -> Sampler:
        for target in (self._docker_loop, self._gpu_loop):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self._threads.append(thread)
        return self

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=30)

    def summary(self, t0: float, t1: float) -> dict[str, Any]:
        """Peaks and means between ``t0`` and ``t1``: whole-stack CPU (sum per sample, in cores), RSS, GPU."""
        by_t: dict[float, list[dict[str, Any]]] = {}
        for row in self.docker:
            if t0 <= row['t'] <= t1:
                by_t.setdefault(row['t'], []).append(row)
        cpu = [sum(r['cpu_pct'] for r in rows) / 100 for rows in by_t.values()]
        mem = [sum(r['mem_bytes'] for r in rows) for rows in by_t.values()]
        per_name: dict[str, float] = {}
        for rows in by_t.values():
            for r in rows:
                per_name[r['name']] = max(per_name.get(r['name'], 0.0), r['mem_bytes'])
        gpu = [r for r in self.gpu if t0 <= r['t'] <= t1]
        return {
            'docker_samples': len(by_t),
            'cpu_cores_mean': round(sum(cpu) / len(cpu), 2) if cpu else None,
            'cpu_cores_peak': round(max(cpu), 2) if cpu else None,
            'rss_stack_peak_gib': round(max(mem) / GIB, 3) if mem else None,
            'rss_peak_per_container_gib': {
                k: round(v / GIB, 3) for k, v in sorted(per_name.items())
            },
            'gpu_samples': len(gpu),
            'gpu_util_mean_pct': round(sum(r['util_pct'] for r in gpu) / len(gpu), 1)
            if gpu
            else None,
            'gpu_util_peak_pct': max((r['util_pct'] for r in gpu), default=None),
            'gpu_mem_peak_mib': max((r['mem_used_mib'] for r in gpu), default=None),
        }


def idle_sample(
    out: Path,
    project: str,
    gpu_uuid: str,
    seconds: float,
    cpus: str,
    allowed_pids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """T11: sample an idle, fully started stack for ``seconds``."""
    sampler = Sampler(out, project, gpu_uuid).start()
    t0 = time.time()
    time.sleep(seconds)  # a fixed measuring window, not a wait for a condition
    t1 = time.time()
    sampler.stop()
    own = gate_record(gpu_uuid, project, cpus, allowed_pids)['gpu']
    return {
        'measure': 'T11', 'window_s': round(t1 - t0, 1), **sampler.summary(t0, t1),
        'gpu_mem_own_mib': own['own_mib'], 'gpu_mem_allowed_mib': own['allowed_mib'],
        'gpu_mem_others_mib': own['foreign_mib'],
    }  # fmt: skip


#: What the two apps do differently whatever the cell, recorded in every row so no number is read as
#: matched when it is not (plan 10 section 4). The CLIP pair is added per row: Immich v3.4.2 ships no
#: MobileCLIP model, so the pair is never matched.
UNMATCHED = (
    'face precision: uint8 builds of the same buffalo_l weights against FP32',
    'OCR version: PP-OCRv6 against PP-OCRv5_mobile',
    'thumbnail sizes and formats differ',
    'people grouping and duplicate detection algorithms differ',
)


def json_object(reply: Any) -> dict[str, Any]:
    """The JSON object an HTTP reply carries (anything else is an error, not a guess)."""
    data = reply.json()
    if not isinstance(data, dict):
        raise RuntimeError(f'expected a JSON object, got {type(data).__name__}')
    return data


def series_key(name: str, labels: dict[str, str]) -> str:
    """``name{a="1",b="2"}`` with the labels sorted, the key of a series in a row's counter delta."""
    if not labels:
        return name
    return name + '{' + ','.join(f'{k}="{v}"' for k, v in sorted(labels.items())) + '}'


def scrape_text(text: str, prefix: str = '') -> dict[str, float]:
    """Every sample of an OpenMetrics text (the engine's metrics endpoint) whose name starts with
    ``prefix``, keyed by ``series_key``. The ``_created`` timestamps are left out. Read with
    ``prometheus_client.openmetrics.parser`` (client_python 0.26): a counter family ``x`` has the samples
    ``x_total``."""
    out: dict[str, float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name.endswith('_created') or not sample.name.startswith(prefix):
                continue
            out[series_key(sample.name, dict(sample.labels))] = float(sample.value)
    return out


def scrape(url: str, prefix: str = '') -> dict[str, float]:
    """``scrape_text`` of the text served at ``url`` (an http(s) metrics endpoint)."""
    if not url.startswith(('http://', 'https://')):
        raise SystemExit(f'a metrics URL starts with http:// or https://, not {url!r}')
    with urllib.request.urlopen(url, timeout=METRICS_TIMEOUT_S) as reply:  # nosec B310  scheme checked above
        return scrape_text(reply.read().decode('utf-8'), prefix)


_SERIES = re.compile(r'^(?P<name>[^{]+)(?:\{(?P<labels>.*)\})?$')
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def parse_series_key(key: str) -> tuple[str, dict[str, str]]:
    """The name and labels of a ``series_key``."""
    found = _SERIES.match(key)
    if found is None:
        raise ValueError(f'not a series key: {key!r}')
    return found['name'], dict(_LABEL.findall(found['labels'] or ''))


def immich_latest_stable() -> str:
    """The tag of the latest stable Immich release. GitHub's "latest" never returns a pre-release
    (docs.github.com, REST "Get the latest release")."""
    return run(['gh', 'api', f'repos/{IMMICH_REPO}/releases/latest', '--jq', '.tag_name'],
               timeout=GH_TIMEOUT_S).strip()  # fmt: skip


def immich_recent_releases(limit: int = 5) -> str:
    """The recent releases, pre-releases marked, for the record beside a row."""
    return run(
        ['gh', 'release', 'list', '--repo', IMMICH_REPO, '--limit', str(limit)],
        timeout=GH_TIMEOUT_S,
    )


def immich_running(base_url: str) -> dict[str, Any]:
    """The running server's ``GET /server/version`` (Immich OpenAPI, ``ServerVersionResponseDto``: integers
    ``major``, ``minor``, ``patch`` and a nullable integer ``prerelease``; no key needed)."""
    url = base_url.rstrip('/') + '/server/version'
    if not url.startswith(('http://', 'https://')):
        raise SystemExit(f'an Immich URL starts with http:// or https://, not {base_url!r}')
    with urllib.request.urlopen(url, timeout=METRICS_TIMEOUT_S) as reply:  # nosec B310  scheme checked above
        parsed: dict[str, Any] = json.loads(reply.read().decode('utf-8'))
    return parsed


def version_label(version: dict[str, Any]) -> str:
    """``v3.4.2`` for a stable server; a pre-release adds ``-prerelease.N`` (the server's own integer)."""
    label = f'v{version["major"]}.{version["minor"]}.{version["patch"]}'
    return (
        label
        if version.get('prerelease') is None
        else f'{label}-prerelease.{version["prerelease"]}'
    )


def is_latest_stable(latest_tag: str, version: dict[str, Any]) -> bool:
    """True when the running server is a stable release equal to the latest stable tag."""
    return version.get('prerelease') is None and version_label(version) == latest_tag


def version_facts(base_url: str) -> dict[str, Any]:
    """What a row records about the Immich version: the latest stable tag, the running version and whether
    they are the same stable release. Raises when GitHub or the server cannot be read (a row without the
    facts is refused, not guessed)."""
    latest = immich_latest_stable()
    running = immich_running(base_url)
    return {
        'immich_latest_stable': latest, 'immich_running': version_label(running),
        'immich_running_raw': running, 'immich_is_latest_stable': is_latest_stable(latest, running),
    }  # fmt: skip
