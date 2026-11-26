"""Write the table of the final benchmark (chapter 6 run B1) from the raw files of its holds.

    report.py --dir artifacts_local/bench/final --out artifacts_local/bench/final/table.md

Reads every row folder under ``--dir`` (``<label>/hold_NN.json``, ``finish.json``,
``reads_routes.json``, ``reads_findable.json``, ``vectors10m/vectors_10m.json``) and prints one
Markdown section shaped for ``docs/PERFORMANCE.md``. A row that failed is printed as
``failed, cause: ...`` (nothing is tuned during the run); a hold record without a failed-photo count is
refused. Private-set rows carry numbers only: no name or path of a photo is ever written here.

Runbook (the coordinator runs it at the chapter 6 gate; ``OUT`` is
``artifacts_local/bench/final``, ``DATA`` the datasets folder, ``PY`` the repo's ``.venv/bin/python``, every GPU command under
``oplock.sh`` for at most 10 minutes, and a stack from the clean local-bundle install of lane P2):

1. Disk first (CPU only, minutes). ``PY scripts/bench/final/vectors_10m.py preflight --npz SYNTH.npz
   --disk-path DIR`` prints the 10M row's sizes; add the 500,000-photo set, the 100,000 folder (about
   18 GB), the replicas and their derived files; if the sum does not fit the free space, stop and
   report the size (the owner decides what to remove). Make the 100,000 folder (10-20 min):
   ``PY scripts/bench/final/distinct_sets.py --zip .../coco_train2017/train2017.zip --out
   $DATA/coco_train2017_100k`` (a new folder under the install's source root).
2. One project per row, then its holds, each hold one lock window (9 min + start/stop):
   ``PY scripts/validation/ch4_load_library.py create --kind library SLUG``, then repeat
   ``PY scripts/bench/final/ingest_holds.py hold --project SLUG --folder DIR --label ROW --out-dir OUT
   --stack-prefix PREFIX --cards 1 --gpus 0`` while its exit code is 0; exit 20 means the ingest
   ended (a failed hold, exit 1, stops the row: report its cause). A hold marked ``discarded`` is
   run again. Then ``ingest_holds.py finish --project SLUG --label ROW --out-dir OUT --data-dir D
   --pg-container C`` (seconds; the 500,000 row's ``du`` takes minutes).
   Rows and expected length at about 40 photos/s: ``coco2k`` (op-bench-v1/coco2k manifest, one hold, 1-3
   min), ``setp2k`` (private, one or two holds, 3-10 min), ``coco2k_s3`` (the S3 overlay of lane BK8b up:
   same 2,000 photos in a fresh project, one hold; also list that the bucket holds every derived file),
   ``coco100k`` (about 5 holds, 50 min), ``coco500k`` (L-S0's set, about 23 holds, 3.5-4 h).
3. Findable (seconds each, after the 2,000-photo rows and after the 100,000 row, using the probe
   list ``op-bench-v1/o365_200`` as probes that are not in the library): ``PY
   scripts/bench/final/reads.py findable --project SLUG --label ROW --probe-list LIST --out-dir OUT``.
4. Reads on the real libraries (about 1 min each): ``reads.py routes --project SLUG --label ROW
   --column 500k --out-dir OUT [--expect-rows 500000]`` for ``coco100k`` and ``coco500k``.
5. Replicas (PostgreSQL, CPU, about an hour each, under the host lock as chapter 4 states):
   ``PY scripts/bench/library_build_scale_replica.py --source coco500k-slug --project bench-1m
   --copies 2`` and ``--project bench-5m --copies 10`` (500,000 base photos times the copies), then
   ``reads.py routes --project bench-1m --label replica1m --column 5m --expect-rows 1000000`` and the
   same for ``bench-5m`` / ``replica5m`` / 5000000. Label every number "replica".
6. Library-only memory (two clean installs, tiers ``core,cropwright,render``, profile ``minimal`` on the
   12 GB card and ``standard`` on a 48 GB card): per install, hold the 2,000 ``coco2k`` photos with
   ``--gpus CARD`` and label ``libonly_minimal`` / ``libonly_standard``, run ``reads.py routes`` (the
   search, people and map rows load their models), then run ``hold`` once more on the finished source:
   a hold that stores nothing is read as a probe of resident memory and joins the peak per service.
7. 10,000,000 vectors (CPU; hours: the HNSW build at this size is the long part and cannot be split
   into 10-minute windows, so ask for the CPU window): ``PY scripts/bench/gen_synthetic_embeddings.py
   --base REAL.npz --out SYNTH.npz --n 10000000 --seed 7``; start the bench database ``docker compose
   -p vecdb -f docker/bench/vectordb/compose.yml --profile pgvector up -d pgvector`` (its data volume
   is on the root disk unless an override file binds it to NVMe); ``PY
   scripts/bench/final/vectors_10m.py run --npz SYNTH.npz --disk-path DIR --out-dir OUT``. It needs
   an environment that has the ``pgvector`` Python package (the shared ``.venv`` does not).
8. ``PY scripts/bench/final/report.py --dir OUT --out OUT/table.md``; the section goes into
   ``docs/PERFORMANCE.md`` and the numbers of step 6 into the hardware section of INSTALLATION.md.
Never delete OUT. Check each row's ``failed``, ``duplicates`` and ``library_count_matches``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.final.stitch import Stitched, StitchError, stitch


TITLES: Final = {
    'coco2k': '2,000 public photos (op-bench-v1/coco2k), local folder',
    'setp2k': '2,000 private 20 MP photos (op-bench-v1/setp2k), numbers only',
    'coco2k_s3': '2,000 public photos (op-bench-v1/coco2k), local S3 store',
    'coco100k': '100,000 distinct public photos (COCO train2017, first 100,000 names)',
    'coco500k': '500,000 distinct public photos with capture times',
    'replica1m': 'replica, 1,000,000 rows',
    'replica5m': 'replica, 5,000,000 rows',
    'libonly_minimal': 'library only, profile minimal (12 GB card)',
    'libonly_standard': 'library only, profile standard (48 GB card)',
}
RECORD_GLOB: Final = 'hold_[0-9][0-9].json'


def is_probe(record: Mapping[str, Any]) -> bool:
    """A hold on a finished source that stored nothing: it only looked at resident memory."""
    return bool(record.get('finished')) and not record.get('photos') and bool(record.get('skipped'))


def load_holds(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob(RECORD_GLOB))]


def row_notes(records: Sequence[Mapping[str, Any]], run: Stitched) -> tuple[list[str], str | None]:
    """Remarks on a row and its failure cause, if any (a row that failed says why, rule 3)."""
    notes = [run.sentence]
    cause = None
    if run.failed:
        cause = f'{run.failed} photos failed'
    if not any(r.get('finished') for r in records if not r.get('discarded')):
        cause = cause or 'the ingest did not run to its end'
    if run.duplicates:
        notes.append(f'{run.duplicates} byte copies counted by the server, not as photos')
    if any(r.get('library_count_matches') is False for r in records):
        notes.append('library count differs from the photos stored in a hold: check')
    return notes, cause


def ingest_row(label: str, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The numbers of one ingest row; refuses a hold without a failed-photo count."""
    run = stitch([r for r in records if not is_probe(r)])
    notes, cause = row_notes(records, run)
    return {'label': label, 'run': run, 'notes': notes, 'cause': cause}


def peak_memory(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Highest card memory (MiB) per container over every hold, probes included."""
    peak: dict[str, int] = {}
    for record in records:
        for name, mib in (record.get('gpu_peak_mib_by_service') or {}).items():
            peak[name] = max(peak.get(name, 0), int(mib))
    return peak


def _fmt(value: float | None, digits: int = 2) -> str:
    return '-' if value is None else f'{value:,.{digits}f}'


def ingest_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    out = [
        '| Row | Photos | Photos/s | Per card | Per core | Failed | GPU h per million | Load | Notes |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for row in rows:
        run: Stitched = row['run']
        spread = (
            f'{_fmt(run.rate_min, 1)} to {_fmt(run.rate_max, 1)} per hold, '
            f'spread {_fmt(run.spread_pct, 1)} % of the median'
        )
        verdict = f'failed, cause: {row["cause"]}; ' if row['cause'] else ''
        out.append(
            f'| {TITLES.get(row["label"], row["label"])} | {run.photos:,} | {_fmt(run.rate)} '
            f'| {_fmt(run.per_card)} | {_fmt(run.per_core)} | {run.failed} '
            f'| {_fmt(run.gpu_hours_per_million)} | {_fmt(run.load_avg_max, 1)} '
            f'| {verdict}{"; ".join(row["notes"])} ({spread}) |'
        )
    return out


def finish_table(finishes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    out = [
        '| Row | Photos | Data folder per photo | Database per photo | Index build jobs |',
        '|---|---|---|---|---|',
    ]
    for label, fin in finishes.items():
        jobs = [j for j in fin.get('jobs', []) if 'index' in j['kind']]
        built = ', '.join(f'{j["kind"]} {_fmt(j["seconds"], 0)} s' for j in jobs) or 'not recorded'
        out.append(
            f'| {TITLES.get(label, label)} | {fin.get("photos") or "-"} '
            f'| {_fmt_bytes(fin.get("data_dir_bytes_per_photo"))} '
            f'| {_fmt_bytes(fin.get("database_bytes_per_photo"))} | {built} |'
        )
    return out


def _fmt_bytes(value: float | None) -> str:
    return '-' if value is None else f'{value / 1e6:,.2f} MB'


def findable_table(rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    out = [
        '| Row | Photos probed | Timeline p50 / p95 (s) | Search p50 / p95 (s) | Load | Verdict |',
        '|---|---|---|---|---|---|',
    ]
    for label, row in rows.items():
        t, s = row['timeline'], row['search']
        out.append(
            f'| {TITLES.get(label, label)} | {row["photos"]} '
            f'| {_fmt(t["p50_s"])} / {_fmt(t["p95_s"])} | {_fmt(s["p50_s"])} / {_fmt(s["p95_s"])} '
            f'| {_fmt(row["load_avg"], 1)} | {row["verdict"]} |'
        )
    return out


def routes_table(label: str, record: Mapping[str, Any]) -> list[str]:
    out = [
        (
            f'{TITLES.get(label, label)}: {record["library_rows"]:,} rows, budget column '
            f'{record["column"]}, {record["runs"]} runs x {len(record["rows"][0]["repetitions"])} repetitions '
            '(client time over loopback; label "replica" where it is one).'
        ),
        '',
        '| Read | Budget (ms) | Worst p95 (ms) | p50 / p99 of that run (ms) | Load | Verdict |',
        '|---|---|---|---|---|---|',
    ]
    for row in record['rows']:
        worst = max(row['repetitions'], key=lambda r: r['p95_ms'])
        bar = '-' if row['bar_ms'] is None else f'{row["bar_ms"]:g}'
        out.append(
            f'| {row["row"]} | {bar} | {_fmt(row["worst_p95_ms"], 1)} '
            f'| {_fmt(worst["p50_ms"], 1)} / {_fmt(worst["p99_ms"], 1)} '
            f'| {_fmt(row["load_avg"], 1)} | {row["verdict"]} |'
        )
    return out


def memory_table(peaks: Mapping[str, Mapping[str, int]]) -> list[str]:
    out = ['| Install | Container | Peak card memory (MiB) |', '|---|---|---|']
    for label, peak in peaks.items():
        for name, mib in sorted(peak.items()):
            out.append(f'| {TITLES.get(label, label)} | {name} | {mib:,} |')
        if not peak:
            out.append(f'| {TITLES.get(label, label)} | not recorded | - |')
    return out


def vectors_table(record: Mapping[str, Any]) -> list[str]:
    peak = record['peak_memory_bytes']
    out = [
        (
            f'{record["vectors"]:,} vectors of {record["dim"]} dimensions ({record["data"]}); '
            f'index {record["index"]["method"]} m {record["index"]["m"]}, ef_construction '
            f'{record["index"]["ef_construction"]}; {record["index"]["build"]}. No recall claim '
            f'({record["recall"]}).'
        ),
        '',
        '| Load (s) | HNSW build (s) | Filter indexes (s) | Peak memory (GB) | Size (GB) | Bytes per vector |',
        '|---|---|---|---|---|---|',
        (
            f'| {_fmt(record["load_s"], 0)} | {_fmt(record["hnsw_build_s"], 0)} '
            f'| {_fmt(record["filter_indexes_s"], 0)} | {_fmt(peak.get("current", 0) / 1e9, 1)} '
            f'| {_fmt(record["size_bytes"] / 1e9, 1)} | {_fmt(record["size_bytes_per_vector"], 0)} |'
        ),
        '',
        '| Filter | ef_search | p95 median (ms) | p95 min to max (ms) | Short answers |',
        '|---|---|---|---|---|',
    ]
    for cell in record['latency']:
        short = sum(r['short_results'] for r in cell['repetitions'])
        out.append(
            f'| {cell["filter"]} | {cell["ef_search"]} | {_fmt(cell["p95_median_ms"], 1)} '
            f'| {_fmt(cell["p95_min_ms"], 1)} to {_fmt(cell["p95_max_ms"], 1)} | {short} |'
        )
    return out


def _read(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def render(root: Path) -> str:
    """The whole section from the row folders under ``root``."""
    ingest: list[dict[str, Any]] = []
    finishes: dict[str, Any] = {}
    findable: dict[str, Any] = {}
    peaks: dict[str, dict[str, int]] = {}
    sections: list[str] = ['## Final benchmark (chapter 6, run B1)', '']
    reads: list[list[str]] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        label = folder.name
        records = load_holds(folder)
        if records:
            ingest.append(ingest_row(label, records))
            if label.startswith('libonly_'):
                peaks[label] = peak_memory(records)
        if (fin := _read(folder / 'finish.json')) is not None:
            finishes[label] = fin
        if (fnd := _read(folder / 'reads_findable.json')) is not None:
            findable[label] = fnd
        if (routes := _read(folder / 'reads_routes.json')) is not None:
            reads.append(routes_table(label, routes))
    blocks = [
        ('### Ingest', ingest_table(ingest) if ingest else []),
        ('### Disk, database and index jobs', finish_table(finishes) if finishes else []),
        ('### Time until a new photo is findable', findable_table(findable) if findable else []),
        (
            '### Library-only install, peak card memory per service',
            memory_table(peaks) if peaks else [],
        ),
    ]
    for title, lines in blocks:
        if lines:
            sections += [title, '', *lines, '']
    for lines in reads:
        sections += ['### Library reads', '', *lines, '']
    vec = _read(root / 'vectors10m' / 'vectors_10m.json')
    if vec is not None:
        sections += ['### 10,000,000 vectors', '', *vectors_table(vec), '']
    return '\n'.join(sections)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--dir', type=Path, required=True, help='the folder of the raw row folders')
    parser.add_argument('--out', type=Path, default=None, help='write here as well as to stdout')
    args = parser.parse_args(argv)
    try:
        text = render(args.dir)
    except (StitchError, OSError, KeyError) as exc:
        sys.stderr.write(f'report: {exc}\n')
        return 2
    if args.out is not None:
        args.out.write_text(text)
    sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
