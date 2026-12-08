"""Replay a growing project three ways and score each (cluster growth study).

A set of labelled crop vectors arrives in ten batches. After each batch the clusters are updated by
one of three ways (``streaming``): ``A`` fits everything again, carries identities over and pins the
anchored ones; ``B`` only places each new object (nothing is fitted again); ``C`` places, then
fits again the objects in clusters nobody has looked at. A simulated person then labels what is
unlabelled by cluster (``loop_sim``). The note ``docs/research/cluster_growth_eval.md`` holds the
registered design, bar and statistics; this module is the driver.

Subcommands: ``run`` (fit the cut factor on each set, then replay every way, fit, order and seed),
``summarise`` (tables and the bar's verdicts from the raw outputs), ``check`` (a deterministic
replay twice on a small subset must give identical output).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.bench.parity_metrics import adjusted_rand_index
from scripts.research.cluster_diag import loop_sim as ls, streaming as st


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    Floats = NDArray[np.floating[Any]]
    Ints = NDArray[np.integer[Any]]
    Fit = Callable[[Floats, int], Ints]

REPO = Path(__file__).resolve().parents[3]
VECTORS_DIR = REPO.parent.parent.parent / 'artifacts_local/speed_1113/cluster_rule/vectors'
SETS = ('cars', 'cub', 'aircraft')
ORDERS = ('random', 'by_class', 'large_batch')
WAYS = ('A', 'B', 'C')
FITS = ('kmeans', 'emeans')
SEEDS = (0, 1, 2, 3, 4)
ORDER_SEED = 20261119
BOOTSTRAP_SEED = 20261119
RESAMPLES = 10_000
BATCHES = 10
LARGE_BATCH_AT = 5
LARGE_BATCH_TIMES = 10
IVF_CLUSTERS = (
    512  # the product's ivf defaults, held equal to src/services/clustering/run.py by a test
)
IVF_MIN_PER_CLUSTER = 6
IVF_TRAIN_CAP = 50_000
IVF_NITER = 50
WORK_BAR_SET = 'random'


# ---------------------------------------------------------------- data, orders, fits


def load_set(directory: Path, name: str, limit: int | None = None) -> tuple[Floats, Ints]:
    """Unit vectors and true class names of one set (a seeded random ``limit`` of its objects)."""
    x = np.load(directory / f'{name}.vec.npy').astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    items = json.loads((directory / f'{name}.index.json').read_text())['items']
    truth = np.array([str(i['y']) for i in items])
    if limit is not None and limit < len(x):
        keep = np.sort(np.random.default_rng(ORDER_SEED).choice(len(x), limit, replace=False))
        x, truth = x[keep], truth[keep]
    return x, truth


def batch_plan(
    truth: Sequence[Any] | NDArray[Any], order: str, n_batches: int = BATCHES
) -> list[Ints]:
    """The objects of each batch, as indices into the set."""
    n = len(truth)
    perm = np.random.default_rng(ORDER_SEED).permutation(n)
    if order == 'by_class':
        t = np.asarray(truth)[perm]
        perm = perm[np.argsort(t, kind='stable')]
        return [np.asarray(p, dtype=np.int64) for p in np.array_split(perm, n_batches)]
    if order == 'large_batch':
        unit = n // (n_batches - 1 + LARGE_BATCH_TIMES)
        sizes = [unit] * n_batches
        sizes[LARGE_BATCH_AT] = n - unit * (n_batches - 1)
        edges = np.cumsum([0, *sizes])
        return [perm[edges[i] : edges[i + 1]].astype(np.int64) for i in range(n_batches)]
    if order == 'random':
        return [np.asarray(p, dtype=np.int64) for p in np.array_split(perm, n_batches)]
    msg = f'unknown batch order {order!r}'
    raise ValueError(msg)


def k_for(n: int) -> int:
    """Today's K for the ``ivf`` method."""
    return max(1, min(IVF_CLUSTERS, n // IVF_MIN_PER_CLUSTER))


def fit_kmeans(x: Floats, seed: int) -> Ints:
    """The product's ``ivf`` fit (``_fit_ivf``): spherical FAISS k-means, labels by nearest centroid."""
    import faiss

    if len(x) < 2:
        return np.zeros(len(x), dtype=np.int64)
    k = k_for(len(x))
    train = x
    if len(x) > IVF_TRAIN_CAP:
        picked = np.random.default_rng(seed).choice(len(x), size=IVF_TRAIN_CAP, replace=False)
        train = np.ascontiguousarray(x[np.sort(picked)])
    model = faiss.Kmeans(
        x.shape[1],
        k,
        niter=IVF_NITER,
        nredo=1,
        seed=seed,
        spherical=True,
        verbose=False,
        max_points_per_centroid=max(256, len(train) // max(k, 1) + 1),
    )
    model.train(train)
    _, nearest = model.index.search(x, 1)
    return np.asarray(nearest[:, 0], dtype=np.int64)


def fit_emeans(x: Floats, seed: int) -> Ints:
    """E-means in cosine mode (``faiss.contrib.e_means``, FAISS 1.16); labels from ``assign``."""
    from faiss.contrib.e_means import NumpyEmeans

    k = k_for(len(x))
    if len(x) < 2 or k < 2:
        return np.zeros(len(x), dtype=np.int64)
    model = NumpyEmeans(x.shape[1], k, spherical=True, seed=seed)
    model.train(x)
    _, labels = model.assign(x)
    return np.asarray(labels, dtype=np.int64).reshape(-1)


FIT_FUNCTIONS: dict[str, Fit] = {'kmeans': fit_kmeans, 'emeans': fit_emeans}


# ---------------------------------------------------------------- measures


def moved_in_looked(prev: Ints, now: Ints, looked: set[int]) -> int:
    """Objects that were in a cluster someone looked at and are in another cluster now."""
    kept = np.asarray(sorted(looked), dtype=np.int64)
    was = (prev >= 0) & np.isin(prev, kept)
    return int(np.sum(was & (now != prev)))


def end_flags(
    ident: Ints, truth: Sequence[Any] | NDArray[Any], answers: dict[int, str]
) -> tuple[Ints, Ints, dict[int, str | None]]:
    """Per object: true class is its cluster's plurality true class (``pure``) and is the class the
    person named the cluster (``in_class``; a cluster without answers names nothing)."""
    t = np.asarray(truth)
    pure = np.zeros(len(t), dtype=bool)
    in_class = np.zeros(len(t), dtype=bool)
    names: dict[int, str | None] = {}
    for cid in np.unique(ident[ident >= 0]):
        rows = np.nonzero(ident == cid)[0]
        plural = st.plurality([str(v) for v in t[rows]])
        said = [answers[int(r)] for r in rows if int(r) in answers]
        names[int(cid)] = st.plurality(said)
        pure[rows] = t[rows] == plural
        in_class[rows] = t[rows] == names[int(cid)] if names[int(cid)] is not None else False
    return pure, in_class, names


def wilson(hits: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 95% interval of a rate."""
    if n == 0:
        return math.nan, math.nan
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def paired_bootstrap(
    diff: Floats, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict[str, float]:
    """Mean of a paired difference and its 95% percentile interval (resampling the units)."""
    d = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    step = max(1, 4_000_000 // max(len(d), 1))
    for start in range(0, resamples, step):
        count = min(step, resamples - start)
        means[start : start + count] = d[rng.integers(0, len(d), (count, len(d)))].mean(axis=1)
    return {
        'mean': float(d.mean()),
        'lo': float(np.percentile(means, 2.5)),
        'hi': float(np.percentile(means, 97.5)),
    }


def steadiness(finals: Sequence[Ints]) -> float:
    """Mean adjusted Rand index over every pair of the seeds' final partitions."""
    pairs = list(itertools.combinations(range(len(finals)), 2))
    if not pairs:
        return math.nan
    return float(np.mean([adjusted_rand_index(finals[a], finals[b]) for a, b in pairs]))


def choose_factor(by_factor: dict[float, dict[str, float]], baseline_work: float) -> float:
    """The cut factor fitted on a set: among those whose work is not above way A's, the highest
    ``in_class`` (ties: lower work); when none qualifies, the lowest work."""
    ok = {f: r for f, r in by_factor.items() if r['work'] <= baseline_work}
    if ok:
        return min(ok, key=lambda f: (-ok[f]['in_class'], ok[f]['work'], f))
    return min(by_factor, key=lambda f: (by_factor[f]['work'], f))


# ---------------------------------------------------------------- one replay


@dataclass(frozen=True)
class ReplayJob:
    set: str
    order: str
    way: str
    fit: str
    factor: float
    seed: int

    @property
    def key(self) -> str:
        return f'{self.set}.{self.order}.{self.way}.{self.fit}.f{self.factor:g}.s{self.seed}'


def _seeded(fit: Fit, seed: int) -> Callable[[Floats], Ints]:
    return lambda rows: fit(rows, seed)


def _loop_batch(
    ident: Ints,
    x: Floats,
    truth: Sequence[str],
    answers: dict[int, str],
    labelled: dict[int, str],
    splitter: ls.Splitter,
    seed: int,
) -> ls.Run:
    return ls.run_loop(ident, truth, x, splitter, seed=seed, prior=answers, fixed=labelled)


def replay(
    x: Floats,
    truth: Ints,
    plan: Sequence[Ints],
    way: str,
    fit: Fit,
    seed: int,
    factor: float,
    splitter: ls.Splitter | None = None,
    keep_history: bool = False,
) -> dict[str, Any]:
    """One seeded replay of one way: per-batch rows, final measures and the final cluster of each object."""
    n = len(x)
    split = splitter or ls.AhcSplitter(x, seed)
    ident: Ints = np.full(n, -1, dtype=np.int64)
    names = truth.tolist()
    answers: dict[int, str] = {}
    labelled: dict[int, str] = {}
    looked: set[int] = set()
    anchored: set[int] = set()
    protos: st.Prototypes | None = None
    next_uid = 0
    rows: list[dict[str, Any]] = []
    history: list[Ints] = []
    decisions = unheld = pinned_total = 0
    present: list[Ints] = []
    for t, new in enumerate(plan):
        present.append(new)
        pool = np.concatenate(present)
        prev = ident.copy()
        began = time.perf_counter()
        pinned = 0
        if way == 'A':
            labels = np.full(n, -1, dtype=np.int64)
            labels[pool] = fit(x[pool], seed + t)
            ident, pinned, next_uid = st.refit_and_carry(prev, labels, anchored, next_uid)
        elif protos is None:
            protos, ids = st.prototypes_from_labels(x[new], fit(x[new], seed + t))
            ident[new] = ids
        else:
            ident[new] = st.place(protos, x[new], factor)
        if way == 'C' and protos is not None:
            ident = st.tidy(protos, ident, x, looked, _seeded(fit, seed + t))
        updated = time.perf_counter()
        moved = moved_in_looked(prev, ident, looked)
        run = _loop_batch(ident, x, names, answers, labelled, split, seed * 1000 + t)
        for i in itertools.chain(run.asked, run.review):
            answers[i] = labelled[i] = str(truth[i])
        labelled.update(run.propagated)
        looked |= {int(ident[i]) for i in itertools.chain(run.asked, run.review)}
        anchored |= {int(ident[i]) for i in run.propagated}
        batch_decisions = len(run.asked) + len(run.review)
        decisions += batch_decisions
        unheld += moved
        pinned_total += pinned
        rows.append(
            {
                'batch': t,
                'objects': len(pool),
                'new': len(new),
                'clusters': len(np.unique(ident[ident >= 0])),
                'decisions': batch_decisions,
                'moved_in_looked': moved,
                'anchored_moves': pinned,
                'update_s': updated - began,
                'loop_s': time.perf_counter() - updated,
            }
        )
        if keep_history:
            history.append(ident.copy())
    pure, in_class, _ = end_flags(ident, truth, answers)
    right = sum(labelled[i] == str(truth[i]) for i in labelled)
    return {
        'summary': {
            'objects': n,
            'decisions': decisions,
            'work': decisions / n,
            'purity': float(pure.mean()),
            'in_class': float(in_class.mean()),
            'label_accuracy': right / n,
            'unlabelled': n - len(labelled),
            'disruption_unheld': unheld,
            'anchored_moves': pinned_total,
            'disruption': unheld + pinned_total,
            'clusters': len(np.unique(ident[ident >= 0])),
        },
        'batches': rows,
        'final': ident,
        'pure': pure,
        'in_class': in_class,
        'history': history,
    }


# ---------------------------------------------------------------- jobs and the run


_SET_CACHE: dict[tuple[str, int | None], tuple[Floats, Ints]] = {}


def run_job(job: ReplayJob, directory: Path, out: Path, limit: int | None) -> str:
    """Replay one job unless its output exists; returns the job key."""
    done = out / f'{job.key}.json'
    if done.exists():
        return job.key
    cache_key = (job.set, limit)
    if cache_key not in _SET_CACHE:
        _SET_CACHE[cache_key] = load_set(directory, job.set, limit)
    x, truth = _SET_CACHE[cache_key]
    result = replay(
        x,
        truth,
        batch_plan(truth, job.order),
        job.way,
        FIT_FUNCTIONS[job.fit],
        job.seed,
        job.factor,
    )
    np.savez_compressed(
        out / f'{job.key}.npz',
        final=result['final'].astype(np.int32),
        pure=result['pure'],
        in_class=result['in_class'],
    )
    tmp = out / f'{job.key}.json.tmp'
    tmp.write_text(
        json.dumps({'job': asdict(job), 'summary': result['summary'], 'batches': result['batches']})
    )
    tmp.rename(done)
    return job.key


def _init_worker() -> None:
    import faiss

    faiss.omp_set_num_threads(1)


def run_jobs(
    jobs: Sequence[ReplayJob], directory: Path, out: Path, limit: int | None, workers: int
) -> None:
    pending = [j for j in jobs if not (out / f'{j.key}.json').exists()]
    print(f'{len(pending)} of {len(jobs)} replays to run', flush=True)
    if workers <= 1:
        for i, job in enumerate(pending, 1):
            run_job(job, directory, out, limit)
            print(f'[{i}/{len(pending)}] {job.key}', flush=True)
        return
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        futures = [pool.submit(run_job, j, directory, out, limit) for j in pending]
        for i, future in enumerate(futures, 1):
            print(f'[{i}/{len(pending)}] {future.result()}', flush=True)


def load_rows(out: Path) -> dict[str, dict[str, Any]]:
    return {
        p.stem: json.loads(p.read_text())
        for p in sorted(out.glob('*.json'))
        if p.stem not in ('summary', 'factors')
    }


def fitted_factors(rows: dict[str, dict[str, Any]], sets: Sequence[str]) -> dict[str, float]:
    """The cut factor fitted on each set from the stage-one replays (way B, k-means, random order)."""
    chosen: dict[str, float] = {}
    for name in sets:
        by_factor: dict[float, list[dict[str, Any]]] = {}
        base: list[float] = []
        for r in rows.values():
            j, s = r['job'], r['summary']
            if j['set'] != name or j['fit'] != 'kmeans' or j['order'] != WORK_BAR_SET:
                continue
            if j['way'] == 'B':
                by_factor.setdefault(j['factor'], []).append(s)
            elif j['way'] == 'A':
                base.append(s['work'])
        table = {
            f: {
                'work': float(np.mean([s['work'] for s in v])),
                'in_class': float(np.mean([s['in_class'] for s in v])),
            }
            for f, v in by_factor.items()
        }
        chosen[name] = choose_factor(table, float(np.mean(base)))
    return chosen


def stage_one(sets: Sequence[str], grid: Sequence[float], seeds: Sequence[int]) -> list[ReplayJob]:
    jobs = [
        ReplayJob(s, WORK_BAR_SET, 'B', 'kmeans', f, sd) for s in sets for f in grid for sd in seeds
    ]
    return jobs + [ReplayJob(s, WORK_BAR_SET, 'A', 'kmeans', 0.0, sd) for s in sets for sd in seeds]


def stage_two(
    sets: Sequence[str], orders: Sequence[str], seeds: Sequence[int], factors: dict[str, float]
) -> list[ReplayJob]:
    jobs: list[ReplayJob] = []
    for target in sets:
        used = sorted({factors[s] for s in sets if s != target} or set(factors.values()))
        for order, fit, seed in itertools.product(orders, FITS, seeds):
            jobs.append(ReplayJob(target, order, 'A', fit, 0.0, seed))
            jobs += [
                ReplayJob(target, order, way, fit, f, seed) for way in ('B', 'C') for f in used
            ]
    return jobs


def cmd_run(args: argparse.Namespace) -> int:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sets, orders = args.sets, args.orders
    run_jobs(stage_one(sets, args.grid, args.seeds), args.vectors, out, args.limit, args.jobs)
    factors = fitted_factors(load_rows(out), sets)
    (out / 'factors.json').write_text(json.dumps(factors))
    print('fitted cut factors', factors, flush=True)
    run_jobs(stage_two(sets, orders, args.seeds, factors), args.vectors, out, args.limit, args.jobs)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """The same replay twice on a small subset must give identical output (timings excluded)."""
    x, truth = load_set(args.vectors, args.sets[0], args.limit)
    plan = batch_plan(truth, 'random')
    for way in WAYS:
        for fit in FITS:
            first, second = (
                replay(x, truth, plan, way, FIT_FUNCTIONS[fit], 0, 1.5) for _ in range(2)
            )
            same = (
                first['summary'] == second['summary']
                and np.array_equal(first['final'], second['final'])
                and [b['decisions'] for b in first['batches']]
                == [b['decisions'] for b in second['batches']]
            )
            print(f'{way} {fit}: {"identical" if same else "DIFFERENT"}', flush=True)
            if not same:
                return 1
    return 0


# ---------------------------------------------------------------- summary and the bar


def _cell(rows: dict[str, dict[str, Any]], **want: Any) -> list[tuple[dict[str, Any], str]]:
    found = [(r, key) for key, r in rows.items() if all(r['job'][k] == v for k, v in want.items())]
    return sorted(found, key=lambda rk: rk[0]['job']['seed'])


def _mean_flags(cell: list[tuple[dict[str, Any], str]], out: Path, name: str) -> Floats:
    return np.mean([np.load(out / f'{key}.npz')[name].astype(float) for _, key in cell], axis=0)


def judge_cell(
    rows: dict[str, dict[str, Any]],
    out: Path,
    target: str,
    order: str,
    way: str,
    fit: str,
    factor: float,
) -> dict[str, Any]:
    """One way against way A (same set, order and fit): the bar's disruption, accuracy and work tests."""
    mine = _cell(rows, set=target, order=order, way=way, fit=fit, factor=factor)
    base = _cell(rows, set=target, order=order, way='A', fit=fit)
    if not mine or not base or len(mine) != len(base):
        return {'missing': True}
    result: dict[str, Any] = {
        'disruption': sum(r['summary']['disruption'] for r, _ in mine),
        'work': float(np.mean([r['summary']['work'] for r, _ in mine])),
        'work_A': float(np.mean([r['summary']['work'] for r, _ in base])),
    }
    for name in ('purity', 'in_class'):
        diff = _mean_flags(mine, out, name if name == 'in_class' else 'pure') - _mean_flags(
            base, out, name if name == 'in_class' else 'pure'
        )
        result[f'{name}_diff'] = paired_bootstrap(diff)
        result[name] = float(np.mean([r['summary'][name] for r, _ in mine]))
        result[f'{name}_A'] = float(np.mean([r['summary'][name] for r, _ in base]))
    work_diff = np.array(
        [
            a['summary']['work'] - b['summary']['work']
            for (a, _), (b, _) in zip(mine, base, strict=True)
        ]
    )
    result['work_diff'] = paired_bootstrap(work_diff)
    result['steadiness'] = steadiness([np.load(out / f'{key}.npz')['final'] for _, key in mine])
    result['steadiness_A'] = steadiness([np.load(out / f'{key}.npz')['final'] for _, key in base])
    result['passes'] = {
        'disruption': result['disruption'] == 0,
        'purity': result['purity_diff']['hi'] >= 0,
        'in_class': result['in_class_diff']['hi'] >= 0,
        'work': result['work_diff']['lo'] <= 0,
    }
    return result


def compare_fits(
    rows: dict[str, dict[str, Any]], out: Path, target: str, order: str, way: str, factor: float
) -> dict[str, Any]:
    """E-means against k-means inside one way: accuracy interval and steadiness."""
    cells = {
        fit: _cell(
            rows, set=target, order=order, way=way, fit=fit, factor=0.0 if way == 'A' else factor
        )
        for fit in FITS
    }
    if not all(cells.values()):
        return {'missing': True}
    result: dict[str, Any] = {}
    for name, flag in (('purity', 'pure'), ('in_class', 'in_class')):
        diff = _mean_flags(cells['emeans'], out, flag) - _mean_flags(cells['kmeans'], out, flag)
        result[f'{name}_diff'] = paired_bootstrap(diff)
    steady = {
        f: steadiness([np.load(out / f'{k}.npz')['final'] for _, k in c]) for f, c in cells.items()
    }
    result['steadiness'] = steady
    result['passes'] = {
        'purity': result['purity_diff']['hi'] >= 0,
        'in_class': result['in_class_diff']['hi'] >= 0,
        'steadier': steady['emeans'] > steady['kmeans'],
    }
    return result


def roll_up(cells: dict[str, dict[str, Any]], fits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The bar over every cell: which ways pass on every set, order and fold, and the fit rule.

    The 100,000-object update time is a separate row (``fit_timing.py``) and is not judged here.
    """
    ways: dict[str, Any] = {}
    for way in ('B', 'C'):
        mine = {k: v for k, v in cells.items() if k.split('|')[2] == way}
        failed = sorted({t for v in mine.values() for t, ok in v['passes'].items() if not ok})
        ways[way] = {
            'cells': len(mine),
            'fails': failed,
            'passes_replay_bar': bool(mine) and not failed,
        }
    emeans = {k: v for k, v in fits.items() if not v.get('missing')}
    ok = bool(emeans) and all(all(v['passes'].values()) for v in emeans.values())
    return {'ways': ways, 'emeans_replaces_kmeans': ok, 'fit_cells': len(emeans)}


def cmd_summarise(args: argparse.Namespace) -> int:
    out = args.out
    rows = load_rows(out)
    factors = json.loads((out / 'factors.json').read_text())
    sets = sorted({r['job']['set'] for r in rows.values()})
    report: dict[str, Any] = {'factors': factors, 'cells': {}, 'fit_cells': {}}
    for target, order, way, fit in itertools.product(sets, ORDERS, ('B', 'C'), FITS):
        for source in sets:
            if source == target and len(sets) > 1:
                continue
            f = factors[source]
            verdict = judge_cell(rows, out, target, order, way, fit, f)
            if not verdict.get('missing'):
                report['cells'][f'{target}|{order}|{way}|{fit}|fit_on_{source}|f{f:g}'] = verdict
    for target, order, way in itertools.product(sets, ORDERS, WAYS):
        for source in sorted({s for s in sets if s != target} or set(sets)):
            f = factors[source]
            verdict = compare_fits(rows, out, target, order, way, f)
            if not verdict.get('missing'):
                report['fit_cells'][f'{target}|{order}|{way}|fit_on_{source}|f{f:g}'] = verdict
    report['roll_up'] = roll_up(report['cells'], report['fit_cells'])
    (out / 'summary.json').write_text(json.dumps(report, indent=1))
    print(f'{len(report["cells"])} cells written to {out / "summary.json"}')
    print(json.dumps(report['roll_up']))
    return 0


# ---------------------------------------------------------------- command line


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'summarise', 'check'):
        p = sub.add_parser(name)
        p.add_argument(
            '--out',
            type=Path,
            required=True,
            help='folder of raw outputs (kept under artifacts_local/research/)',
        )
        p.add_argument('--vectors', type=Path, default=VECTORS_DIR)
        p.add_argument('--sets', nargs='+', default=list(SETS), choices=SETS)
        p.add_argument(
            '--limit',
            type=int,
            default=None,
            help='replay a seeded random subset of this many objects',
        )
        p.add_argument('--orders', nargs='+', default=list(ORDERS), choices=ORDERS)
        p.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
        p.add_argument('--grid', nargs='+', type=float, default=list(st.GROW_FACTORS))
        p.add_argument('--jobs', type=int, default=8, help='worker processes (one thread each)')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    return {'run': cmd_run, 'summarise': cmd_summarise, 'check': cmd_check}[args.cmd](args)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    sys.exit(main())
