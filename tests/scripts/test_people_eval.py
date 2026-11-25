"""People evaluation kit: statistics, the held-out split, the verdicts and the fetch wrapper. CPU only, no network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

from scripts.bench import library_eval_people as ev
from scripts.bench._eval_stats import clopper_pearson, rate
from scripts.datasets import commons_faces as cf, fetch_commons_faces as fetch


def _answer(
    path: Path, *, per_identity: int = 40, same_vector: bool = False, seed: int = 1
) -> None:
    """Stored face-API answer for 3 identities: one detection per image, tight clusters in 64 dims."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, 64))
    if same_vector:
        centres[:] = centres[0]
    identity, emb, box = [], [], []
    for i in range(3):
        for j in range(per_identity):
            identity.append(f'person_{i}')
            emb.append(centres[i] + rng.normal(scale=0.05, size=64))
            side = 0.03 + 0.3 * j / per_identity  # normalised side, 1000 px image: 30 to 330 px
            box.append([0.4, 0.4, 0.4 + side, 0.4 + side])
    n = len(identity)
    np.savez(
        path,
        files=np.array([f'{k}.jpg' for k in range(n)]),
        identity=np.array(identity),
        width=np.full(n, 1000, dtype=np.int32),
        height=np.full(n, 1000, dtype=np.int32),
        face_img=np.arange(n, dtype=np.int64),
        box=np.array(box, dtype=np.float32),
        emb=np.array(emb, dtype=np.float32),
    )


def test_clopper_pearson_exact_edges() -> None:
    lower, upper = clopper_pearson(100, 100)
    assert lower == pytest.approx(0.05 ** (1 / 100))
    assert upper == 1.0
    lower, upper = clopper_pearson(0, 100)
    assert lower == 0.0
    assert upper == pytest.approx(1 - 0.05 ** (1 / 100))
    assert clopper_pearson(0, 0) == (0.0, 1.0)


def test_clopper_pearson_known_value() -> None:
    # 2000 of 2000 correct: lower bound 0.05 ** (1/2000), the registered precision bar is reachable
    assert clopper_pearson(2000, 2000)[0] > ev.PRECISION_LOWER_BAR
    # defining property, checked with the binomial tail instead of the beta quantile
    lower, upper = clopper_pearson(19, 20)
    assert binom.sf(18, 20, lower) == pytest.approx(0.05, abs=1e-6)  # P(X >= 19 | p = lower)
    assert binom.cdf(19, 20, upper) == pytest.approx(0.05, abs=1e-6)  # P(X <= 19 | p = upper)


def test_bars_are_registered_constants() -> None:
    assert (ev.PRECISION_BAR, ev.PRECISION_LOWER_BAR, ev.MIN_ACCEPTED) == (0.99, 0.985, 2000)


def test_precision_needs_rate_and_lower_bound() -> None:
    assert not ev.meets_precision(rate(0, 0))
    assert not ev.meets_precision(rate(99, 100))  # point estimate .99, lower bound far below .985
    assert ev.meets_precision(rate(3000, 3000))


@pytest.fixture
def small_scale(monkeypatch) -> None:
    """Three identities cannot reach 2,000 samples or a 0.985 lower bound; the logic is what is tested."""
    monkeypatch.setattr(ev, 'MIN_ACCEPTED', 10)
    monkeypatch.setattr(ev, 'MIN_BIN_SAMPLE', 3)
    monkeypatch.setattr(ev, 'PRECISION_LOWER_BAR', 0.5)


def test_evaluate_on_three_identities_is_split_by_identity(tmp_path: Path, small_scale) -> None:
    _answer(tmp_path / 'a.npz')
    faces = ev.pool({'fix': ev.load_set(tmp_path / 'a.npz')})
    result, code = ev.evaluate(faces, seed=0)
    assert code == 0, result['verdict']
    assert result['identities_fit'] == 1
    assert result['identities_test'] == 2
    assert result['precision']['rate'] == 1.0
    assert result['accepted'] >= 10
    bins = result['recall_by_side']
    assert len(bins) == len(ev.SIDE_BIN_EDGES) - 1
    # sides run 30..330 px, so the first bin (< 40 px) holds the few small faces and the last (>= 160) the large ones
    assert bins[-1]['reviewed']['n'] > 0
    assert bins[-1]['reviewed']['rate'] == 1.0


def test_a_person_in_two_sets_is_one_identity(tmp_path: Path, small_scale) -> None:
    # LFW, CALFW and CPLFW hold the same people: the split keeps a person on one side and a face of a person
    # from one set assigned to the same person's faces from the other set is a correct assignment
    _answer(tmp_path / 'a.npz')
    _answer(tmp_path / 'b.npz')
    faces = ev.pool({n: ev.load_set(tmp_path / f'{n}.npz') for n in ('a', 'b')})
    result, code = ev.evaluate(faces, seed=0)
    assert result['identities_fit'] + result['identities_test'] == 3
    assert code == 0, result['verdict']
    assert result['precision']['rate'] == 1.0


def test_run_stops_when_fewer_than_the_minimum_are_accepted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ev, 'PRECISION_LOWER_BAR', 0.5)
    _answer(tmp_path / 'a.npz')
    result, code = ev.evaluate(ev.load_set(tmp_path / 'a.npz'), seed=0)
    assert code == ev.EXIT_TOO_FEW
    assert result['verdict'].startswith('stop:')


def test_indistinguishable_identities_fail_the_fit(tmp_path: Path) -> None:
    _answer(tmp_path / 'a.npz', same_vector=True)
    result, code = ev.evaluate(ev.load_set(tmp_path / 'a.npz'), seed=0)
    assert code == ev.EXIT_NO_FIT
    assert result['fit']['fitted_auto_cosine'] is None
    assert 'precision' not in result


def test_main_writes_the_result_and_exit_code(tmp_path: Path, small_scale) -> None:
    _answer(tmp_path / 'a.npz')
    out = tmp_path / 'out' / 'r.json'
    assert ev.main(['--set', f'fix={tmp_path / "a.npz"}', '--out', str(out)]) == 0
    assert json.loads(out.read_text())['verdict'] == 'precision bar met'


def test_set_argument_needs_a_name() -> None:
    with pytest.raises(SystemExit):
        ev.main(['--set', 'nopath', '--out', 'x.json'])


def test_fetch_builds_with_the_committed_pin_when_absent(tmp_path: Path, monkeypatch) -> None:
    seen: list[list[str]] = []

    def fake_main(argv: list[str] | None = None) -> int:
        seen.append(list(argv or []))
        return 0

    monkeypatch.setattr(cf, 'main', fake_main)
    assert fetch.main(['--out', str(tmp_path / 'set'), '--cache', str(tmp_path / 'c.json')]) == 0
    argv = seen[0]
    assert argv[0] == 'fetch'
    assert argv[argv.index('--pin') + 1] == str(fetch.PIN)
    assert Path(argv[argv.index('--identities') + 1]).is_file()
    assert fetch.PIN.is_file()


def test_fetch_skips_a_set_that_verifies(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / 'manifest.json').write_text('{}')

    class _Ok:
        ok = True

        def problems(self) -> list[str]:
            return []

    monkeypatch.setattr(fetch, 'verify_dataset_dir', lambda _d: _Ok())
    monkeypatch.setattr(cf, 'main', lambda argv: pytest.fail('must not download'))
    assert fetch.main(['--out', str(tmp_path), '--cache', str(tmp_path / 'c.json')]) == 0
