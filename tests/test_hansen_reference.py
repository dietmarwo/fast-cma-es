"""Reference trajectory and public entry-point coverage for the optional CMA-ES mode."""
import concurrent.futures
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import Bounds

from fcmaes import cmaes, cmaescpp, optimizer

BOX = Bounds(np.full(3, -1.0), np.ones(3))
START = np.array([0.98, -0.94, 0.12])


def reference_options(**changes):
    # Match c-cmaes seed 123 through the public rng/runid arguments.
    seed = int(np.random.default_rng(2).uniform(0, 2**32 - 1))
    options = dict(bounds=BOX, x0=START, input_sigma=[0.23, 0.16, 0.44],
                   rg=np.random.default_rng(2), runid=123 - seed, hansen_reference=True)
    options.update(changes)
    return options


def sphere(x):
    return float(np.sum(x * x))


@pytest.mark.parametrize("factory", [lambda **kw: cmaescpp.ACMA_C(3, **kw), cmaes.Cmaes])
def test_hansen_reference_trajectory(factory, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    state = factory(**reference_options())
    assert state.popsize == 7
    fixture = np.loadtxt(Path(__file__).resolve().parent / "data/hansen_cmaes_reference.txt")
    for generation in range(7):
        xs = state.ask()
        for row in fixture[fixture[:, 0] == generation]:
            np.testing.assert_allclose(xs[int(row[1])], row[2:], rtol=0, atol=2e-12)
        ys = (np.arange(7) >= 5).astype(float) if generation == 2 else (3 * np.arange(7) + 2 * generation) % 7
        assert state.tell(ys, xs) == 0
    assert state.result().nfev == 49
    assert list(tmp_path.iterdir()) == []


def test_reference_minimize_scalar_batch_and_worker_agree():
    options = dict(max_evaluations=35)
    scalar = cmaescpp.minimize(sphere, **reference_options(**options))
    batch = cmaescpp.minimize(lambda xs: np.asarray([sphere(row) for row in xs]),
                              vectorized=True, **reference_options(**options))
    threaded = cmaescpp.minimize(sphere, workers=2, **reference_options(**options))
    python = cmaes.minimize(sphere, **reference_options(**options))
    for other in (batch, threaded, python):
        assert other.success and other.nfev == scalar.nfev == 35
        assert other.fun == scalar.fun
        np.testing.assert_array_equal(other.x, scalar.x)


def test_reference_separate_states_and_whole_generations():
    def run(iteration_limit):
        return cmaes.minimize(sphere, max_iterations=iteration_limit, **reference_options())

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, [1, 2, 3, 2]))
    assert [r.nfev for r in results] == [7, 14, 21, 14]
    np.testing.assert_array_equal(results[1].x, results[3].x)


def test_reference_tell_validation_and_single_point_frontend():
    native = cmaescpp.ACMA_C(3, **reference_options())
    assert native.tell(np.ones(7)) == -1
    xs = native.ask()
    values = np.asarray([sphere(x) for x in xs])
    outside = xs.copy()
    outside[0, 0] = 4.0
    assert native.tell(values, outside) == -1
    assert native.tell(values) == 0

    front = cmaes.Cmaes(**reference_options())
    for _ in range(front.popsize):
        x = front.ask_one()
        front.tell_one(sphere(x), x)
    assert front.result().nfev == native.result().nfev == 7
    np.testing.assert_array_equal(front.result().x, native.result().x)


def test_active_remains_default_and_sequence_passes_reference_option():
    for factory in (cmaes.Cmaes, lambda **kw: cmaescpp.ACMA_C(3, **kw)):
        assert factory(bounds=BOX, x0=START).popsize == 31
    for chain in (optimizer.de_cma, optimizer.jso_cma, optimizer.de_cma_py):
        staged = chain(hansen_reference=True, max_evaluations=500)
        stage = staged.optimizers[-1]
        assert stage.hansen_reference and stage.popsize is None


def ellipsoid(x):
    return float(np.sum(1e6 ** (np.arange(x.size) / (x.size - 1)) * x * x))


def test_reference_seeded_runs_repeat():
    # c-cmaes skips a due eigendecomposition while these exceed 20% of the CPU
    # time; on a cheap objective that made equal seeds diverge. The engine
    # refreshes on the generation rule alone.
    box = Bounds(np.full(10, -5.0), np.full(10, 5.0))

    def run(workers):
        return cmaescpp.minimize(ellipsoid, box, np.full(10, 0.5), 0.3, max_evaluations=20000,
                                 rg=np.random.default_rng(5), workers=workers,
                                 hansen_reference=True)

    first = run(1)
    assert first.nit > 200
    for other in (run(1), run(2)):
        np.testing.assert_array_equal(other.x, first.x)
        assert (other.fun, other.nfev, other.nit, other.status) == (
            first.fun, first.nfev, first.nit, first.status)


@pytest.mark.parametrize("objective, x0, sigma, code", [
    (lambda x: float(np.sum(x)), 0.5, 1e-3, 3),                                    # TolUpX
    (lambda x: float(np.sum(1e14 ** (np.arange(5) / 4) * x * x)), 0.5, 0.3, 6),     # condition
    (lambda x: float(1e30 * np.sum((x - 1e6) ** 2)), 1e6 + 1, 0.3, 2),              # NoEffect
])
def test_reference_stop_codes_match_active_numbering(objective, x0, sigma, code):
    state = cmaescpp.ACMA_C(5, x0=np.full(5, x0), input_sigma=sigma,
                            rg=np.random.default_rng(11), hansen_reference=True)
    stop = 0
    while stop == 0:
        xs = state.ask()
        stop = state.tell(np.asarray([objective(x) for x in xs]))
    assert stop == code
