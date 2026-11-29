"""Optimize the public IEA Wind Task 37 Case 4 layout with CMA-ES."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds

DIM = 162
SIGMA = 0.025
SPACING = 396.0
HERE = Path(__file__).resolve().parent
POINTER = ctypes.POINTER(ctypes.c_double)
DEFAULT_BACKEND = "cpp"


def build_scorer(directory: Path) -> Path:
    """Build the standalone case evaluator once before starting retries."""
    macos = sys.platform == "darwin"
    library = directory / ("case4.dylib" if macos else "case4.so")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
        "-dynamiclib" if macos else "-shared", str(HERE / "case4.cpp"),
        str(HERE / "wake.cpp"), "-o", str(library),
    ], check=True)
    return library


def pointer(x):
    return x.ctypes.data_as(POINTER)


class Case4:
    """Score normalized candidates and certify the final physical layout."""

    def __init__(self, library):
        self.lib = ctypes.CDLL(str(library))
        self.lib.wind_farm_start.argtypes = [POINTER]
        self.lib.wind_farm_start.restype = None
        self.lib.wind_farm_score.argtypes = [POINTER]
        self.lib.wind_farm_score.restype = ctypes.c_double
        self.lib.wind_farm_validate.argtypes = [POINTER, POINTER, POINTER, POINTER]
        self.lib.wind_farm_validate.restype = ctypes.c_double

    def start(self):
        x = np.empty(DIM)
        self.lib.wind_farm_start(pointer(x))
        return x

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (DIM,) or not np.all(np.isfinite(x)):
            raise ValueError(f"expected {DIM} finite layout coordinates")
        return self.lib.wind_farm_score(pointer(x))

    def validate(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (DIM,) or not np.all(np.isfinite(x)):
            raise ValueError(f"expected {DIM} finite layout coordinates")
        coordinates = np.empty(DIM)
        spacing, outside = ctypes.c_double(), ctypes.c_double()
        score = self.lib.wind_farm_validate(
            pointer(x), pointer(coordinates), ctypes.byref(spacing), ctypes.byref(outside)
        )
        if spacing.value < SPACING - 1e-7 or outside.value > 1e-7:
            raise ValueError("winner violates lease bounds or turbine spacing")
        return {
            "full_aep_gwh": score, "min_spacing_m": spacing.value, "max_outside_m": outside.value,
            "layout_m": coordinates.reshape(-1, 2).tolist(),
        }


def optimizer(backend, reference, seed, cap, guess):
    rg = np.random.default_rng(seed)
    low, high = np.full(DIM, -1.0), np.full(DIM, 1.0)
    if backend == "rust":
        from fcmaes_rust import ACMA

        return ACMA(
            guess, low, high, np.full(DIM, SIGMA), max_evaluations=cap,
            seed=int(rg.uniform(0, 2**32 - 1)), hansen_reference=reference,
        )
    options = dict(
        bounds=Bounds(low, high), x0=guess, input_sigma=SIGMA,
        max_evaluations=cap, rg=rg, hansen_reference=reference,
    )
    if backend == "cpp":
        from fcmaes.cmaescpp import ACMA_C

        return ACMA_C(DIM, **options)
    if backend == "python":
        from fcmaes.cmaes import Cmaes

        return Cmaes(randn=lambda *shape: rg.standard_normal(shape), **options)
    raise ValueError(f"unknown CMA-ES backend {backend}")


def run_retry(farm, guess, baseline, backend, reference, seed, cap):
    # The common feasible start is an uncharged incumbent.
    begin = perf_counter()
    state = optimizer(backend, reference, seed, cap, guess)
    evaluations = 0
    objective_seconds = 0.0
    best_x, best_y = guess.copy(), baseline
    stop = 0
    while evaluations + state.popsize <= cap:
        population = state.ask()
        if population is None:
            raise RuntimeError("CMA-ES ask failed")
        started = perf_counter()
        scores = np.asarray([farm(x) for x in population])
        objective_seconds += perf_counter() - started
        index = int(np.argmin(scores))
        if scores[index] < best_y:
            best_x, best_y = population[index].copy(), float(scores[index])
        stop = state.tell(scores)
        if stop < 0:
            raise RuntimeError("CMA-ES tell failed")
        evaluations += len(scores)
        if stop:
            break
    elapsed = perf_counter() - begin
    return {
        "seed": seed, "x": best_x.tolist(), "aep_gwh": -best_y, "evaluations": evaluations,
        "population": state.popsize, "stop": stop, "solve_s": elapsed,
        "objective_s": objective_seconds,
    }


def retry(library, backend, reference, seed, cap):
    farm = Case4(library)
    guess = farm.start()
    return run_retry(farm, guess, farm(guess), backend, reference, seed, cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("rust", "cpp", "python"), default=DEFAULT_BACKEND)
    parser.add_argument("--hansen-reference", action="store_true")
    parser.add_argument("--budget", type=int, default=4960, help="Maximum evaluations per retry")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--library", type=Path, help="Use a previously compiled case evaluator")
    args = parser.parse_args()
    if args.budget < 31 or args.retries < 1 or args.workers < 1:
        parser.error("budget must be at least 31 and retries and workers must be positive")

    seeds = np.random.SeedSequence(args.seed).generate_state(args.retries, dtype=np.uint64)
    with TemporaryDirectory(prefix="iea37-") as temp:
        library = args.library.resolve() if args.library else build_scorer(Path(temp))
        farm = Case4(library)
        baseline = -farm(farm.start())
        if args.workers == 1:
            runs = [retry(library, args.backend, args.hansen_reference, int(seed), args.budget) for seed in seeds]
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, args.retries)) as pool:
                futures = [pool.submit(retry, library, args.backend, args.hansen_reference, int(seed), args.budget)
                           for seed in seeds]
                runs = [future.result() for future in futures]
        winner = max(runs, key=lambda run: run["aep_gwh"])
        validation = farm.validate(winner["x"])
        if abs(validation["full_aep_gwh"] - winner["aep_gwh"]) > 1e-8:
            raise RuntimeError("optimized and full wake calculations disagree")
        print(json.dumps({
            "backend": args.backend, "hansen_reference": args.hansen_reference,
            "baseline_aep_gwh": baseline, "requested_budget_per_retry": args.budget,
            "total_evaluations": sum(run["evaluations"] for run in runs),
            "winner": winner, "validation": validation,
        }, indent=2))


if __name__ == "__main__":
    main()
