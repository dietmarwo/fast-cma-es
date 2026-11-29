# Copyright (c) Dietmar Wolz.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory.

"""Eigen based active CMA-ES exposed through nanobind."""

import os
import sys
import numpy as np
np.set_printoptions(legacy='1.25') 
from numpy.random import Generator, PCG64DXSM
from scipy.optimize import Bounds, OptimizeResult

from fcmaes._fcmaes_ext import ACMA as _ACMA
from fcmaes._fcmaes_ext import optimize_acma
from fcmaes.evaluator import _check_bounds, _get_bounds, parallel, libcmalib

from typing import Callable, Optional, Tuple, Union
from numpy.typing import ArrayLike

Objective = Callable[[ArrayLike], float]
NativeResult = Tuple[np.ndarray, float, int, int, int]
SigmaArg = Optional[Union[float, ArrayLike, Callable]]


def _as_optional_vector(values: Optional[ArrayLike]) -> np.ndarray:
    if values is None:
        return np.empty(0, dtype=np.float64)
    return np.ascontiguousarray(values, dtype=np.float64)


def _prepare_sigma(dim: int,
                   input_sigma: SigmaArg
                   ) -> np.ndarray:
    sigma = input_sigma
    if callable(sigma):
        sigma = sigma()
    if np.ndim(sigma) == 0:
        sigma = [sigma] * dim
    return np.ascontiguousarray(sigma, dtype=np.float64)


def _result_from_native(result: NativeResult) -> OptimizeResult:
    x, val, evals, iterations, stop = result
    return OptimizeResult(
        x=x,
        fun=val,
        nfev=evals,
        nit=iterations,
        status=stop,
        success=stop >= 0,
    )


def minimize(fun: Objective,
             bounds: Optional[Bounds] = None,
             x0: Optional[ArrayLike] = None,
             input_sigma: SigmaArg = 0.3,
             popsize: Optional[int] = None,
             max_evaluations: Optional[int] = None,
             accuracy: Optional[float] = 1.0,
             stop_fitness: Optional[float] = -np.inf,
             stop_hist: Optional[float] = -1,
             rg: Optional[Generator] = Generator(PCG64DXSM()),
             runid: Optional[int] = 0,
             workers: Optional[int] = 1,
             normalize: Optional[bool] = True,
             delayed_update: Optional[bool] = True,
             update_gap: Optional[int] = None,
             repair_z: bool = False,
             vectorized: bool = False,
             hansen_reference: bool = False) -> OptimizeResult:
    """Minimize a scalar objective with the native ACMA implementation.

    With ``hansen_reference=True`` use Hansen's reference strategy, smooth
    bounds, and complete generational updates. Omitted population and
    evaluation limits use the reference defaults. The default is active CMA-ES.

    With vectorized=True the callback accepts a two-dimensional candidate
    batch and returns one cost per row. Use workers=1 for this mode.

    ``repair_z`` (default ``False``): with ``False`` a sample that the bound
    repair moved onto the bounds enters the CMA-ES update with the ``z`` of
    the unrepaired sample, the update of fcmaes 2.1.0. ``True`` uses the
    ``z`` of its evaluated (repaired) point; try it when runs stop early far
    from the optimum (stop 3 or 5), when the optimum lies on or outside the
    bounds, or when samples keep being clipped. Affects bounded problems
    whose samples reach the bounds; the delayed-update path
    (``workers > 1`` with ``delayed_update=True``) derives ``z`` from the
    evaluated points either way.
    """

    lower, upper, guess = _check_bounds(bounds, x0, rg)
    dim = guess.size
    popsize = (0 if hansen_reference else 31) if popsize is None else popsize
    max_evaluations = (0 if hansen_reference else 100000) if max_evaluations is None else max_evaluations
    accuracy = 1.0 if accuracy is None else accuracy
    stop_fitness = -np.inf if stop_fitness is None else stop_fitness
    stop_hist = -1 if stop_hist is None else stop_hist
    workers = 0 if workers is None else workers
    normalize = True if normalize is None else normalize
    delayed_update = True if delayed_update is None else delayed_update
    update_gap = -1 if update_gap is None else update_gap
    runid = 0 if runid is None else runid
    rg = Generator(PCG64DXSM()) if rg is None else rg
    mu = 0 if hansen_reference else int(popsize / 2)

    if vectorized and workers > 1:
        raise ValueError("vectorized CMA-ES expects workers=1")
    batch_fun = fun if vectorized else None
    try:
        if workers > 1 and not delayed_update:
            batch_fun = parallel(fun, workers)
        result = optimize_acma(
            fun,
            batch_fun,
            np.ascontiguousarray(guess, dtype=np.float64),
            _as_optional_vector(lower),
            _as_optional_vector(upper),
            _prepare_sigma(dim, input_sigma),
            seed=int(rg.uniform(0, 2**32 - 1)),
            runid=runid,
            max_evaluations=max_evaluations,
            stop_fitness=stop_fitness,
            stop_hist=stop_hist,
            mu=mu,
            popsize=popsize,
            accuracy=accuracy,
            normalize=normalize,
            delayed_update=delayed_update,
            update_gap=update_gap,
            workers=workers,
            repair_z=bool(repair_z),
            hansen_reference=bool(hansen_reference),
        )
        return _result_from_native(result)
    except Exception:
        return OptimizeResult(
            x=None,
            fun=sys.float_info.max,
            nfev=0,
            nit=0,
            status=-1,
            success=False,
        )
    finally:
        if batch_fun is not None and not vectorized:
            batch_fun.stop()


class ACMA_C:
    """Ask/tell interface of the native CMA-ES implementation.

    ``hansen_reference=True`` selects the same strategy as in ``minimize``.

    ``repair_z`` (default ``False``): with ``False`` a sample of ``ask()``
    that the bound repair moved onto the bounds enters the update of
    ``tell(ys)`` with the ``z`` of the unrepaired sample, the update of
    fcmaes 2.1.0. ``True`` uses the ``z`` of its repaired point, see
    ``minimize``. ``tell(ys, xs)`` derives ``z`` from ``xs`` either way.
    """

    def __init__(self,
                 dim: int,
                 bounds: Optional[Bounds] = None,
                 x0: Optional[ArrayLike] = None,
                 input_sigma: SigmaArg = 0.3,
                 popsize: Optional[int] = None,
                 max_evaluations: Optional[int] = None,
                 accuracy: Optional[float] = 1.0,
                 stop_fitness: Optional[float] = -np.inf,
                 stop_hist: Optional[float] = -1,
                 rg: Optional[Generator] = Generator(PCG64DXSM()),
                 runid: Optional[int] = 0,
                 normalize: Optional[bool] = True,
                 delayed_update: Optional[bool] = True,
                 update_gap: Optional[int] = None,
                 repair_z: bool = False,
                 hansen_reference: bool = False) -> None:
        lower, upper, guess = _get_bounds(dim, bounds, x0, rg)
        popsize = (0 if hansen_reference else 31) if popsize is None else popsize
        max_evaluations = (0 if hansen_reference else 100000) if max_evaluations is None else max_evaluations
        accuracy = 1.0 if accuracy is None else accuracy
        stop_fitness = -np.inf if stop_fitness is None else stop_fitness
        stop_hist = -1 if stop_hist is None else stop_hist
        normalize = True if normalize is None else normalize
        delayed_update = True if delayed_update is None else delayed_update
        update_gap = -1 if update_gap is None else update_gap
        runid = 0 if runid is None else runid
        rg = Generator(PCG64DXSM()) if rg is None else rg
        mu = 0 if hansen_reference else int(popsize / 2)

        self._native = _ACMA(
            np.ascontiguousarray(guess, dtype=np.float64),
            _as_optional_vector(lower),
            _as_optional_vector(upper),
            _prepare_sigma(dim, input_sigma),
            max_evaluations=max_evaluations,
            stop_fitness=stop_fitness,
            stop_hist=stop_hist,
            mu=mu,
            popsize=popsize,
            accuracy=accuracy,
            seed=int(rg.uniform(0, 2**32 - 1)),
            runid=runid,
            normalize=normalize,
            delayed_update=delayed_update,
            update_gap=update_gap,
            repair_z=bool(repair_z),
            hansen_reference=bool(hansen_reference),
        )
        self.popsize = self._native.popsize
        self.dim = self._native.dim

    def ask(self) -> Optional[np.ndarray]:
        try:
            return self._native.ask()
        except Exception:
            return None

    def tell(self, ys: np.ndarray, xs: Optional[np.ndarray] = None) -> int:
        if xs is not None:
            return self.tell_x_(ys, xs)
        try:
            return self._native.tell(np.ascontiguousarray(ys, dtype=np.float64))
        except Exception:
            return -1

    def tell_x_(self, ys: np.ndarray, xs: np.ndarray) -> int:
        try:
            return self._native.tell_x(
                np.ascontiguousarray(ys, dtype=np.float64),
                np.ascontiguousarray(xs, dtype=np.float64),
            )
        except Exception:
            return -1

    def population(self) -> Optional[np.ndarray]:
        try:
            return self._native.population()
        except Exception:
            return None

    def result(self) -> OptimizeResult:
        try:
            return _result_from_native(self._native.result())
        except Exception:
            return OptimizeResult(
                x=None,
                fun=sys.float_info.max,
                nfev=0,
                nit=0,
                status=-1,
                success=False,
            )
