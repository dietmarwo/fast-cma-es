# Copyright (c) Dietmar Wolz.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory.

""" Numpy based implementation of active CMA-ES.
    Derived from http://cma.gforge.inria.fr/cmaes.m which follows
    https://www.researchgate.net/publication/227050324_The_CMA_Evolution_Strategy_A_Comparing_Review
"""

import sys
import os
import math
import numpy as np
np.set_printoptions(legacy='1.25') 
from time import time
import ctypes as ct
import multiprocessing as mp
from scipy import linalg
from scipy.optimize import OptimizeResult, Bounds
from numpy.random import PCG64DXSM, Generator
from fcmaes.evaluator import Evaluator, parallel, serial, _check_bounds, _fitness, is_debug_active

from loguru import logger
from typing import Any, Callable, Optional, Tuple, Union
from numpy.typing import ArrayLike

Objective = Callable[[ArrayLike], float]
BatchObjective = Callable[[ArrayLike], ArrayLike]
TerminateFn = Callable[[int, int, float], bool]
NativeResult = Tuple[Any, float, int, int, int]
SigmaArg = Optional[Union[float, ArrayLike, Callable]]
RandnFn = Callable[..., np.ndarray]

def minimize(fun: Objective,
             bounds: Optional[Bounds] = None, 
             x0: Optional[ArrayLike] = None,
             input_sigma: SigmaArg = 0.3,
             popsize: Optional[int] = None,
             max_evaluations: Optional[int] = None,
             max_iterations: Optional[int] = None,
             workers: Optional[int]  = 1,
             accuracy: Optional[float] = 1.0,
             stop_fitness: Optional[float] = -np.inf,
             is_terminate: Optional[TerminateFn]  = None,
             rg: Optional[Generator] = Generator(PCG64DXSM()),
             runid: Optional[int] = 0,
             normalize: Optional[bool] = True,
             update_gap: Optional[int] = None,
             serial_fun: bool = True,
             repair_z: bool = False,
             hansen_reference: bool = False) -> OptimizeResult:
    """Minimization of a scalar function of one or more variables using CMA-ES.
     
    Parameters
    ----------
    fun : callable
        The objective function to be minimized.
            ``fun(x) -> float``
        where ``x`` is an 1-D array with shape (n,)
    bounds : sequence or `Bounds`, optional
        Bounds on variables. There are two ways to specify the bounds:
            1. Instance of the `scipy.Bounds` class.
            2. Sequence of ``(min, max)`` pairs for each element in `x`. None
               is used to specify no bound.
    x0 : ndarray, shape (n,)
        Initial guess. Array of real elements of size (n,),
        where 'n' is the number of independent variables.  
    input_sigma : ndarray, shape (n,) or scalar
        Initial step size for each dimension.
    popsize = int, optional
        CMA-ES population size.
    max_evaluations : int, optional
        Forced termination after ``max_evaluations`` function evaluations.
    max_iterations : int, optional
        Forced termination after ``max_iterations`` iterations.
    workers : int or None, optional
        If workers > 1, function evaluation is performed in parallel for the whole population. 
        Useful for costly objective functions but is deactivated for parallel retry.      
    accuracy : float, optional
        values > 1.0 reduce the accuracy.
    stop_fitness : float, optional 
         Limit for fitness value. If reached minimize terminates.
    is_terminate : callable, optional
        Callback to be used if the caller of minimize wants to 
        decide when to terminate. 
    rg = numpy.random.Generator, optional
        Random generator for creating random guesses.
    runid : int, optional
        id used by the is_terminate callback to identify the CMA-ES run. 
    normalize : boolean, optional
        pheno -> if true geno transformation maps arguments to interval [-1,1] 
    update_gap : int, optional
        number of iterations without distribution update
    serial_fun : boolean, optional
        if true and workers <= 1, ``fun`` is wrapped to be called serially.
    hansen_reference : boolean, optional
        Use the shared native Hansen reference engine. The default is False.
    repair_z : boolean, optional
        Default ``False``. Accepted for a signature uniform with
        ``cmaescpp.minimize``; it does
        not change what this function computes. Its loop calls
        ``tell(ys, xs)``, which always derives ``z`` from the evaluated
        (repaired) points, and the ``workers > 1`` loop uses ``tell_one``,
        which does the same. Only ``Cmaes.ask()`` followed by ``tell(ys)``
        is affected, see ``Cmaes``.
   
    Returns
    -------
    res : scipy.OptimizeResult
        The optimization result is represented as an ``OptimizeResult`` object.
        Important attributes are: ``x`` the solution array, 
        ``fun`` the best function value, ``nfev`` the number of function evaluations,
        ``nit`` the number of CMA-ES iterations, ``status`` the stopping critera and
        ``success`` a Boolean flag indicating if the optimizer exited successfully. """
  
    if hansen_reference and max_iterations is None and is_terminate is None:
        from fcmaes import cmaescpp
        return cmaescpp.minimize(
            fun, bounds, x0, input_sigma, popsize, max_evaluations,
            accuracy=accuracy, stop_fitness=stop_fitness, rg=rg, runid=runid,
            workers=workers, normalize=normalize, update_gap=update_gap,
            vectorized=not serial_fun and (workers is None or workers <= 1),
            hansen_reference=True,
        )
    if serial_fun and (workers is None or workers <= 1):
        fun = serial(fun)        
    cmaes = Cmaes(bounds, x0, 
                      input_sigma, popsize, 
                      max_evaluations, max_iterations, 
                      accuracy, stop_fitness, 
                      is_terminate, rg, np.random.randn, runid, normalize, 
                      update_gap, fun, repair_z=repair_z, hansen_reference=hansen_reference)
    if workers and workers > 1:
        x, val, evals, iterations, stop = cmaes.do_optimize_delayed_update(fun, workers=workers)
    else:      
        x, val, evals, iterations, stop = cmaes.doOptimize()
    return OptimizeResult(x=x, fun=val, nfev=evals, nit=iterations, status=stop, 
                          success=True)


class Cmaes(object):
    """Implements the cma-es ask/tell interactive interface.

    ``repair_z`` (default ``False``): with ``False`` a sample of ``ask()``
    that the bound repair moved onto the bounds enters the update of
    ``tell(ys)`` with the ``z`` of the unrepaired sample, the update of
    fcmaes 2.1.0. ``True`` uses the ``z`` of its repaired (evaluated) point;
    try it when runs stop early far from the optimum, when the optimum lies
    on or outside the bounds, or when samples keep being clipped.
    ``tell(ys, xs)`` and ``tell_one`` derive ``z`` from the supplied points
    either way.

    ``hansen_reference=True`` selects the shared native reference engine.
    This strategy completes whole generations, including with parallel evaluation.
    """
    
    def __init__(self, bounds: Optional[Bounds] = None,
                        x0: Optional[ArrayLike] = None,
                        input_sigma: SigmaArg = 0.3,
                        popsize: Optional[int] = None,
                        max_evaluations: Optional[int] = None,
                        max_iterations: Optional[int] = None,
                        accuracy: Optional[int] = 1.0,
                        stop_fitness: Optional[float] = -np.inf,
                        is_terminate: Optional[TerminateFn] = None,
                        rg: Optional[Generator] = Generator(PCG64DXSM()), # used if x0 is undefined
                        randn: Optional[RandnFn] = np.random.randn, # used for random offspring
                        runid: Optional[int] = 0,
                        normalize: Optional[bool] = True,
                        update_gap: Optional[int] = None,
                        fun: Optional[BatchObjective] = None,
                        repair_z: bool = False,
                        hansen_reference: bool = False
                        ) -> None:
                        
        self._reference = None
        if hansen_reference:
            from fcmaes.cmaescpp import ACMA_C

            if rg is None:
                rg = Generator(PCG64DXSM())
            _, _, guess = _check_bounds(bounds, x0, rg)
            self.dim = guess.size
            self._reference = ACMA_C(
                self.dim, bounds=bounds, x0=guess, input_sigma=input_sigma,
                popsize=popsize, max_evaluations=max_evaluations, accuracy=accuracy,
                stop_fitness=stop_fitness, rg=rg, runid=runid, normalize=normalize,
                update_gap=update_gap, hansen_reference=True,
            )
            self.popsize = self._reference.popsize
            horizon = 900 * (self.dim + 3) ** 2
            self.max_evaluations = max_evaluations or horizon
            self.max_iterations = max_iterations if max_iterations is not None else math.ceil(horizon / self.popsize)
            self.runid = runid
            self.is_terminate = is_terminate
            self._reference_fun = fun
            self._single_samples = None
            self._n_asked = 0
            self._single_scores = []
            self._single_points = []
            self.iterations = 0
            self.stop = 0
            self.best_x = None
            self.best_value = sys.float_info.max
            return
        popsize = 31 if popsize is None else popsize
        max_evaluations = 100000 if max_evaluations is None else max_evaluations
        max_iterations = 100000 if max_iterations is None else max_iterations
    # runid used in is_terminate callback to identify a specific run at different iteration
        self.runid = runid
    # REPAIR-Z: option repair_z (default False, the update of 2.1.0). True
    # recomputes the z of samples repaired onto the bounds in tell(ys), see
    # _repair_arz.
        self.repair_z = repair_z
    # bounds and guess
        lower, upper, guess = _check_bounds(bounds, x0, rg)   
        self.fitfun = _fitness(fun, lower, upper, normalize)
    # initial guess for the arguments of the fitness function
        self.guess = self.fitfun.encode(guess)
    # random generators    
        self.rg = rg # used if x0 is undefined
        self.randn = randn # used for random offspring 
    # accuracy = 1.0 is default, > 1.0 reduces accuracy
        self.accuracy = accuracy
    # callback to check if to terminate
        self.is_terminate = is_terminate
    # Number of objective variables/problem dimension
        self.dim = guess.size
    #     Population size, offspring number. The primary strategy parameter to play
    #     with, which can be increased from its default value. Increasing the
    #     population size improves global search properties in exchange to speed.
    #     Speed decreases, as a rule, at most linearly with increasing population
    #     size. It is advisable to begin with the default small population size.
        if popsize:
            self.popsize = popsize #population size
        else:
            self.popsize = 4 + int(3. * math.log(self.dim))
    #     Individual sigma values - initial search volume. input_sigma determines
    #     the initial coordinate wise standard deviations for the search. Setting
    #     SIGMA one third of the initial search region is appropriate.   
        if callable(input_sigma):
            input_sigma=input_sigma()
        if isinstance(input_sigma, list):
            self.insigma = np.asarray(input_sigma)
        elif np.isscalar(input_sigma):
            self.insigma = np.full(self.dim, input_sigma)    
        else:
            self.insigma = input_sigma
    # Overall standard deviation - search volume.
        self.sigma = max(self.insigma)
    # termination criteria
    # Maximal number of iterations allowed.
        self.max_evaluations = max_evaluations
        self.max_iterations = max_iterations
    # Limit for fitness value.
        self.stop_fitness = stop_fitness
    # Stop if x-changes larger stopTolUpX.
        self.stopTolUpX = 1e3 * self.sigma
    # Stop if x-change smaller stopTolX.
        self.stopTolX = 1e-11 * self.sigma * accuracy
    # Stop if fun-changes smaller stopTolFun.
        self.stopTolFun = 1e-12 * accuracy
    # Stop if back fun-changes smaller stopTolHistFun.
        self.stopTolHistFun = 1e-13 * accuracy
    # selection strategy parameters
    # Number of parents/points for recombination.
        self.mu = int(self.popsize/2)
    # timing / global best value    
        if is_debug_active():
            self.best_y = mp.RawValue(ct.c_double, np.inf)
            self.n_evals = mp.RawValue(ct.c_long, 0)
            self.time_0 = time()
            
    # Array for weighted recombination.    
        self.weights = (np.log(np.arange(1, self.mu+1, 1)) * -1) + math.log(self.mu + 0.5)
        sumw = np.sum(self.weights)
        sumwq = np.einsum('i,i->', self.weights, self.weights)
        self.weights *= 1./sumw        
    # Variance-effectiveness of sum w_i x_i.
        self.mueff = sumw * sumw / sumwq 

    # dynamic strategy parameters and constants
    # Cumulation constant.
        self.cc = (4. + self.mueff / self.dim) / (self.dim + 4. + 2. * self.mueff / self.dim)
    # Cumulation constant for step-size.
        self.cs = (self.mueff + 2.) / (self.dim + self.mueff + 3.)
    # Damping for step-size.    
        self.damps = (1. + 2. * max(0., math.sqrt((self.mueff - 1.) / (self.dim + 1.)) - 1.)) * \
            max(0.3, 1. - self.dim / (1e-6 + min(self.max_iterations, self.max_evaluations/self.popsize))) + self.cs
    # Learning rate for rank-one update.
        self.ccov1 = 2. / ((self.dim + 1.3) * (self.dim + 1.3) + self.mueff)
    # Learning rate for rank-mu update'
        self.ccovmu = min(1. - self.ccov1, 2. * (self.mueff - 2. + 1. / self.mueff) \
                / ((self.dim + 2.) * (self.dim + 2.) + self.mueff))
    # Expectation of ||N(0,I)|| == norm(randn(N,1)).
        self.chiN = math.sqrt(self.dim) * (1. - 1. / (4. * self.dim) + 1 / (21. * self.dim * self.dim))
        self.ccov1Sep = min(1., self.ccov1 * (self.dim + 1.5) / 3.)
        self.ccovmuSep = min(1. - self.ccov1, self.ccovmu * (self.dim + 1.5) / 3.)        
    # lazy covariance update gap
        self.lazy_update_gap = 1. / (self.ccov1 + self.ccovmu + 1e-23) / self.dim / 10 \
                                    if update_gap is None else update_gap

    # CMA internal values - updated each generation
    # Objective variables.
        self.xmean = self.guess
    # Evolution path.
        self.pc = np.zeros(self.dim)
    # Evolution path for sigma.
        self.ps = np.zeros(self.dim)
    # Norm of ps, stored for efficiency.
        self.normps = math.sqrt(self.ps @ self.ps)
    # Coordinate system.
        self.B = np.eye(self.dim)        
    # Diagonal of sqrt(D), stored for efficiency.
        self.diagD = self.insigma / self.sigma
        self.diagC = self.diagD * self.diagD
    # B*D, stored for efficiency.
        self.BD = self.B * self.diagD
    # Covariance matrix.
        self.C = self.B @ (np.diag(np.ones(self.dim)) @ self.B)
    # Number of iterations already performed.
        self.iterations = 0
    # Size of history queue of best values.
        self.historySize = 10 + int(3. * 10. * self.dim / self.popsize)
        
        self.iterations = 0
        self.last_update = 0
        self.stop = 0
        self.best_value = sys.float_info.max
        self.best_x = None    
        # History queue of best values.
        self.fitness_history = np.full(self.historySize, sys.float_info.max)
        self.fitness_history[0] = self.best_value    
        self.arz = None
        self.repaired = None
        self.fitness = None

    def ask(self) -> np.ndarray:
        """ask for popsize new argument vectors.
            
        Returns
        -------
        xs : popsize sized list of dim sized argument lists."""

        if self._reference is not None:
            self._single_samples = None
            self._n_asked = 0
            self._single_scores.clear()
            self._single_points.clear()
            return self._reference.ask()
        self.newArgs()
        return np.array([self.fitfun.decode(x) for x in self.arx])
 
    def tell(self, 
             ys: np.ndarray, 
             xs: Optional[np.ndarray] = None) -> int:      
        """tell function values for the argument lists retrieved by ask().
    
        Parameters
        ----------
        ys : popsize sized list of function values
        xs : popsize sized list of dim sized argument lists, optional
            use only if you want to submit values for arguments not from ask()
            Needs either to be defined, or ask needs to be called before. 
 
        Returns
        -------
        stop : int termination criteria, if != 0 loop should stop."""

        if self._reference is not None:
            self.stop = self._reference.tell(ys, xs)
            result = self._reference.result()
            self.iterations, self.best_x, self.best_value = result.nit, result.x, result.fun
            if self.stop == 0 and self.is_terminate is not None and self.is_terminate(
                self.runid, self.iterations, self.best_value
            ):
                self.stop = 7
            self._single_samples = None
            self._n_asked = 0
            self._single_scores.clear()
            self._single_points.clear()
            return self.stop
        if xs is None:
            if self.arz is None:
                raise ValueError('either call ask before or define xs')
            # REPAIR-Z: the one call that enables the repaired-sample update,
            # guarded by the option repair_z (default False). With
            # repair_z=False the update is that of 2.1.0 and earlier (z of
            # the unrepaired samples).
            if self.repair_z:
                self._repair_arz()
        else:
            self.arx = np.array([self.fitfun.encode(x) for x in xs])
            try:
                self.arz = (linalg.inv(self.BD) @ \
                            ((self.arx - self.xmean).transpose() / self.sigma)).transpose()   
            except Exception:
                if self.arz is None: 
                    self.arz = self.randn(self.popsize, self.dim)
        self.fitness = np.asarray(ys)
        self.iterations += 1
        self.updateCMA()
        self.arz = None
        return self.stop
    
    def population(self) -> np.ndarray:
        if self._reference is not None:
            return self._reference.population()
        return self.fitfun.decode(self.arx)

    def result(self) -> OptimizeResult:
        if self._reference is not None:
            result = self._reference.result()
            result.status = self.stop
            return result
        return OptimizeResult(x=self.best_x, fun=self.best_value, 
                              nfev=self.fitfun.evaluation_counter, 
                              nit=self.iterations, status=self.stop, success=True)
        
    def ask_one(self) -> np.ndarray:
        """ask for one new argument vector.
        
        Returns
        -------
        x : dim sized argument ."""
        if self._reference is not None:
            if self._single_samples is None:
                self._single_samples = self._reference.ask()
            if self._n_asked == self.popsize:
                raise ValueError("tell the current Hansen reference generation before asking again")
            point = self._single_samples[self._n_asked].copy()
            self._n_asked += 1
            return point
        arz = self.randn(self.dim) 
        delta = (self.BD @ arz.transpose()) * self.sigma
        arx = self.fitfun.closestFeasible(self.xmean + delta.transpose())  
        return self.fitfun.decode(arx)

    def tell_one(self,
                 y: float, 
                 x: np.ndarray) -> int:
        """tell function value for a argument list retrieved by ask_one().
    
        Parameters
        ----------
        y : function value
        x : dim sized argument list
 
        Returns
        -------
        stop : int termination criteria, if != 0 loop should stop."""

        if self._reference is not None:
            self._single_scores.append(y)
            self._single_points.append(np.asarray(x).copy())
            if len(self._single_scores) == self.popsize:
                return self.tell(self._single_scores, self._single_points)
            return self.stop
        if self.fitness is None or not type(self.fitness) is list:
            self.arx = []
            self.fitness = []
        self.fitness.append(y)
        self.arx.append(x)
        if len(self.fitness) >= self.popsize:
            self.fitness = np.asarray(self.fitness)
            self.arx = np.array([self.fitfun.encode(x) for x in self.arx])
            try:
                self.arz = (linalg.inv(self.BD) @ \
                            ((self.arx - self.xmean).transpose() / self.sigma)).transpose()   
            except Exception:
                if self.arz is None: 
                    self.arz = self.randn(self.popsize, self.dim)
            self.iterations += 1
            self.updateCMA()
            self.arz = None
            self.arx = []
            self.fitness = []
        
        if is_debug_active():
            self.n_evals.value += 1
            if y < self.best_y.value or self.n_evals.value % 1000 == 999:           
                if y < self.best_y.value: self.best_y.value = y
                t = time() - self.time_0
                c = self.n_evals.value
                message = '"c/t={0:.2f} c={1:d} t={2:.2f} y={3:.5f} yb={4:.5f} x={5!s}'.format(
                    c/t, c, t, y, self.best_y.value, x)
                logger.debug(message)
        return self.stop                
           
    def newArgs(self) -> None:
        # generate random offspring
        self.arz = self.randn(self.popsize, self.dim)    
        delta = (self.BD @ self.arz.transpose()) * self.sigma
        x = self.xmean + delta.transpose()
        self.arx = self.fitfun.closestFeasible(x)
        # rows moved into the bounds, see _repair_arz
        self.repaired = np.any(self.arx != x, axis=1)

    def _repair_arz(self) -> None:
        # REPAIR-Z: changes results on every problem whose samples reach the
        # bounds. One call site, in tell(), active only with repair_z=True
        # (the default is False); see CHANGELOG.md.
        # Samples moved into the bounds by newArgs are told at their repaired
        # point, so their z is recomputed as D^-1 B^T (x - xmean) / sigma.
        # Otherwise the mean follows the repaired points while the evolution
        # paths and the rank-mu / active update follow the unrepaired samples;
        # on problems whose samples keep hitting the bounds the step size then
        # grows until the run stops (stopTolUpX). Other rows keep their z.
        if self.repaired is None or not self.repaired.any():
            return
        k = self.repaired
        y = (self.arx[k] - self.xmean) / self.sigma
        self.arz[k] = (y @ self.B) / self.diagD
        self.repaired = None
    
    def do_optimize_delayed_update(self,
                                   fun: Objective,
                                   max_evals: Optional[int] = None,
                                   workers: int = mp.cpu_count()) -> NativeResult:
        if self._reference is not None:
            batch = parallel(fun, workers)
            try:
                return self._run_reference(batch, self.max_evaluations if max_evals is None else max_evals)
            finally:
                batch.stop()
        if not max_evals is None: 
            self.max_evaluations =  max_evals
        evaluator = Evaluator(fun)
        evaluator.start(workers)
        evals_x = {}
        self.evals = 0;
        for _ in range(workers): # fill queue
            x = self.ask_one()
            evaluator.pipe[0].send((self.evals, x))
            evals_x[self.evals] = x # store x
            self.evals += 1
            
        while True: # read from pipe, tell es and create new x
            evals, y = evaluator.pipe[0].recv()
            
            x = evals_x[evals] # retrieve evaluated x
            del evals_x[evals]
            stop = self.tell_one(y, x) # tell evaluated x
            if stop != 0 or self.evals >= self.max_evaluations:
                break # shutdown worker if stop criteria met
            
            x = self.ask_one() # create new x
            evaluator.pipe[0].send((self.evals, x))       
            evals_x[self.evals] = x  # store x
            self.evals += 1            
        evaluator.stop()
        return self.best_x, self.best_value, evals, self.iterations, self.stop 
         
    def _run_reference(self, batch_fun: BatchObjective, max_evals: int) -> NativeResult:
        result = self.result()
        while self.stop == 0 and result.nfev < max_evals and self.iterations < self.max_iterations:
            xs = self.ask()
            self.tell(batch_fun(xs))
            result = self.result()
        return result.x, result.fun, result.nfev, result.nit, result.status

    def doOptimize(self) -> NativeResult:
        if self._reference is not None:
            return self._run_reference(self._reference_fun, self.max_evaluations)
        # -------------------- Generation Loop --------------------------------
        while True:
            if self.iterations > self.max_iterations:
                break
            self.iterations += 1
            if self.fitfun.evaluation_counter > self.max_evaluations:
                break
            xs = self.ask()
            ys = self.fitfun.values(xs)
            self.tell(ys, xs)
            if self.stop != 0:
                break
        return self.best_x, self.best_value, self.fitfun.evaluation_counter, self.iterations, self.stop 
        
    def updateCMA(self) -> Optional[int]:
        # Stop for Nan / infinite fitness values 
        if np.isfinite(self.fitness).sum() < self.popsize:
            return -1
        # Sort by fitness and compute weighted mean into xmean
        arindex = self.fitness.argsort()        
        best_fitness = self.fitness[arindex[0]]
        worstFitness = self.fitness[arindex[-1]]                        
        if self.best_value > best_fitness:
            self.best_value = best_fitness
            self.best_x = self.fitfun.decode(self.arx[arindex[0]])    
            if best_fitness < self.stop_fitness:
                self.stop = 1
                return 

        # Calculate new xmean, this is selection and recombination
        xold = self.xmean # for speed up of Eq. (2) and (3)
        bestIndex = arindex[:self.mu] 
        bestArx = self.arx[bestIndex]
        self.xmean = np.transpose(bestArx) @ self.weights
        bestArz = self.arz[bestIndex]
        zmean = np.transpose(bestArz) @ self.weights
        hsig = self.updateEvolutionPaths(zmean, xold)            
        # Adapt step size sigma - Eq. (5)
        self.sigma_old = self.sigma
        self.sigma *= math.exp(min(1.0, (self.normps / self.chiN - 1.) * self.cs / self.damps))            
        
        if self.iterations >= self.last_update + self.lazy_update_gap:
            self.last_update = self.iterations
            negccov = self.updateCovariance(hsig, bestArx, self.arz, arindex, xold)
            self.updateBD(negccov)                        
            # handle termination criteria
            sqrtDiagC = np.sqrt(np.abs(self.diagC))
            pcCol = self.pc
            for i in range(self.dim):
                if self.sigma * max(abs(pcCol[i]), sqrtDiagC[i]) > self.stopTolX:
                    break
                if i == self.dim - 1:
                    self.stop = 2
            if self.stop != 0:
                return            
            for i in range(self.dim):
                if self.sigma * sqrtDiagC[i] > self.stopTolUpX:
                    self.stop = 3
                    break
            if self.stop != 0:
                return 
        history_best = min(self.fitness_history)
        history_worst = max(self.fitness_history)
        if self.iterations > 2 and max(history_worst, worstFitness) - min(history_best, best_fitness) < self.stopTolFun:
            self.stop = 4
            return 
        if self.iterations > self.fitness_history.size and history_worst - history_best < self.stopTolHistFun:
            self.stop = 5
            return 
        # condition number of the covariance matrix exceeds 1e14
        if min(self.diagD) != 0 and \
                max(self.diagD) / min(self.diagD) > 1e7 * 1.0 / math.sqrt(self.accuracy):
            self.stop = 6
            return 
        # call callback
        if (not self.is_terminate is None) and \
                       self.is_terminate(self.runid, self.iterations, self.best_value):
            self.stop = 7
            return 
        # Adjust step size in case of equal function values (flat fitness)
        if self.best_value == self.fitness[arindex[int(0.1 + self.popsize / 4.)]]:
            self.sigma *= math.exp(0.2 + self.cs / self.damps)
        if self.iterations > 2 and max(history_worst, best_fitness) - min(history_best, best_fitness) == 0:
            self.sigma *= math.exp(0.2 + self.cs / self.damps)
        # store best in history
        self.fitness_history[1:] = self.fitness_history[:-1]
        self.fitness_history[0] = best_fitness
        return       
    
    def updateEvolutionPaths(self, zmean: np.ndarray, xold: np.ndarray) -> bool:
        """update evolution paths.
    
        Parameters
        ----------
        zmean: weighted row matrix of the gaussian random numbers generating the current offspring
        xold: xmean matrix of the previous generation
        
        Returns
        -------
        hsig flag indicating a small correction."""

        self.ps = self.ps * (1. - self.cs) + \
            ((self.B @ zmean) * math.sqrt(self.cs * (2. - self.cs) * self.mueff))
        self.normps = math.sqrt(self.ps @ self.ps) 
        hsig = self.normps / math.sqrt(1. - math.pow(1. - self.cs, 2. * self.iterations)) / \
            self.chiN < 1.4 + 2. / (self.dim + 1.)
        self.pc *= 1. - self.cc        
        if hsig:
            self.pc += (self.xmean - xold) * (math.sqrt(self.cc * (2. - self.cc) * self.mueff) / self.sigma)
        return hsig
    
    def updateCovariance(self,
                         hsig: bool,
                         bestArx: np.ndarray,
                         arz: np.ndarray,
                         arindex: np.ndarray,
                         xold: np.ndarray) -> float:
        """update covariance matrix.
    
        Parameters
        ----------
        hsig: flag indicating a small correction.
        bestArx: fitness-sorted matrix of the argument vectors producing the current offspring.
        arz: unsorted matrix containing the gaussian random values of the current offspring.
        arindex: indices indicating the fitness-order of the current offspring.
        xold: xmean matrix of the previous generation.
        
        Returns
        -------
        negccov: Negative covariance factor."""
      
        negccov = 0.
        if self.ccov1 + self.ccovmu > 0:
            arpos = (bestArx - xold) * (1. / self.sigma_old) # mu difference vectors
            pc2d = self.pc[:, np.newaxis] 
            roneu = (pc2d @ np.transpose(pc2d)) * self.ccov1
            # minor correction if hsig==false
            oldFac = 0 if hsig else self.ccov1 * self.cc * (2. - self.cc)
            oldFac += 1. - self.ccov1 - self.ccovmu
            # Adapt covariance matrix C active CMA
            negccov = (1. - self.ccovmu) * 0.25 * self.mueff \
                    / (math.pow(self.dim + 2., 1.5) + 2. * self.mueff)
            negminresidualvariance = 0.66
            # keep at least 0.66 in all directions, small popsize are most critical
            negalphaold = 0.5 # where to make up for the variance loss,
            # prepare vectors, compute negative updating matrix Cneg
            arReverseIndex = arindex[::-1]
            arzneg = arz[arReverseIndex[:self.mu]]
            arnorms = np.sqrt(np.einsum('ij->i', arzneg * arzneg))
            # The negative update rescales the worst samples by ratios of
            # their z norms, dividing by the smallest. A zero norm (a sample
            # told at exactly the mean, e.g. one clipped onto a mean that
            # lies on a bound) or a non-finite norm would put NaN or inf
            # into C. In that generation the negative part is skipped: no
            # Cneg, negccov = 0, so C gets the positive (rank-one and
            # rank-mu) update only. This replaces substituting 1e-30 for a
            # zero norm, which kept C finite but still applied the negative
            # factor when all worst norms were zero. With all norms finite
            # and nonzero the code below runs unchanged.
            if not (np.all(arnorms > 0) and np.all(np.isfinite(arnorms))):
                self.C = (self.C * oldFac) + roneu + \
                    np.transpose(arpos * self.ccovmu) @ \
                        np.transpose(self.weights * np.transpose(arpos))
                return 0.
            idxnorms = arnorms.argsort()
            arnormsSorted = arnorms[idxnorms]
            idxReverse = idxnorms[::-1]
            arnormsReverse = arnorms[idxReverse]
            arnorms = arnormsReverse / arnormsSorted
            arnormsInv = np.empty(arnorms.size)
            arnormsInv[idxnorms] = arnorms
            # check and set learning rate negccov
            negcovMax = (1. - negminresidualvariance) / ((arnormsInv*arnormsInv) @ self.weights)
            if negccov > negcovMax:
                negccov = negcovMax
            arzneg = np.transpose(arzneg) * arnormsInv
            artmp = self.BD @ arzneg
            Cneg = artmp @ (np.diagflat(self.weights) @ np.transpose(artmp))
            oldFac += negalphaold * negccov
            C = (self.C * oldFac) + roneu + \
                np.transpose(arpos * (self.ccovmu + (1. - negalphaold) * negccov)) @ \
                    np.transpose(self.weights * np.transpose(arpos))
            self.C = C - Cneg*negccov
        return negccov
    
    def updateBD(self, negccov: float) -> None:
        """update B and diagD from covariance matrix C.
    
        Parameters
        ----------
        negccov: Negative covariance factor."""
 
        if self.ccov1 + self.ccovmu + negccov > 0 and \
                self.iterations % (1. / (self.ccov1 + self.ccovmu + negccov) / self.dim / 10.) < 1.:
            # to achieve O(N^2) enforce symmetry to prevent complex numbers
            self.C = np.triu(self.C, 0) + np.transpose(np.triu(self.C, 1))
            
            # diagD defines the scaling
            eigen_values, eigen_vectors = linalg.eigh(self.C)

            idx = eigen_values.argsort()[::-1]   
            self.diagD = eigen_values[idx]
            self.B = eigen_vectors[:,idx]

            # Coordinate system
            if min(self.diagD) <= 0:    
                self.diagD = np.maximum(self.diagD, 0)
                tfac = max(self.diagD) / 1e14
                self.C += np.eye(self.dim) * tfac
                self.diagD += np.ones(self.dim) * tfac

            if max(self.diagD) > 1e14 * min(self.diagD):
                tfac = max(self.diagD) / 1e14 - min(self.diagD)
                self.C += np.eye(self.dim) * tfac
                self.diagD += np.ones(self.dim) * tfac
                
            self.diagC = np.diag(self.C)
            self.diagD = np.sqrt(self.diagD) # diagD contains standard deviations now
            
            self.BD = self.B * self.diagD # O(n^2)
                        
