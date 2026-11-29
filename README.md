<p align="center">
  <img src="https://raw.githubusercontent.com/dietmarwo/fast-cma-es/master/tutorials/img/fast-cma-es.png" alt="fast-cma-es: gradient-free optimization for Python">
</p>

# fcmaes

> **One of 18 related repositories.** The [repository overview](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/repositories.md) shows what each one does and how they connect.

A Python 3 gradient-free optimization library.

**Choosing an optimization tool?** Start with the
[shared solver-selection and agent guide](https://github.com/dietmarwo/optimization-jobs/blob/main/ai-context.md) or the
[optimization ecosystem overview](https://dietmarwo.github.io/optimization-jobs/).
Use `fcmaes` for Python black-box objectives, parallel retry, Pareto search
and quality diversity. Durable MCP jobs use the separate Rust workers;
this Python package does not include an MCP server.

- [Documentation book](https://dietmarwo.github.io/fast-cma-es/)
- [Full README](https://github.com/dietmarwo/fast-cma-es/blob/master/README.adoc)
- [Tutorials](https://dietmarwo.github.io/fast-cma-es/tutorials/)
- [Python API](https://dietmarwo.github.io/fast-cma-es/fcmaes_documentation.html)
- [C++ API](https://dietmarwo.github.io/fast-cma-es/cpp_documentation.html)
- [Examples API](https://dietmarwo.github.io/fast-cma-es/examples_documentation.html)
- [Native Rust implementation](https://github.com/dietmarwo/fcmaes-rust) (with PyO3 API for Python users)
- [The algorithm portfolio](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/algorithm-portfolio.md) of fcmaes-rust: which gradient-free algorithms were selected, which were benchmarked and left out, and the measurements behind each decision
- [Optimization jobs](https://github.com/dietmarwo/optimization-jobs): durable jobs and an MCP server for AI agents, with fcmaes-rust workers
- [experiment-craft](https://github.com/dietmarwo/experiment-craft): reproducible campaigns of those jobs (parameter sweeps, dependent steps, budgets and reports); it drives the Rust workers, not this package, and is in early development
- [AI agent context](https://github.com/dietmarwo/fast-cma-es/blob/master/ai-context.md): how an AI agent chooses, configures and validates fcmaes optimizers ([AGENTS.md](https://github.com/dietmarwo/fast-cma-es/blob/master/AGENTS.md) for coding agents)




[Prompt-driven optimization tutorials](https://github.com/dietmarwo/optimization-jobs/tree/main/tutorials/agentic) demonstrate the shared agent workflow with native Rust application workers. Python objectives continue to use this package in process; these tutorials do not add a worker to fast-cma-es.

The [eight CRN/CFD simulator lessons](https://github.com/dietmarwo/optimization-jobs/blob/main/tutorials/simulators/README.md) connect stochastic calibration, sensitivities, oscillator searches, source-allocation LP, sensor MIP and coupled-flow validation to complete campaigns. Their runnable examples use native Rust bindings and existing command/scalar-worker routes; they do not add a worker to this package.

## Installation

```bash
python -m pip install fcmaes
```

To build from source you need a C++17 compiler and Python 3.10 or newer;
`pip` fetches the build tools, and Eigen is fetched if it is not installed:

```bash
git clone https://github.com/dietmarwo/fast-cma-es
cd fast-cma-es
python -m pip install . --config-settings=cmake.define.FCMAES_FETCH_EIGEN=ON
```

See the [full README](https://github.com/dietmarwo/fast-cma-es/blob/master/README.adoc)
for the requirements, the [changelog](https://github.com/dietmarwo/fast-cma-es/blob/master/CHANGELOG.md) for what changed, and
[RELEASING.md](https://github.com/dietmarwo/fast-cma-es/blob/master/RELEASING.md) for the release process.

## Hansen reference CMA-ES

Pass `hansen_reference=True` to `fcmaes.cmaescpp.minimize`, `ACMA_C`,
`fcmaes.cmaes.minimize`, or `Cmaes`. The option is also available on
`Cma_cpp`, `Cma_python`, and the CMA-ES stages of the sequence helpers.
The default is `False`, which uses active CMA-ES.

The reference mode uses Hansen's positive covariance update and smooth
box transform. With omitted limits, it selects
`4 + floor(3 * ln(dimension))` offspring and an evaluation horizon of
`900 * (dimension + 3)²`. An explicit evaluation cap is applied after
initializing the strategy. Each update uses a whole population, so the
one-shot API can exceed the cap by up to one population minus one
evaluations. Use ask/tell with a batch-size check for a strict cap.

In native C++ the trailing boolean is available on
`acmaes::optimize_acma` and `acmaes::AcmaState` in
`acmaesoptimizer.hpp`. Pass `acmaes::strategy_default` for the
population or evaluation limit when you want the selected mode's default.
Both Python APIs use the same native engine for the reference mode.
`repair_z` applies to active CMA-ES.

The engine is Hansen's c-cmaes, vendored under Apache License 2.0 (see
`NOTICE.cmaes`), with one setting changed: c-cmaes skips a due
eigendecomposition while these take more than 20% of the CPU time, which made
equal seeds diverge on cheap objectives. The basis is refreshed on the
generation rule alone, so seeded runs repeat and equal the fcmaes-rust port for
the same native seed. On cheap objectives in high dimension the
eigendecompositions then dominate the run time; set `update_gap` (for example
10 to 20 generations) to refresh less often. Stop codes follow active CMA-ES: 2 when steps no longer
change the mean, 3 for a thousandfold step size, 4 and 5 for flat values,
6 for the condition limit.

The [wind farm example](examples/wind_farm/README.md) compares the modes on a
public 81-turbine layout through Python or native C++; paired results are in
the [Hansen reference benchmark](https://github.com/dietmarwo/fcmaes-rust/blob/main/benchmarks/hansen-reference/README.md).

## jSO and jSO→CMA-ES

Use `fcmaes.jso` for the Python implementation or `fcmaes.jsocpp` for the
C++ backend. Both support bounded continuous optimization with a hard jSO
evaluation cap, variable-length ask/tell batches, and parallel objective
evaluation through Python processes. `fcmaes.optimizer.jso_cma` uses jSO
to start CMA-ES. See [jSO usage and parameters](tutorials/Jso.adoc).

## Exact 2D Pareto archive

`fcmaes.pareto.ParetoArchive2D` keeps all nondominated evaluations of a
two-objective problem and updates their hypervolume with every insertion.
Its native code is derived from `bitehv2.h` in Aleksey Vaneev's
[BiteOpt](https://github.com/avaneev/biteopt) repository. See
[usage and a MODE example](docs/pareto_archive.md).

## Native rank queries and archive-gated DE

`fcmaes.rankindex` reports the input rows inside a box. `fcmaes.archivede`
minimizes Python objectives and returns the Pareto front of all evaluations.
See [Python and C++ usage](docs/native_front_tools.md) for batch queries,
archive updates, hypervolume and ask/tell.

## Third-party integration

[OptunaHub's FastCmaesSampler](https://hub.optuna.org/samplers/fcmaes/), by
Jacob Pfeil, connects fcmaes CMA-ES to Optuna. See its example and supported
Optuna version there. This is an external integration, not a comparative
benchmark of the five-project ecosystem.
