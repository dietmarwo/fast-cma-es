# IEA Wind Task 37 Case 4

Place 81 turbines within the five Borssele lease parcels and maximize annual
energy production (AEP). The search moves 162 normalized coordinates. The
example projects turbines into the lease union, repairs turbine spacing, and
penalizes layouts with residual spacing violations. The Gaussian-wake scorer
uses the published wind-direction and wind-speed probabilities. Each retry
starts from the published feasible layout at approximately 2,851.095 GWh/year
and retains it as its incumbent.

## Python

From a checkout, install the matching `fcmaes` build and run:

```sh
python examples/wind_farm/wind_farm.py
python examples/wind_farm/wind_farm.py --hansen-reference
python examples/wind_farm/wind_farm.py --backend python --hansen-reference
```

The script compiles the bundled evaluator with a C++17 compiler on Linux or
macOS. Set `CXX` to choose the compiler. The default is eight independent
retries in eight processes, with 4,960 objective calls available per retry.
The serial quick check uses `--budget 310 --retries 1 --workers 1`.
Use `--seed` to reproduce the seed group and `--library` to reuse a compiled
evaluator.

The default uses the C++ active CMA-ES backend. `--backend python` uses the
NumPy active CMA-ES backend. When selected, `--hansen-reference` uses the
same native reference engine through either Python API. The script scores
whole populations that fit within the stated cap and outputs AEP, the
winning turbine coordinates, minimum spacing and lease validity as JSON.
It checks the winner with the complete untruncated wake calculation.

## Native C++

Configure the checkout with the native build dependencies described in the
[repository README](../../README.md). Set `FCMAES_BUILD_WIND_FARM_EXAMPLE=ON`
when configuring CMake, and add `FCMAES_FETCH_EIGEN=ON` if Eigen is unavailable.

```sh
cmake -S . -B build-wind -DCMAKE_BUILD_TYPE=Release -DFCMAES_BUILD_WIND_FARM_EXAMPLE=ON
cmake --build build-wind --target fcmaes_wind_farm
./build-wind/fcmaes_wind_farm
./build-wind/fcmaes_wind_farm --hansen-reference
```

The native executable demonstrates one retry using `acmaes::AcmaState`.
It accepts `--budget` and `--seed`. The Python runner demonstrates
parallel retries.

## Data source

The checked-in numeric inputs come from the public supplement to Thomas et
al., *A comparison of eight optimization methods applied to a wind farm
layout optimization problem* (Wind Energy Science, 2023). They include the
lease polygons, base layout, wind rose, and speed probabilities. The
scorer is a numerical implementation of the published Gaussian wake and
turbine power models. Input file names and SHA-256 values are recorded in
[`data/input-sha256.json`](data/input-sha256.json).
[Public supplement at revision 41d7290](https://github.com/jaredthomas68/thomas2022-8-opt-algs-wflop/tree/41d7290b8cc9bf3d90b25d844312f4790037806d)

The input files credit the lease geometry to Sebastian Sanchez and Erik
Quaeghebeur (adapted from Borssele III and IV, modified by N. F. Baker for
case study 4) and define the wind resource and turbine in the IEA Wind
Task 37 plant ontology. The supplement has no license file; its Zenodo
archive ([10.5281/zenodo.7125349](https://doi.org/10.5281/zenodo.7125349))
is marked "Other (Open)" without further terms. The article
([10.5194/wes-8-865-2023](https://doi.org/10.5194/wes-8-865-2023)) is
published under CC BY 4.0. Cite it when you report results on this case.
With the published Python model of the supplement, the starting layout
scores 2,851.095027 GWh/year, as in this evaluator.
