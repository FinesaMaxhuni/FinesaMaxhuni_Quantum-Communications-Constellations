# Environment Setup (Windows) — ESA SpOC2 Constellations Evaluator

This document records the exact, verified steps to reproduce a working
environment for running the official evaluator (`evaluator/constellations_udp.py`)
on Windows. The project's own `.venv` (pip-based) **cannot** run this
evaluator: `pykep` has no PyPI distribution at all, and `pygmo`'s only PyPI
sdist is not a buildable Python project. Both are only reliably distributed
via conda-forge. See `environment.yml` for the machine-readable version of
the dependency set documented here.

## 1. Prerequisite: Miniforge

Install [Miniforge](https://github.com/conda-forge/miniforge) (a conda
distribution that defaults to the conda-forge channel). This document
assumes it was installed to `C:\Users\<you>\miniforge3`.

`conda` is not automatically added to every shell's `PATH` by the Miniforge
installer. If `conda --version` fails in your terminal, call it by its full
path, e.g.:
```
C:\Users\<you>\miniforge3\Scripts\conda.exe --version
```

## 2. Create the environment

```
conda create -n spoc2-constellations python=3.11 -c conda-forge -y
```

## 3. Install the required packages

```
conda install -n spoc2-constellations -c conda-forge pykep=2.6.4 pygmo=2.20.0 numpy scipy matplotlib seaborn sgp4 networkx -y
```

`pykep` is pinned to **2.6.4** deliberately. The default/latest conda-forge
build of `pykep` is **3.1.0**, which is a from-scratch rewrite with a
breaking API change (its own description: "a complete reimagination of the
library with a new C++23 core [and] a clean pybind11 Python interface").
The official evaluator uses the pre-3.0 API (e.g.
`pk.epoch(10000, 'mjd2000')`, a bare string argument), which 3.x no longer
accepts. `pykep>=2.6` matches the dependency documented for the sibling
SpOC2-era "SpOC: Mining" challenge and is the newest 2.x release with a
win-64 + Python 3.11 build available on conda-forge.

`pygmo` does not need pinning away from its current release — it has never
had an equivalent 3.0 rewrite, and the specific APIs the evaluator uses
(`pygmo.pareto_dominance`, `pygmo.hypervolume`) are long-stable.

## 4. Final verified package versions

Captured via `conda list -n spoc2-constellations` after installation
(also recorded in `environment.yml`):

| Package | Version |
|---|---|
| python | 3.11.18 |
| pykep | 2.6.4 |
| pygmo | 2.20.0 |
| numpy | 2.3.5 |
| scipy | 1.17.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| sgp4 | 2.26 |
| networkx | 3.6.1 |

Installing `pykep=2.6.4` into an environment that already had `pygmo`
installed causes conda to downgrade `numpy` slightly (2.4.6 → 2.3.5) to
satisfy `pykep`'s pinned ABI requirements; this was confirmed via
`conda install ... --dry-run` before being applied, and is expected/benign.

## 5. Activating the environment, and why `Library\bin` matters

Standard activation:
```
conda activate spoc2-constellations
```

**Important Windows-specific issue:** if you invoke this environment's
Python interpreter directly by path (e.g. from a script, IDE run
configuration, or CI step) **without** going through `conda activate` or
`conda run`, native imports can crash. This was observed directly in this
project:

- Symptom: `import pykep` terminated the process immediately with exit
  code `-1066598273` (hex `0xC06D007F`), and **no Python traceback at
  all** — the process aborts in native code before Python's exception
  machinery can even run.
- Cause: on Windows, conda environments keep their compiled DLL
  dependencies (here: Boost, which `pykep` links against) under
  `<env>\Library\bin`. `conda activate` adds that folder to `PATH`; simply
  calling `<env>\python.exe` by its full path does not. Without it on
  `PATH`, the OS's delay-load resolver cannot find the DLLs `pykep`'s
  compiled extension depends on, and the process is killed before Python
  can report a normal `ImportError`.
- Fix: ensure `<env>\Library\bin` (and, for completeness,
  `<env>\Library\usr\bin` and `<env>\Scripts`) are on `PATH` whenever this
  environment's Python is invoked — either by using `conda activate`
  normally, or, if invoking the interpreter directly (e.g. from another
  tool's subprocess call), by prepending those paths first. Example
  (PowerShell), without a persistent `conda activate`:
  ```powershell
  $envPath = "C:\Users\<you>\miniforge3\envs\spoc2-constellations"
  $env:PATH = "$envPath;$envPath\Library\bin;$envPath\Library\usr\bin;$envPath\Scripts;" + $env:PATH
  & "$envPath\python.exe" your_script.py
  ```
  This was confirmed to resolve the crash: after adding `Library\bin` to
  `PATH`, `import pykep` and `pk.epoch(10000, 'mjd2000')` both succeeded.

## 6. Running the evaluator test

From the **project root** (the evaluator loads `rovers.txt` via a path
relative to the current working directory, not to the script's location —
this is how the official file is written and has not been changed):

```
conda activate spoc2-constellations
python validation/test_evaluator.py
```

Expected result: the script prints the two objective values and two
constraint values for ESA's built-in example chromosome, reports whether
that chromosome is feasible, and prints `RESULT: SUCCESS` if the evaluator
ran without raising an exception.
