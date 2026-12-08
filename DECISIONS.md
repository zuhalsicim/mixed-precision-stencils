# Decisions

Each entry: what was chosen, why, and what was rejected.

## Numerical Precision and Scheme Architecture

### Increment-form Runge-Kutta integrators (`mpstencils/engine.py`)

Forward Euler, three-stage SSP-RK3, and classical RK4 are all written in increment form `q_{n+1} = q_n + dq` rather than stage-combination form (`q_2 = 3/4 q_0 + 1/4 (q_1 + dt L q_1)`). In increment form, tendencies and stage perturbations meet the large background state (`288 K` or `1000 m`) at a single final addition site, isolating storage swamping (`lost_share`) from intermediate arithmetic precision and allowing Kahan compensation (`f32-kahan`) and reference-state subtraction (`f32-perturbation`) to plug into one shared loop.

### Reporting `f32-state-f64-step` on advection over 288 K without guessing a cause

In the saved advection run over the `288 K` background (`results/advection.json`, `runs.on_288.paired_vs_f32["f32-state-f64-step"]`, `100` cases), `f32-state-f64-step` has a `3.06x` larger median rounding error than `f32` (`larger` in `100 / 100` cases, `smaller` in `0`, `ties` in `0`). That result is measured, and the cause was not isolated, so both `README.md` and this file report the measurement directly rather than attributing it to an unverified mechanism. Keeping a `float32` state with `float64` step arithmetic still hits the `2^-15 = 3.05e-5 K` storage spacing at `288 K`; storing the perturbation (`f32-perturbation`) restores the float64 answer, while keeping a `float64` state (`f64-state-f32-tend`) or carrying the rounding residual (`f32-kahan`) cuts the error below `f32` in all `100` cases without passing the 1 % discretisation-error threshold on `on_288`. Rejected: speculating on a rounding-noise mechanism that was not isolated by a controlled experiment.

### Exact discrete Fourier symbol `P(dt L(k))^n` as the reference (`mpstencils/reference.py`)

All three linear constant-coefficient operators on a doubly periodic grid diagonalise across Fourier wavenumbers into small per-mode matrices (`1 x 1` for advection and diffusion, `3 x 3` for the Arakawa C-grid shallow-water system). Raising the one-step stability polynomial `P(dt L(k))` to the `n`-th power yields the exact discrete solution free of cumulative time-stepping roundoff, separating rounding error from spatial/temporal discretisation error even for `f64` itself and isolating RK4's intrinsic wave damping from rounding-induced energy drift.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `results/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. It used to run as a step of the test job; now it runs once, in the pre-commit job, at the same version (0.17.6) as in `requirements-dev.txt`. Rejected: flake8, isort and black, three tools for what ruff does alone.

### mypy --strict, vulture and import-linter

`mypy --strict`, `vulture` and `import-linter` run in the `test` job of `.github/workflows/ci.yml` over `mpstencils/`, `scripts/` and `tests/`. Two `import-linter` contracts enforce the five-layer package hierarchy and keep the three PDE test cases (`advection`, `diffusion`, `shallow_water`) and `stats` mutually independent.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports: a German word or a name that looks like a misspelling would otherwise be "corrected" in place. `pyproject.toml` lets through the German summary of the README. Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `mpstencils/` in the test job, which has no gt4py: `portability.py` runs in the gt4py job and the command line (`run.py`) in the smoke step, so neither counts. The floor `fail_under = 50` in `pyproject.toml` fails the run when coverage drops: 51.7 % on 29 Nov 2026 with the packages of that job, rounded down to the multiple of 5 at least one point below, so that a small difference between Linux and Windows runs cannot fail it. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pull requests, on pushes to `main` and every Monday, because new advisories appear without any change here. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions the published results were made with (NumPy, SciPy). Its pull requests are never merged automatically: a bump to one of these pins needs a new run first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.
