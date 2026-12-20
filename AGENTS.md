# AGENTS.md — SmoreBase.jl

Working rules and operational notes for anyone, human or machine, changing this repository.

## Read first

- [README.md](README.md): project overview and **Roadmap** (what remains).
- [PRD.md](PRD.md): behavioral specification for every feature — acceptance criteria and edge cases.

Start any feature session by reading the relevant PRD entry and the Roadmap section of `README.md`.

## Working rules

### Scope

All SmoreBase feature work belongs here. For work on:
- CM posterior inference → `SmoreFit.jl`
- Global sensitivity analysis → `SmoreGSA.jl`
- Worked examples → `SmoreExamples.jl` (do **not** add model-specific code here)

### Worktree sessions

When the agent's session is launched inside a git worktree (primary working directory ends with `.claude/worktrees/<name>`), **all file reads and writes must use paths rooted at the worktree, not the main repo root.** The main repo may appear as an "Additional working directory" in the environment block — ignore it for file edits.

### Git

Branching rules:
- Never modify `main` directly.
- Default base branch is `main` unless specified otherwise.
- Branch names: `feature/<short-desc>`.
- After merging, delete the feature branch.

**Never stage or commit without explicit instruction.**
The human reviews diffs and stages files themselves. Do not run `git add`, `git stage`, or `git commit` unless the human explicitly asks you to. You may run read-only git commands (`git status`, `git diff`, `git log`, `git branch`) freely.

### Required workflow for any change

1. Generate a **design brief** in the assistant response **before any code changes**.
2. Wait for human approval, then update PRD.md to include the new feature or changes.
3. Create the feature branch: `git checkout -b feature/<desc>`.
4. Implement in the feature branch only.
5. Remove the feature from the [README.md](README.md) Roadmap when it is complete.
6. Trim PRD.md to reflect the final implementation before merging.
7. Tell the human the branch is ready; they will review, stage, and commit.

**Design brief template:**
```
# Design Brief: [Feature/Refactor Name]

## Motivation
[1-2 sentences: why is this change needed?]

## Scope
- **Files affected:** `src/...`
- **New files:** (if applicable)
- **Breaking changes:** Yes/No

## Proposed Architecture
[2-3 paragraphs or diagram]

## Testing Strategy
- Unit tests for: [list]
- Integration tests: [if applicable]

## Estimated Effort
- Lines of code: ~[estimate]
- Risk level: Low / Medium / High
```

### Definition of done

A feature is complete when **all** of the following are true:

1. **Tests pass:** `julia --project=. -e 'using Pkg; Pkg.test()'` runs green.
2. **Docstrings written:** Every exported function has a docstring with description, arguments, return value, and at least one example.
3. **README updated:** the Roadmap no longer lists the feature.
4. **PRD reflects reality:** If implementation deviated, update the PRD entry.
5. **No regressions:** Full test suite has no new failures.

### Naming conventions

- **Functions:** `camelCase` (e.g., `fitSurrogate`, `sampleSMPredictions`)
  - `camelCase` distinguishes function calls from variable/field names, consistent with ModelManager.jl
- **Internal helpers:** `_camelCase` prefix (e.g., `_evaluate`, `_buildObjective`, `_computeCI`)
- **Types / Structs:** `PascalCase` (e.g., `CMData`, `ODESurrogateModel`, `SMFitResult`)
- **Constants / module-level refs:** `snake_case` for internal refs; `SCREAMING_SNAKE_CASE` for env vars
- **Files:** `snake_case.jl` (e.g., `cm_data.jl`, `surrogate_model.jl`)
- **Exported vs internal:** public API exported from `src/SmoreBase.jl`; internal helpers prefixed `_`
- **Unicode field names:** use mathematical Unicode in structs where unambiguous (e.g., `μ`, `σ`, `Σ` in `CMData`)

### Julia environment

- Do not edit `Manifest.toml` or add/bump dependencies without explicit approval.
- `OrdinaryDiffEq`, `RecipesBase` and `PhysiCellModelManager` are weak deps; users must load them explicitly to activate the respective extensions.

## What the package does

SmoreBase.jl fits a surrogate model (SM) to the output of a complex model (CM), once per CM parameter set, and computes a profile likelihood and a confidence interval (CI) for every SM parameter. SmoreFit.jl and SmoreGSA.jl consume its result types.

Entry points, all in the single module `SmoreBase` (`src/SmoreBase.jl` holds the includes and the export list):

| Call | File |
|---|---|
| `CMData(; mean, sd or cov, times, …)` | `src/types/cm_data.jl` |
| `ConditionSpec` | `src/types/conditions.jl` |
| `GridCMSample`, `ScatteredCMSample`, `CMSample`, `validateCMPrior` | `src/types/cm_sample.jl` |
| `ODESurrogateModel`, `CustomSurrogateModel` | `src/types/surrogate_model.jl` (ODE solve in `ext/SmoreBaseOrdinaryDiffEqExt.jl`) |
| `ParameterPrior`, `GaussianNLL`, `CustomLoss`, `SMFitProblem` | `src/types/parameter_prior.jl`, `src/types/loss.jl`, `src/types/fit_problem.jl` |
| `fitSurrogate(problem[, P0]; executor, optimOptions)` | `src/fitting/fitting.jl`, `src/fitting/parallel.jl`, `src/fitting/objective.jl` |
| `quantifyUncertainty(ProfileLikelihood(), problem[, fit][, index])` | `src/profile/profile.jl`, `src/profile/ci.jl` |
| `ciBox(result)` (CI box with open sides filled; shared with SmoreFit.jl and SmoreGSA.jl) | `src/profile/ci.jl` |
| `AbstractUQMethod`, `ProfileLikelihood(; n_points, confidence_level, bounds)` (settings) | `src/types/uq_method.jl` |
| `SMFitResult`, `ProfileLikelihoodResult`, `ProfileLikelihoodCollection` (alias), `ProfileCurve`, `SampledPredictions` | `src/types/results.jl` |
| `sampleSMParameters`, `sampleSMParametersInBounds`, `sampleSMPredictions` | `src/sampling.jl` |
| `LinearCIInterp`, `_buildBoundsInterpolant` | `src/types/ci_interp.jl` |
| `CMData(trial)`, `CMSample(trial)` for PhysiCellModelManager.jl | `ext/SmoreBasePhysiCellModelManagerExt.jl` |
| Plot recipes | `ext/SmoreBasePlotsExt.jl`, `src/plots/fit_recipe.jl` |

Integration:

- Package entrypoint: `src/SmoreBase.jl` — add `include(...)` and update `export` when adding new source files
- ODE extension: `ext/SmoreBaseOrdinaryDiffEqExt.jl` — activated by `using OrdinaryDiffEq`
- PCMM extension: `ext/SmoreBasePhysiCellModelManagerExt.jl` — adds `CMData(::AbstractTrial)` / `CMSample(::AbstractTrial)` methods; all PCMM-specific code stays in the extension (nothing in `src/`)
- Plots extension: `ext/SmoreBasePlotsExt.jl` — activated by loading `RecipesBase` (or any Plots.jl backend)
- No Makie extension: Makie users build figures directly from the result types (see `docs/src/ext/plotting.md`). Do not reintroduce a Makie extension — see PRD.md (Plotting) for the rationale.
- `SMFitPlot` struct lives in `src/plots/fit_recipe.jl` (main package, not an extension) so the Plots extension can dispatch on it

The full module map, the data flow through `fitSurrogate` and `quantifyUncertainty`, and a table of where to make each kind of change are in `docs/src/dev/architecture.md`.

## Commands

Run all of these from the repository root. The shell may set `JULIA_PROJECT`; always pass `--project` explicitly.

```
# tests (about one minute once precompiled)
julia --project=. -e 'using Pkg; Pkg.test()'

# PhysiCellModelManager.jl extension tests (own environment; Julia 1.11 or later)
julia --project=test/pcmm -e 'using Pkg; Pkg.instantiate(); include("test/pcmm/runtests.jl")'

# docs: set up the docs environment once, then build
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl

# doctests only (what the "Run doctests" step of .github/workflows/CI.yml runs)
julia --project=docs -e 'using Documenter, SmoreBase; DocMeta.setdocmeta!(SmoreBase, :DocTestSetup, :(using SmoreBase); recursive=true); doctest(SmoreBase)'
```

There is no command for a single test: `test/runtests.jl` is one file that runs from top to bottom, one `@testset` per feature. The PhysiCellModelManager.jl extension tests are not in it; they are `test/pcmm/runtests.jl`, run by the second command above and by the "PCMM extension" CI job.

A clean docs build prints no warning other than `Skipping deployment` (and deprecation notices from dependencies). The build fails on a failing doctest, a broken `@ref`, an erroring `@example` block, or an exported name that has no docstring on a page (`checkdocs = :exports`).

## Invariants

- Array layouts. `CMData.μ` and `σ`: `[n_times, n_variables, n_conditions, n_cm_param_sets]`. `CMData.Σ`: `[n_variables, n_variables, n_times, n_conditions, n_cm_param_sets]`. `SMFitResult.parameters`: `[n_cm_param_sets × n_sm_params]`. Sampled parameters: `[n_sm_params × nSamples]`. Predictions: `[n_times × n_variables × nSamples]`. SmoreFit.jl and SmoreGSA.jl index these directly.
- Row `k` of a CM sample, index `k` on the last axis of the data, row `k` of `SMFitResult.parameters` and element `k` of what the no-index `quantifyUncertainty` returns (the other forms follow the requested order; each element names its set in `cm_param_set_index`) are the same CM parameter set.
- `SMFitResult.errors` is the objective value. The profile threshold is computed from `-errors[i]`, so the loss must be a negative log-likelihood for the CIs to mean anything.
- The objective is differentiated with ForwardDiff.jl. `_evaluate` and `_computeLoss` receive dual numbers; do not convert to `Float64` anywhere on that path.
- `_computeLoss` takes an `AbstractCMDataSlice`, never unsliced data.
- The fitted value is always one of a profile's values; the plot recipe and `_computeCI` start from `argmax(log_likelihoods)`.
- The plot recipes in `ext/SmoreBasePlotsExt.jl` set appearance attributes with `-->`, so a value passed to `plot` wins. `:=` is used only for the data of a series (including `yerror` and `ribbon`), `subplot`, and the series type of the `:hline` and `:vline` series. A series that is out of the legend by default (later panels of `SMFitResult`, the upper CI end) takes `label := ""` unless the caller's `label` matrix has an entry for its position (`_hasLabelFor`). The order of the `@series` blocks is user-facing, because Plots.jl slices row-matrix attributes by series position; it is documented in the recipe docstrings and on `docs/src/ext/plotting.md`. The tests in "Plots — attributes passed to plot take precedence" fail if an attribute is forced.
- Field names and order of `SMFitResult`, `ProfileCurve`, `ProfileLikelihoodResult` and `CIBoundsInterpolant` are used by SmoreFit.jl, SmoreGSA.jl and by JLD2 files saved from them.
- ThreadsX.jl and Distributed are not dependencies, weak or strong (the weak dependencies are listed under "Julia environment" above): `_resolveExecutor` looks them up among the loaded modules when `executor = :threads` or `:distributed` is used.
- PhysiCellModelManager.jl is not in the `[targets] test` list of `Project.toml`. Its tests run in `test/pcmm/` with their own environment, so that its dependency tree (ModelManager.jl and below) does not cap the versions the main test suite resolves. Do not move them back.

## Documentation layout

- Pages are under `docs/src/`: `index.md`, `man/` (guides), `ext/` (one page per package extension), `extend/` (extension points), `api.md`, `dev/`. Section titles and page paths are shared with the sibling packages' sites, which link to them by URL: do not rename a page.
- Pages use depth tiers: `!!! tierbrief`, `!!! tierfull`, the code, `!!! tierdev`, in that order within each heading section. Never put a code block inside a tier block. Every tier describes the package as it is now. `tierAssets(@__DIR__)` in `docs/make.jl` checks the tier blocks of every page in each build and warns when they are out of order (brief, full, dev) or use an unknown tier name.
- Docstrings in `src/` and `ext/` have no tier blocks, because the REPL prints them literally. After `# Examples`, a docstring may end with one `# Extended help` section: the REPL shows it only for `??name`, and the site shows it in full. Notes for someone extending or changing the code go under `## Developer notes` at the end of that section. `grep -rn '!!! tier' src ext` prints nothing.
- The depth selector comes from [DocumenterTiers.jl](https://github.com/drbergman-lab/DocumenterTiers.jl), a dependency of the docs environment (`docs/Project.toml`). `tierAssets(@__DIR__)` writes `docs/src/assets/tiers.css` and `docs/src/assets/tiers.js` when the docs are built (both are git-ignored) and returns them as the site's assets. Do not add copies of the selector's files to this repository; a change to the selector is made in DocumenterTiers.jl.
- The architecture page is hidden from the sidebar below Dev depth by the default `gates` keyword of `tierAssets` (`["dev/architecture" => :dev]`): below Dev it hides every sidebar link whose URL contains `/dev/architecture`, except the link to the page the reader is on. A further Dev-only page needs its own entry: pass `gates = ["dev/architecture" => :dev, "<page>" => :dev]` to `tierAssets` in `docs/make.jl`, where `<page>` is the source path without `.md`. Keep the architecture entry in that list, because `gates` replaces the default. A page without an entry shows at every depth. Name pages in `gates`, not the `dev` directory: the development version of the site is deployed under `/dev/`, so a gate `"dev" => :dev` would hide every page of that version below Dev.
- Every exported name appears exactly once in `docs/src/api.md`. `CMSample` is listed there as `CMSample(::AbstractMatrix)`, because its PhysiCellModelManager.jl method (and that of `CMData`) is shown on `docs/src/ext/pcmm.md`; a bare `CMSample` in an `@docs` block would duplicate it. `GridCMSample` is listed bare, for the type docstring, plus `GridCMSample(::Vararg{AbstractVector{<:Real}})` for the docstring of the axes constructor.
- Examples on pages are `@example` blocks and run in every build. Docstring examples are `jldoctest` blocks with only `using SmoreBase` in scope, so they cannot use OrdinaryDiffEq.jl or Plots.jl; examples that need those are fenced `julia` blocks in the docstring and run as `@example` blocks on `docs/src/ext/ode.md` and `docs/src/ext/plotting.md`. The blocks on `docs/src/ext/pcmm.md` need PhysiCell output and are not run.
- `docs/make.jl` loads OrdinaryDiffEq.jl, PhysiCellModelManager.jl and Plots.jl so that all three extensions are active and their docstrings render.
- The site is deployed by the `docs` job of `.github/workflows/CI.yml`. There is no separate documentation workflow.

## Sharp edges

- With a recent Julia (seen with 1.13.4), `Pkg.develop` and `Pkg.resolve` in the docs environment write a `[sources]` section with an absolute local path into `docs/Project.toml`. Remove it before committing. `docs/Manifest.toml` and `docs/build/` are git-ignored and stay uncommitted.
- `SMFitResult.converged[i]` is `true` when the final objective is finite. It is not the optimizer's convergence flag; that is `optim_results[i].retcode`.
- `quantifyUncertainty` needs data with a time axis. With `times = nothing` it throws a `MethodError`, because `ProfileLikelihoodResult.times` is a `Vector`. Fitting such data works.
- Profile values are fixed in advance and not refined near the CI ends. Over a wide prior range a sharply identified parameter gets a CI that is too narrow; `ProfileLikelihood(bounds = …)` is the tool for that. `bounds` is not validated against the fitted values, and it also restricts the parameters that are re-optimized.
- An open CI side is `nothing`, not `Inf` or the end of the range. SmoreFit.jl and SmoreGSA.jl each choose their own replacement.
- `sampleSMParameters` draws from the whole profiled range, weighted by the profile likelihood; draws can lie outside the CI. `sampleSMParametersInBounds(lb, ub)` draws uniformly between the ends it is given.
- `sampleSMPredictions` evaluates the first condition only.
- `RBFCIInterp` is an exported placeholder. `_buildBoundsInterpolant` is implemented only for `GridCMSample` with `LinearCIInterp`; every other combination of a sample type and an interpolator throws an `ErrorException` saying it is not implemented. The bound tables must be `Matrix{Float64}`; any other matrix type is a `MethodError`.
- `GridCMSample(axes...)` orders its rows with the first axis varying fastest. Data must be in that order.
- The limits on `ProfileLikelihood(n_points = …)` are `@assert`s inside `quantifyUncertainty`, so a violation is an `AssertionError` raised at profiling time.
- The accessors `n_times`, `n_variables`, `n_conditions` and `n_cm_param_sets` are `snake_case` although exported functions are otherwise `camelCase`. That is deliberate.
- The repository `Manifest.toml` is git-ignored.
