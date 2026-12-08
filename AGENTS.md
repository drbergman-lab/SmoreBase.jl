# AGENTS.md — SmoreBase.jl

Operational notes for anyone, human or machine, changing this repository. Workflow rules (design brief, branching, when to commit, naming conventions, definition of done) are in [CLAUDE.md](CLAUDE.md) and are not repeated here. Feature behaviour is specified in [PRD.md](PRD.md).

## What the package does

SmoreBase.jl fits a surrogate model (SM) to the output of a complex model (CM), once per CM parameter set, and computes a profile likelihood and a confidence interval (CI) for every SM parameter. SmoreFit.jl and SmoreGSA.jl consume its result types.

Entry points, all in the single module `SmoreBase` (`src/SmoreBase.jl` holds the includes and the export list):

| Call | File |
|---|---|
| `CMData(; mean, sd or cov, times, …)` | `src/types/cm_data.jl` |
| `GridCMSample`, `ScatteredCMSample`, `CMSample` | `src/types/cm_sample.jl` |
| `ODESurrogateModel`, `CustomSurrogateModel` | `src/types/surrogate_model.jl` (ODE solve in `ext/SmoreBaseOrdinaryDiffEqExt.jl`) |
| `ParameterPrior`, `GaussianNLL`, `CustomLoss`, `SMFitProblem` | `src/types/parameter_prior.jl`, `src/types/loss.jl`, `src/types/fit_problem.jl` |
| `fitSurrogate(problem[, P0]; executor, optimOptions)` | `src/fitting/fitting.jl`, `src/fitting/parallel.jl`, `src/fitting/objective.jl` |
| `quantifyUncertainty(ProfileLikelihood(), problem[, fit][, index])` | `src/profile/profile.jl`, `src/profile/ci.jl` |
| `sampleSMParameters`, `sampleSMParametersInBounds`, `sampleSMPredictions` | `src/sampling.jl` |
| `LinearCIInterp`, `_buildBoundsInterpolant` | `src/types/ci_interp.jl` |
| `CMData(trial)`, `CMSample(trial)` for PhysiCellModelManager.jl | `ext/SmoreBasePhysiCellModelManagerExt.jl` |
| Plot recipes | `ext/SmoreBasePlotsExt.jl`, `src/plots/fit_recipe.jl` |

The full module map, the data flow through `fitSurrogate` and `quantifyUncertainty`, and a table of where to make each kind of change are in `docs/src/dev/architecture.md`.

## Commands

Run all of these from the repository root. The shell may set `JULIA_PROJECT`; always pass `--project` explicitly.

```
# tests (about one minute once precompiled)
julia --project=. -e 'using Pkg; Pkg.test()'

# docs: set up the docs environment once, then build
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl

# doctests only (what the "Run doctests" step of .github/workflows/CI.yml runs)
julia --project=docs -e 'using Documenter, SmoreBase; DocMeta.setdocmeta!(SmoreBase, :DocTestSetup, :(using SmoreBase); recursive=true); doctest(SmoreBase)'
```

There is no command for a single test: `test/runtests.jl` is one file that runs from top to bottom, one `@testset` per feature.

A clean docs build prints no warning other than `Skipping deployment` (and deprecation notices from dependencies). The build fails on a failing doctest, a broken `@ref`, an erroring `@example` block, or an exported name that has no docstring on a page (`checkdocs = :exports`).

## Invariants

- Array layouts. `CMData.μ` and `σ`: `[n_times, n_variables, n_conditions, n_cm_param_sets]`. `CMData.Σ`: `[n_variables, n_variables, n_times, n_conditions, n_cm_param_sets]`. `SMFitResult.parameters`: `[n_cm_param_sets × n_sm_params]`. Sampled parameters: `[n_sm_params × nSamples]`. Predictions: `[n_times × n_variables × nSamples]`. SmoreFit.jl and SmoreGSA.jl index these directly.
- Row `k` of a CM sample, index `k` on the last axis of the data, row `k` of `SMFitResult.parameters` and element `k` of the vector returned by `quantifyUncertainty` are the same CM parameter set.
- `SMFitResult.errors` is the objective value. The profile threshold is computed from `-errors[i]`, so the loss must be a negative log-likelihood for the CIs to mean anything.
- The objective is differentiated with ForwardDiff.jl. `_evaluate` and `_computeLoss` receive dual numbers; do not convert to `Float64` anywhere on that path.
- `_computeLoss` takes an `AbstractCMDataSlice`, never unsliced data.
- The fitted value is always one of a profile's values; the plot recipe and `_computeCI` start from `argmax(log_likelihoods)`.
- Field names and order of `SMFitResult`, `ProfileCurve`, `ProfileLikelihoodResult` and `CIBoundsInterpolant` are used by SmoreFit.jl, SmoreGSA.jl and by JLD2 files saved from them.
- ThreadsX.jl and Distributed are not dependencies, weak or strong (the weak dependencies are listed in CLAUDE.md): `_resolveExecutor` looks them up among the loaded modules when `executor = :threads` or `:distributed` is used.

## Documentation layout

- Pages are under `docs/src/`: `index.md`, `man/` (guides), `ext/` (one page per package extension), `extend/` (extension points), `api.md`, `dev/`. Section titles and page paths are shared with the sibling packages' sites, which link to them by URL: do not rename a page.
- Pages use depth tiers: `!!! tierbrief`, `!!! tierfull`, the code, `!!! tierdev`, in that order within each heading section. Never put a code block inside a tier block. Every tier describes the package as it is now. `tierAssets(@__DIR__)` in `docs/make.jl` checks the tier blocks of every page in each build and warns when they are out of order (brief, full, dev) or use an unknown tier name.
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
