# Architecture

Where each part of SmoreBase.jl lives, how one call flows through it, and where to make a change.

## Module map

!!! tierdev
    Everything is in the single module `SmoreBase`. `src/SmoreBase.jl` includes the files below
    in this order and holds the export list.

    | File | What lives there |
    |---|---|
    | `src/SmoreBase.jl` | includes and exports |
    | `src/types/cm_data.jl` | `AbstractCMData`, `AbstractCMDataSlice`, `CMData` and its keyword constructor (`_reshapeTo4D`), `CMDataSlice`, `_sliceCmParamSet`, the accessors `n_times` … and `_times`, `_conditions`, `_mean`, `_sd`, `_cov` |
    | `src/types/surrogate_model.jl` | `AbstractSurrogateModel`, `ODESurrogateModel`, `CustomSurrogateModel`, `_evaluate`, `_applyPreprocessor`, `_applyPostprocessor` |
    | `src/types/conditions.jl` | `ConditionSpec` |
    | `src/types/parameter_prior.jl` | `ParameterPrior`, `_lowerBounds`, `_upperBounds` |
    | `src/types/loss.jl` | `AbstractLoss`, `GaussianNLL`, `CustomLoss`, `_computeLoss` |
    | `src/types/uq_method.jl` | `AbstractUQMethod`, `ProfileLikelihood` (settings only) |
    | `src/types/results.jl` | `SMUQResult`, `SMFitResult`, `ProfileCurve`, `ProfileLikelihoodResult`, `ProfileLikelihoodResults`, `SampledPredictions` |
    | `src/types/fit_problem.jl` | `SMFitProblem`, `_validateLossData` |
    | `src/types/cm_sample.jl` | `AbstractCMSample`, `GridCMSample`, `ScatteredCMSample`, `CMSample`, `_gridIndices`, `reshapeToGrid`, `validateCMPrior`, `_validatePriorVsGrid` |
    | `src/types/ci_interp.jl` | `AbstractCIInterpolator`, `LinearCIInterp`, `RBFCIInterp`, `CIBoundsInterpolant`, `_buildBoundsInterpolant` |
    | `src/fitting/objective.jl` | `_buildObjective`: the objective for one CM parameter set |
    | `src/fitting/parallel.jl` | `_fitOneCmParamSet`, `_fitAllCmParamSets`, `_resolveExecutor` and the thread and process executors |
    | `src/fitting/fitting.jl` | `fitSurrogate` (three methods) |
    | `src/profile/ci.jl` | `setDegenerateCIWarnings`, `ciBox`, `_computeCI`, `_findCrossing`, `_warnDegenerateCI` |
    | `src/profile/profile.jl` | `quantifyUncertainty` (six methods), `_profileLL` |
    | `src/sampling.jl` | `sampleSMParameters`, `sampleSMParametersInBounds`, `sampleSMPredictions`, `_sobolUnit`, `_sampleFromProfiles`, `_applyProfileInverseCDF`, `_predictionTimes` |
    | `src/plots/fit_recipe.jl` | the `SMFitPlot` struct (the recipe itself is in the extension) |
    | `ext/SmoreBaseOrdinaryDiffEqExt.jl` | `_evaluate` for `ODESurrogateModel`; loaded with OrdinaryDiffEq.jl |
    | `ext/SmoreBasePhysiCellModelManagerExt.jl` | `CMData` and `CMSample` methods for PCMM objects; loaded with PhysiCellModelManager.jl |
    | `ext/SmoreBasePlotsExt.jl` | plot recipes for `SMFitPlot`, `SMFitResult`, `ProfileLikelihoodResult`, `ProfileCurve`, `SampledPredictions`; loaded with RecipesBase.jl |
    | `test/runtests.jl` | the main test suite, one `@testset` per feature |
    | `test/pcmm/runtests.jl`, `test/pcmm/Project.toml` | the PhysiCellModelManager.jl extension tests and their own environment |
    | `docs/make.jl` | the documentation build; `tierAssets(@__DIR__)` from DocumenterTiers.jl writes the depth selector's `docs/src/assets/tiers.css` and `tiers.js` (both git-ignored) and checks the tier order of every page |
    | `docs/Project.toml` | the docs environment, with DocumenterTiers.jl next to Documenter.jl |

    Naming: exported functions are `camelCase`, internal helpers `_camelCase`, types
    `PascalCase`, files `snake_case.jl`. The accessors `n_times`, `n_variables`,
    `n_conditions` and `n_cm_param_sets` are the exception, in `snake_case`.

## Data flow through one call

!!! tierdev
    `fitSurrogate(problem)`:

    1. `fitSurrogate(problem)` takes `median.(problem.prior.distributions)` and calls the
       vector method, which repeats it into a matrix and calls the matrix method
       (`src/fitting/fitting.jl`).
    2. The matrix method checks the size of the starting values, resolves the executor
       (`_resolveExecutor`), and calls `_fitAllCmParamSets`.
    3. For each CM parameter set `i`, `_fitOneCmParamSet` takes
       `_sliceCmParamSet(problem.data, i)` and `_conditions(problem.data)`, and builds the
       objective with `_buildObjective(sm, slice, conditions, loss)`.
    4. The objective, for a parameter vector `p`, loops over the conditions: it calls
       `_evaluate(sm, _times(slice), p, conditions[k])` and adds
       `_computeLoss(loss, prediction, slice, k)`.
    5. The objective is wrapped in an `OptimizationFunction` with `AutoForwardDiff()` and
       solved with `Fminbox(LBFGS())` between `_lowerBounds(prior)` and `_upperBounds(prior)`.
    6. The per-set tuples are assembled into an `SMFitResult`.

    `quantifyUncertainty(ProfileLikelihood(), problem, fit, i)` (`src/profile/profile.jl`):

    1. Reads the range from `method.bounds`, or from `problem.prior`; throws if an end is
       infinite.
    2. Takes the fitted vector and `L* = -fit.errors[i]` (or, with no fit given, fits set `i`
       alone with `_fitOneCmParamSet`), and computes the threshold in `_profileCmParamSet`.
    3. For each SM parameter: builds the grid around the fitted value, evaluates
       `_profileLL` at the fitted value, then outward on each side, each call warm-started
       from the previous one. `_profileLL` fixes one parameter and minimizes the same
       objective over the others with the same optimizer.
    4. `_computeCI` finds the crossings; the pieces go into a `ProfileCurve`.
    5. Returns a `ProfileLikelihoodResult` with the set index, its fitted values, the prior,
       the curves, `_times(problem.data)` and the method. The vector and no-index forms wrap
       these in a `ProfileLikelihoodResults`.

## Invariants

!!! tierdev
    - **Array layouts.** `CMData.μ` and `σ` are `[n_times, n_variables, n_conditions,
      n_cm_param_sets]`; `Σ` is `[n_variables, n_variables, n_times, n_conditions,
      n_cm_param_sets]`. Fitted parameters are `[n_cm_param_sets × n_sm_params]`. Sampled
      parameters are `[n_sm_params × nSamples]` and predictions `[n_times × n_variables ×
      nSamples]`. SmoreFit.jl and SmoreGSA.jl index these directly.
    - **Row alignment.** Row `k` of a CM sample, entry `k` along the last axis of the data,
      row `k` of `SMFitResult.parameters` and element `k` of the vector from
      `quantifyUncertainty` all refer to the same CM parameter set.
    - **`errors` is the objective, so the log-likelihood is its negative.** The profile
      threshold is computed from `-fit.errors[i]`. A loss that is not a negative
      log-likelihood still fits, but its CIs lose their meaning.
    - **The objective must be differentiable by ForwardDiff.jl.** `_evaluate` and
      `_computeLoss` are called with dual numbers; a `Float64` conversion anywhere in that path
      breaks every fit.
    - **`_computeLoss` takes a slice, never the full data.** Dispatch on
      `AbstractCMDataSlice` makes passing unsliced data a `MethodError`.
    - **The fitted value is a profile value.** Code that reads a profile, including the plot
      recipe, takes `argmax(log_likelihoods)` as the fitted value's position.
    - **Plot attributes are defaults.** The recipes set appearance with `-->`, which a value
      passed to `plot` replaces. `:=` is kept for the data of a series (with `yerror` and
      `ribbon`), the `subplot` of each series, and the series type of the `:hline` and `:vline`
      series. A series that is out of the legend by default takes `label := ""` unless the
      caller's `label` matrix has an entry for its position (`_hasLabelFor`); the
      `ProfileLikelihoodResult` recipe passes the position of each panel's first series to the
      `ProfileCurve` recipe in the internal attribute `_profile_series_offset`. The order of
      the `@series` blocks is part of the interface, because Plots.jl slices row-matrix
      attributes by series position.
    - **Result types are used by other packages and by saved files.** Field names and order of
      `SMFitResult`, `ProfileCurve`, `ProfileLikelihoodResult` and `CIBoundsInterpolant` are
      relied on by SmoreFit.jl, SmoreGSA.jl and JLD2 files written from them.
    - **Weak dependencies stay weak.** OrdinaryDiffEq.jl, PhysiCellModelManager.jl and
      RecipesBase.jl are loaded only through extensions; nothing in `src/` may need them.
      ThreadsX.jl and Distributed are found at run time by `_findLoadedModule`.

## Tests

!!! tierdev
    The main suite is one file, `test/runtests.jl`, with a `@testset` per feature. It loads
    OrdinaryDiffEq.jl, RecipesBase.jl and JLD2.jl, so the ODE and plotting extensions are
    exercised. Run it, from the repository root, with
    `julia --project=. -e 'using Pkg; Pkg.test()'`. The file runs from top to bottom; there
    is no switch to select a single test set.

    The PhysiCellModelManager.jl extension is tested separately, by `test/pcmm/runtests.jl`
    in the environment `test/pcmm/Project.toml`, which takes SmoreBase.jl from the checkout
    through a `[sources]` entry (Julia 1.11 or later). PhysiCellModelManager.jl brings in
    ModelManager.jl and its dependencies, whose compat bounds would otherwise cap the
    versions the main suite resolves; kept apart, the main suite tests SmoreBase.jl against
    the newest versions its own `[compat]` allows, and a conflict in PhysiCellModelManager.jl's
    dependencies fails only the "PCMM extension" CI job. These tests need no PhysiCell
    project because they call `_cmDataFromSeries` with made-up series. Run them with
    `julia --project=test/pcmm -e 'using Pkg; Pkg.instantiate(); include("test/pcmm/runtests.jl")'`.

    Docstring examples are doctests. They run in the documentation build
    (`julia --project=docs docs/make.jl`), and on their own with
    `julia --project=docs -e 'using Documenter, SmoreBase; DocMeta.setdocmeta!(SmoreBase, :DocTestSetup, :(using SmoreBase); recursive=true); doctest(SmoreBase)'`.

## Where to make a change

!!! tierdev
    | To add | Do this | Existing example |
    |---|---|---|
    | a loss | subtype `AbstractLoss`, add a `_computeLoss` method in `src/types/loss.jl`, optionally a `_validateLossData` method in `src/types/fit_problem.jl`, export it | `GaussianNLL` |
    | an SM type | subtype `AbstractSurrogateModel` in `src/types/surrogate_model.jl`, add an `_evaluate` method (in an extension if it needs another package), export it | `CustomSurrogateModel`; `ODESurrogateModel` with `ext/SmoreBaseOrdinaryDiffEqExt.jl` |
    | a UQ method | settings struct in `src/types/uq_method.jl`, result struct in `src/types/results.jl`, `quantifyUncertainty` methods in a new file under `src/`, a `sampleSMParameters` method in `src/sampling.jl` | `ProfileLikelihood` in `src/profile/profile.jl` |
    | a CI interpolator | subtype `AbstractCIInterpolator` and a `_buildBoundsInterpolant` method in `src/types/ci_interp.jl` | `LinearCIInterp` |
    | a CM data source | methods of `CMData` and `CMSample` in a new extension under `ext/`, with the package under `[weakdeps]` and `[extensions]` in `Project.toml` | `ext/SmoreBasePhysiCellModelManagerExt.jl` |
    | a plot | a recipe in `ext/SmoreBasePlotsExt.jl`; a wrapper struct, if one is needed, in `src/plots/` | `SMFitPlot` |

    Every new exported name needs a docstring and an entry in `docs/src/api.md`; the
    documentation build fails otherwise (`checkdocs = :exports`). A docstring has no tier blocks,
    which the REPL would print literally: further explanation goes under `# Extended help`
    after `# Examples`, and notes for maintainers and extension authors under
    `## Developer notes` at the end of that section.
