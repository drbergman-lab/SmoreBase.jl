# Product Requirements Document — SmoreBase.jl

> **Purpose:** This document defines the complete feature set of SmoreBase in behavioral terms. It is the authoritative answer to "what should this system do?" Read this at the start of any feature session to establish alignment between intent and implementation plan.

---

## Product Overview

**Vision:** SmoreBase provides the foundational layer of the Smore pipeline: train a surrogate model (SM) on complex model (CM) outputs, quantify uncertainty in SM parameters, and propagate that uncertainty to SM predictions.

**Target Users:** Computational modelers who have a slow CM (e.g., an ABM) and want to extract a fast, interpretable surrogate that can be compared to real-world data and analyzed statistically.

**Relationship to MATLAB SMoReParS:** SmoreBase ports and generalizes the SM fitting and profile likelihood components. The "complex model" is not limited to agent-based models — it is any slow simulator.

---

### Feature: CMData

**One-line description:** Structured container for CM simulation summary statistics used to train a surrogate model.

**Priority:** Must-have

**Behavioral specification:**
- `abstract type AbstractCMData end` — base type for CM observation containers
- `abstract type AbstractCMDataSlice <: AbstractCMData end` — base type for a single-param-set view; has no param-set axis (`n_cm_param_sets` not defined). Custom `AbstractCMData` subtypes must implement `_sliceCmParamSet(data, pi) -> AbstractCMDataSlice`.
- `CMData{T<:Real} <: AbstractCMData` — summary statistics (mean + uncertainty) from CM simulation runs:
  - `μ` — mean observations; canonical shape `[n_times, n_variables, n_conditions, n_cm_param_sets]`; lower-dimensional inputs promoted automatically via keyword constructor
  - `σ` — pointwise standard deviations (same shape as `μ`)
  - `Σ` — optional full covariance `[n_variables, n_variables, n_times, n_conditions, n_cm_param_sets]`; `nothing` means independent observations
  - `times::Union{Nothing,Vector{T}}` — shared time grid
  - `variable_labels::Vector{String}` — names of observable output variables
  - `condition_labels::Vector{String}` — labels for experimental conditions
  - `cm_param_set_labels::Vector{String}` — labels for CM parameter vectors (one SM fit per cm_param_set)
- `CMDataSlice{T<:Real, M, S, C} <: AbstractCMDataSlice` — zero-copy view into a single param-set of a `CMData`; fields `μ`, `σ`, `Σ` are `SubArray` views; created by `_sliceCmParamSet(data::CMData, pi)`.
  - The array types are type parameters (`M<:AbstractArray{T,3}` for `μ`, `S` for `σ`, `C<:Union{Nothing,AbstractArray{T,4}}` for `Σ`), so field access is type-stable and the loss does not dispatch at run time.
  - The positional constructor `CMDataSlice(μ, σ, Σ, times, variable_labels, condition_labels, cm_param_set_label)` infers them; `CMDataSlice{T}(…)` converts the arrays to element type `T` first. `CMDataSlice{Float64}` matches every `Float64` slice in method signatures.
- Note: `CMData` holds CM-generated output only. Real-world observational data enters the pipeline in `SmoreFit`, not here.
- The keyword constructor accepts both Unicode and ASCII aliases:
  - `μ` or `mean` — mean observations
  - `σ` or `sd` — standard deviations
  - `Σ` or `cov` — covariance (optional)
  - If both Unicode and ASCII forms are supplied for the same field, throw an `ArgumentError`.
- Constructor validates that `μ` and `σ` have matching shapes; if `Σ` is supplied, validates it is positive semidefinite per time point.

**Supporting types:**
- `ConditionSpec` — experimental conditions as categorical labels:
  - `labels::Vector{String}` — condition labels; the SM function encodes the numeric effect of each condition
  - Convenience constructors: `ConditionSpec("label")`, `ConditionSpec()` (defaults to `["default"]`)
- `ParameterPrior` — SM parameter priors:
  - `distributions::Vector{<:UnivariateDistribution}` — one prior per SM parameter
  - `names::Vector{String}` — parameter names
  - Convenience constructor: `ParameterPrior(lower, upper; names)` wraps pairs into `Uniform` distributions
  - Box bounds derived via `_lowerBounds(prior)` / `_upperBounds(prior)` from distribution support

**Acceptance criteria:**
- `CMData(μ=..., σ=..., times=t)` and `CMData(mean=..., sd=..., times=t)` both construct successfully with default cm_param_set/condition labels.
- Supplying both `μ=` and `mean=` throws a descriptive `ArgumentError`.
- Mismatched `μ` / `σ` shapes throw a descriptive `ArgumentError`.
- `ConditionSpec(["control", "treated"])` stores 2 condition labels.

**Out of scope (v0):**
- Raw cell-level data (variable-length per time point) — defer to a future `CellTableCMData` subtype.

---

### Feature: SurrogateModel Types

**One-line description:** Abstract type hierarchy for surrogate models with ODE and analytical concrete subtypes.

**Priority:** Must-have

**Behavioral specification:**
- `abstract type AbstractSurrogateModel end`
- `ODESurrogateModel{F,Pre,Post} <: AbstractSurrogateModel`:
  - `ode_fn::F` — in-place ODE RHS: `f!(du, u, p, t)` (SciML convention)
  - `y0::Vector{Float64}` — initial conditions; TODO: extend to `Dict{String,Vector{Float64}}` for condition-specific ICs
  - `solver::Any` — ODE algorithm (e.g., `Tsit5()`); typed `Any` to avoid hard compile-time dependency
  - `output_variables::Union{Nothing,Vector{Int}}` — indices of state variables that correspond to observables; `nothing` means all state variables
  - `pre_processor::Pre` — `Union{Nothing,Function}` applied to inputs before evaluation
  - `post_processor::Post` — `Union{Nothing,Function}` applied to ODE output before returning predictions
  - `t0::Float64 = 0.0` — start of the ODE solve `tspan`; the state at `t0` is `y0`. Observations are returned at the requested `t` via `saveat`, independent of `t0`.
  - `abstol::Float64 = 1e-6`, `reltol::Float64 = 1e-3`
- `CustomSurrogateModel{F,Pre,Post} <: AbstractSurrogateModel`:
  - `fn::F` — surrogate evaluation function: `(t::Vector, p::Vector, condition) -> Matrix{Float64}` where rows are time points, columns are output variables. May be a closed-form solution, a numerical solve (e.g. a PDE method-of-lines integration), a lookup table, etc.; anything beyond `(t, p, condition)` (initial condition, mesh, solver settings) is captured in the function's closure.
  - `pre_processor::Pre`, `post_processor::Post`
  - `_evaluate` is implemented in the main package
- Internal dispatch: `_evaluate(sm::AbstractSurrogateModel, t, p, condition) -> Matrix{Float64}`
- ODE extension: `_evaluate` on `ODESurrogateModel` is implemented in `ext/SmoreBaseOrdinaryDiffEqExt.jl`; loading `using OrdinaryDiffEq` activates it. Calling without the extension loaded throws a descriptive error.

**Acceptance criteria:**
- `_evaluate(sm::CustomSurrogateModel, t, p, c)` calls `sm.fn(t, p_eff, c_eff)` with the **preprocessed** `(p, condition)` and returns a matrix.
- `_evaluate(sm::ODESurrogateModel, t, p, c)` solves the ODE from `t0` to `t[end]` (not from `t[1]`) and returns predictions at `t` via `saveat`. If the solve fails (a failure return code from blow-up, stiffness or too many steps at extreme parameters) or the ODE function throws a `DomainError` (for example `log` of a negative state), the predictions are all `Inf`, so the loss is `Inf` and fitting or profiling continues. Any other error from the ODE function is rethrown. A requested time before `t0` throws an `ArgumentError`, because the solver would drop it.
- `pre_processor` is applied before solve/evaluate (for both surrogate model types); `post_processor` is applied after. Signature: `(p, condition) -> (p_new, condition_new)`.

**Future (not in v0):**
- Allow `pre_processor` to also alter `y0` (not just `p`/`condition`) — e.g. a condition like "immunotherapy" that changes one compartment's initial value rather than (or in addition to) a parameter. Would require widening the `pre_processor` signature to `(p, condition, y0) -> (p_new, condition_new, y0_new)` for `ODESurrogateModel`. Scoped to `ODESurrogateModel` only, where the framework owns the solve and the initial condition; `CustomSurrogateModel` closures own their own initial condition and can branch on `condition` internally, so they need no framework-level `y0` seam.

---

### Feature: Loss Functions

**One-line description:** Pluggable loss functions for comparing SM predictions to CM data.

**Priority:** Must-have

**Behavioral specification:**
- `abstract type AbstractLoss end`
- `GaussianNLL <: AbstractLoss` — default; Gaussian negative log-likelihood:
  - If `Σ` is `nothing`: `NLL = 0.5 * sum((A_pred - μ)² / σ²) + 0.5 * sum(log(2π * σ²))`, computed in one column-major pass (times fastest, then variables) with no temporary arrays; the accumulator follows `A_pred`'s element type, so ForwardDiff `Dual`s pass through. `A_pred` must have the same size as the data's per-condition `[n_times × n_variables]` block — a mismatch throws `DimensionMismatch`.
  - If `Σ` is supplied: uses the full multivariate Gaussian NLL
- `CustomLoss{F} <: AbstractLoss` — user-supplied loss:
  - `fn::F` — called as `fn(A_pred, data_slice::AbstractCMDataSlice, condition_idx) -> Float64`
- Internal: `_computeLoss(loss, A_pred, data_slice::AbstractCMDataSlice, condition_idx) -> Float64`; dispatches on `AbstractCMDataSlice` — passing unsliced `CMData` is a type error.

**Acceptance criteria:**
- `_computeLoss(GaussianNLL(), A_pred, slice, 1)` returns a scalar, where `slice = _sliceCmParamSet(data, 1)`.
- On a `CMDataSlice` without covariance it is type-stable and allocation-free.
- `CustomLoss(fn)` where `fn` returns a scalar integrates transparently with `fitSurrogate`.

**Ruled out:**
- A separate `WeightedSSE` type — `GaussianNLL` (without the log-determinant term, or with constant `σ`) already covers this.

---

### Feature: SMFitProblem

**One-line description:** Bundle the surrogate model, data, prior, and loss into a single object passed across the pipeline.

**Priority:** Must-have

**Behavioral specification:**
- `SMFitProblem` — struct with fields `sm::AbstractSurrogateModel`, `data::AbstractCMData`, `prior::ParameterPrior`, `loss::AbstractLoss`
  - Keyword constructor: `SMFitProblem(sm, data, prior; loss = GaussianNLL())`
  - Validation: with `GaussianNLL` and a `CMData` without `Σ`, every `σ` must be positive and finite, else `ArgumentError` naming the offending entries (σ = 0 at e.g. t = 0, or `NaN` from a single replicate, would make the likelihood infinite/NaN). Other losses and `Σ`-carrying data are not checked.
- `_conditions(data::AbstractCMData) -> ConditionSpec` — derive experimental conditions from data
  - Default implementation: `ConditionSpec()` (single `"default"` condition)
  - `CMData` overrides with its `condition_labels` field
  - Custom `AbstractCMData` subtypes with multiple conditions must override this method
- `SMFitProblem` is passed to `fitSurrogate`, `quantifyUncertainty`, and `sampleSMPredictions` instead of threading `sm`, `data`, `prior`, `loss`, and `conditions` through each call

**Acceptance criteria:**
- `SMFitProblem(sm, data, prior)` stores `GaussianNLL()` as default loss.
- `SMFitProblem(sm, data, prior; loss = CustomLoss(fn))` stores the custom loss.
- `SMFitProblem` with `GaussianNLL` throws `ArgumentError` for any σ that is ≤ 0, `NaN`, or `Inf`; the same data with a `CustomLoss` constructs.
- `_conditions(data::CMData)` returns a `ConditionSpec` matching `data.condition_labels`.

---

### Feature: Surrogate Model Fitting

**One-line description:** Fit SM parameters to CM summary statistics for each cm_param_set.

**Priority:** Must-have

**Behavioral specification:**
- `fitSurrogate(problem::SMFitProblem, P0; executor, optimOptions) -> SMFitResult`
  - `problem::SMFitProblem` — bundles sm, data, prior, and loss; conditions derived from `problem.data`
  - `P0::AbstractMatrix` — initial parameter guesses `[n_cm_param_sets × n_sm_params]`
  - `P0::AbstractVector` — a single guess, broadcast to every cm_param_set's row (delegates to the matrix method)
  - `executor` — `:serial` (default), `:threads`, `:distributed`, or any callable
  - `optimOptions::NamedTuple = (;)` — forwarded to `Optimization.jl` `solve()`
- `fitSurrogate(problem::SMFitProblem; executor, optimOptions) -> SMFitResult`
  - No `P0`: defaults to `median.(problem.prior.distributions)`, broadcast to every cm_param_set (delegates to the `AbstractVector` method)
- Implementation: `Fminbox(LBFGS())` via `OptimizationOptimJL` + `ForwardDiff`; one optimizer call per cm_param_set
- `SMFitResult{T<:Real}`:
  - `parameters::Matrix{T}` — `[n_cm_param_sets × n_sm_params]`
  - `errors::Vector{T}` — objective value per cm_param_set
  - `initial_parameters::Matrix{T}`
  - `prior::ParameterPrior` — carries bounds and parameter names
  - `converged::BitVector`
  - `optim_results::Vector{Any}`

**Acceptance criteria:**
- Returns an `SMFitResult` with `parameters` in `[lb, ub]` for each cm_param_set.
- With `executor=:threads`, results are identical to `:serial` (modulo floating point).
- If a cm_param_set fails to converge, `converged[i] = false` and `parameters[i, :]` contains the best point found.
- `fitSurrogate(problem, P0::AbstractVector)` produces the same result as `fitSurrogate(problem, repeat(P0', n_cm_param_sets, 1))`.
- `fitSurrogate(problem)` (no `P0`) produces the same result as `fitSurrogate(problem, median.(problem.prior.distributions))`.

---

### Feature: UQ of SM Parameters

**One-line description:** Quantify uncertainty in fitted SM parameters via pluggable UQ methods.

**Priority:** Must-have

**Behavioral specification:**
- `abstract type AbstractUQMethod end`
- `ProfileLikelihood <: AbstractUQMethod`:
  - `n_points::Int = 50` — number of grid points per parameter profile; the constructor requires `n_points ≥ 2`, and profiling requires 3 when an MLE lies strictly inside its range (`ArgumentError` otherwise)
  - `confidence_level::Float64 = 0.95` — must be in (0, 1); `ArgumentError` otherwise
  - Fitted values outside the profile range (`bounds`) give an `ArgumentError` naming each parameter
  - Data with no time axis: the result's `times` is `nothing`, and `sampleSMPredictions` evaluates the SM with `t = nothing`, as fitting does
  - `bounds::Union{Nothing, ParameterPrior} = nothing` — profile range; defaults to `SMFitResult` bounds
- Public dispatch, `method` first (the extension point for future `AbstractUQMethod` subtypes — matches SmoreGSA's `_runSensitivity(method, ...)` convention):
  - `quantifyUncertainty(method::AbstractUQMethod, problem::SMFitProblem, fitResult; executor=:serial) -> Vector{ProfileLikelihoodResult}` — no index; profiles **all** cm_param_sets in `problem.data`, row-aligned. This is the default entry point.
  - `quantifyUncertainty(method::AbstractUQMethod, problem::SMFitProblem, fitResult, cm_param_set_index::Integer) -> ProfileLikelihoodResult` — single cm_param_set, opt-in.
  - `quantifyUncertainty(method::AbstractUQMethod, problem::SMFitProblem, fitResult, cm_param_set_indices::AbstractVector{<:Integer}; executor=:serial) -> Vector{ProfileLikelihoodResult}` — explicit subset/order; the no-arg form delegates here with `1:n_cm_param_sets(problem.data)`.
  - Each method has one fixed return type (no runtime branching on argument value within a method body). `executor` reuses `_resolveExecutor` from `fitting/parallel.jl` (`:serial`, `:threads`, `:distributed`, or a callable), since profiling many cm_param_sets at once is more expensive than fitting (`n_params × n_points` re-optimizations per cm_param_set).
  - **Breaking change from earlier versions:** the previous single-result-only signature `quantifyUncertainty(problem, fitResult, method; cm_param_set_index=1)` is replaced — argument order changes (`method` first) and the no-index call now returns a `Vector` (of length 1 when `problem.data` has a single cm_param_set) rather than a bare `ProfileLikelihoodResult`.
- No-`fitResult` overloads — mirror the three signatures above without `fitResult`, fitting internally first:
  - `quantifyUncertainty(method, problem::SMFitProblem; executor=:serial) -> Vector{ProfileLikelihoodResult}`
  - `quantifyUncertainty(method, problem::SMFitProblem, cm_param_set_index::Integer) -> ProfileLikelihoodResult`
  - `quantifyUncertainty(method, problem::SMFitProblem, cm_param_set_indices::AbstractVector{<:Integer}; executor=:serial) -> Vector{ProfileLikelihoodResult}`
  - Each fits only the requested cm_param_sets (default P0, i.e. prior medians, as `fitSurrogate` does), then profiles them; profiling one set costs one fit. With `executor`, each task fits its set and then profiles it.
  - The fitted values are kept in each `ProfileLikelihoodResult` (`parameters`, `log_likelihood`, `converged`).
- An index outside `1:n_cm_param_sets(problem.data)` gives an `ArgumentError`.

**Profile likelihood method:**
- For each SM parameter `θ_i`: sweep a grid of `n_points` values anchored at the MLE, fix `θ_i`, re-optimize all other parameters
  - Grid is split proportionally: `n_left` points from `lb_i` to `θ_i*` and `n_right` points from `θ_i*` to `ub_i`; `n_left + n_right - 1 = n_points` (MLE is shared)
  - Each half is scanned outward from the MLE (warm-starting from the previous point)
- Confidence interval by Wilks' theorem: `CI = {θ_i : PL(θ_i) ≥ L* − 0.5 × χ²₁,α}`
  - `L*` = log-likelihood at the MLE (from `fitResult`)
  - For 95% CI: threshold = `L* − 1.92`
  - If a bound is `NaN`, or both bounds exist and `ci_lower == ci_upper`, emit `@warn` naming the parameter and CI value (every occurrence, no `maxlog`): it signals a degenerate profile
  - `setDegenerateCIWarnings(enabled::Bool)` (exported) toggles these warnings globally and returns the previous setting
- `ProfileCurve{T<:Real}`:
  - `parameter_index::Int`, `parameter_name::String`
  - `profile_values::Vector{T}`, `log_likelihoods::Vector{T}`
  - `ci_lower::Union{Nothing,T}`, `ci_upper::Union{Nothing,T}`
  - `threshold::T`, `reference_ll::T`
- `ProfileLikelihoodResult{T<:Real} <: SMUQResult` — one cm_param_set, self-contained:
  - `cm_param_set_index::Int`
  - `parameters::Vector{T}` — the fitted SM parameters of this set
  - `initial_parameters::Vector{T}` — the starting values of this set's fit
  - `log_likelihood::T` — `L*` for this set
  - `converged::Bool`
  - `prior::ParameterPrior`
  - `profiles::Vector{ProfileCurve{T}}`
  - `times::Union{Nothing,Vector{T}}`
  - `method::ProfileLikelihood` — the settings `quantifyUncertainty` was called with, so a result records what produced it (downstream, SmoreFit's posterior reads both the data-side and the CM-side profile settings from here). It is required, so a result assembled by hand passes its settings too.

- `const ProfileLikelihoodCollection = AbstractVector{<:ProfileLikelihoodResult}` — an alias to shorten signatures, not a type of its own; several sets come back as a plain `Vector`, in the requested order.
  - `cmParamSetIndices(uq) -> Vector{Int}` and `fittedParameters(uq) -> Matrix` (`[length(uq) × n_sm_params]`), both in the order of `uq`.
- **Breaking change (v0.6):** `ProfileLikelihoodResult` no longer holds the whole `SMFitResult` (`fit_result`); `.fit_result.prior` → `.prior`, `.fit_result.parameters[i, :]` → `.parameters`.

**Acceptance criteria:**
- For a well-identified parameter, `ci_lower < fitted_value < ci_upper`.
- For an unidentifiable parameter (flat likelihood), `ci_lower` and/or `ci_upper` is `nothing`.
- The MLE value is always a grid point; its profile LL matches `reference_ll` to optimizer tolerance.
- `quantifyUncertainty(method, problem, fitResult)` (no index) returns a `Vector` with one `ProfileLikelihoodResult` per cm_param_set in `problem.data`, in order; `fittedParameters` of it equals `fitResult.parameters`.
- Every returned result has `result.method === method`.
- `quantifyUncertainty(method, problem, fitResult, i)` equals the `i`-th entry of the all-cm_param_sets call.
- `quantifyUncertainty(method, problem)` (no `fitResult`) equals `quantifyUncertainty(method, problem, fitSurrogate(problem))`; likewise for the `cm_param_set_index` and `cm_param_set_indices` no-`fitResult` overloads against their `fitResult`-taking counterparts, which fit only the requested sets.

**Future (not in v0):**
- Adaptive profile grid that expands toward the CI boundary.
- `Bootstrap <: AbstractUQMethod`, `MCMC <: AbstractUQMethod`.

---

### Feature: CM Sample

**One-line description:** Container for a set of cm_param_sets at which SM UQ results are known, consumed by SmoreGSA's sensitivity analysis and SmoreFit's posterior inference.

**Priority:** Must-have

**Behavioral specification:**
- `abstract type AbstractCMSample end`
- `GridCMSample <: AbstractCMSample`:
  - `params::Matrix{Float64}` — `[n_cm_param_sets × n_cm_params]`; rows must form the Cartesian product of unique sorted values in each column
  - `axes::Vector{Vector{Float64}}` — sorted unique values along each CM dimension
  - `names::Vector{String}` — CM parameter names, one per column of `params`; if not supplied via the keyword constructor, auto-generated as `"cm_1", "cm_2", ...`
- `ScatteredCMSample <: AbstractCMSample`:
  - `params::Matrix{Float64}` — arbitrary (non-grid) CM parameter points
  - `names::Vector{String}` — same convention as `GridCMSample`
- `CMSample(params::AbstractMatrix; names=nothing) -> AbstractCMSample` — convenience factory: builds a `GridCMSample` if the rows form a regular grid, else falls back to `ScatteredCMSample` (reported via `@info`)
- Carrying `names` here means downstream consumers that only need CM parameter labels (e.g. SmoreFit's `buildPosterior`) don't need a separate `ParameterPrior` just for naming — that's now redundant unless the consumer also needs distributions (e.g. SmoreGSA's `runSensitivity`, which uses `cm_prior` for inverse-CDF sampling, not just names).
- `GridCMSample(axes::AbstractVector{<:Real}...; names=nothing) -> GridCMSample` — build directly from per-dimension value vectors instead of a pre-built matrix:
  - Each positional argument is the set of values used for one CM parameter; `params` is constructed as their Cartesian product (one row per combination, first axis varying fastest)
  - Each vector must contain unique values (`ArgumentError` otherwise) — this is the only validation needed, since a Cartesian product of vectors is a grid by construction; no grid-shape check like the matrix constructor's
  - Vectors need not be pre-sorted; `axes` stores each sorted
  - At least one axis vector is required; `GridCMSample()` throws `ArgumentError` rather than
    silently producing a degenerate 1×0 sample

**Acceptance criteria:**
- `GridCMSample(params)` / `ScatteredCMSample(params)` without `names` auto-generate `"cm_1", ..., "cm_n"`.
- `GridCMSample(params; names=["cm_a","cm_b"])` stores the supplied names; length must match `size(params, 2)`.
- `CMSample(params; names=...)` threads `names` through to whichever concrete type it constructs.

**CI bound interpolation (internal, used by SmoreFit and SmoreGSA):**
- `_buildBoundsInterpolant(layout, lb_table, ub_table, method::AbstractCIInterpolator) -> get_bounds`, where `get_bounds(θ_CM) -> (lb, ub)`. Implemented for `GridCMSample + LinearCIInterp` (n-linear); other combinations error.
- For that combination `get_bounds` is a `CIBoundsInterpolant <: Function`: a named callable holding the per-SM-parameter interpolants, so results that store it (SmoreFit's `CMPosteriorResult`) save and load with JLD2 under a stable type name.
- `GridCMSample([1.0, 2.0], [0.1, 0.2])` matches `GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2])`: the same `axes`, default `names`, and set of rows. The row order differs, because the axes constructor varies the first axis fastest.
- A vector with a repeated value (e.g. `[1.0, 1.0, 2.0]`) throws `ArgumentError`.
- `GridCMSample()` (no axis vectors) throws `ArgumentError`.

---

### Feature: SM Prediction Sampling

**One-line description:** LHS-based Monte Carlo sampling of SM predictions within the UQ-defined parameter region.

**Priority:** Should-have

**Behavioral specification:**
- `sampleSMPredictions(problem::SMFitProblem, uqResult; nSamples, rng) -> SampledPredictions`
  - Samples SM parameters uniformly within the profile-likelihood CI region using LHS (`QuasiMonteCarlo.jl`)
  - Evaluates the SM at each sampled parameter vector; conditions derived from `problem.data`
- `SampledPredictions`:
  - Stores parameter samples, prediction trajectories, and `times` (for standalone plotting)
- This is Monte Carlo propagation of SM parameter uncertainty to output uncertainty — **not** a sensitivity analysis method.

**Acceptance criteria:**
- All sampled parameters lie within the CI bounds from `uqResult`.
- Prediction array has shape `[nSamples × n_times × n_outputs]`.

---

### Feature: Pipeline Persistence (Nextflow-compatible)

**One-line description:** Optional disk serialization of each pipeline step's output.

**Priority:** Should-have

**Motivation:**
Making each step able to write its result to disk and read it back enables Nextflow integration, resumable pipelines, and result sharing.

**Behavioral specification:**
- Each major result type (`CMData`, `SMFitResult`, `ProfileLikelihoodResult`, `SampledPredictions`) must be serializable to and from a standard on-disk format.
- Default format: **HDF5** (`.h5`) via `HDF5.jl` for language-agnostic interop.
- Each pipeline function gains a `save_path::Union{Nothing,AbstractString} = nothing` keyword. When non-`nothing`, the result is written to that path before being returned.
- A symmetric `load_*` function (e.g., `loadSMFitResult(path)`) reads the file and reconstructs the struct.
- Extensibility: `AbstractSerializer` interface for alternate backends (JLD2, Arrow, etc.).

**Acceptance criteria:**
- Round-trip reproduces the result struct exactly (field-by-field equality).
- `save_path = nothing` leaves behavior unchanged.
- HDF5 files are self-describing: dataset names match field names; metadata stored as attributes.

**Out of scope (v0):**
- Streaming / incremental writes during optimization.
- Automatic dependency tracking between files.

---

### Feature: Plotting (RecipesBase extension)

**One-line description:** Plot recipes for every SmoreBase result type via the Plots/RecipesBase backend; Makie users build their own figures from the result types.

**Priority:** Should-have

**Behavioral specification:**

`RecipesBase` is a weak dependency. The Plots extension (`SmoreBasePlotsExt`) activates when `RecipesBase` is loaded.

There is **no Makie extension**. Shipping opinionated `Makie.plot(r) -> Figure` methods conflicted with the composability Makie users expect (they could not customize legend, scale, limits, or layout without reaching into `fig.content`), and the methods duplicated domain knowledge the Plots recipes already encode without adding capability — Makie's rendering, interactivity, and layout power are available to users with or without an extension. Instead, the result types expose their data and `docs/src/ext/plotting.md` shows Makie users how to build each figure directly.

`SMFitPlot` is a plain wrapper struct defined in the main package (not an extension) so the Plots extension can dispatch on it.

| Type | Usage | What it shows |
|------|-------|---------------|
| `SMFitPlot` | `plot(SMFitPlot(sm, data, fit))` | SM fit line overlaid on CM data ± σ; one subplot per output variable |
| `SMFitResult` | `plot(fit_result)` | Fitted parameter values per cm_param_set, colored by convergence; one subplot per SM parameter |
| `ProfileLikelihoodResult` / `ProfileCurve` | `plot(uq_result)` | Profile LL curves with CI threshold, MLE, and CI bound vlines; one subplot per SM parameter |
| `SampledPredictions` | `plot(sampled_preds)` | Quantile ribbon (default 5th–95th) + median line; one subplot per output variable |

**Custom attributes:**
- `band_quantile::Float64 = 0.9` on `SampledPredictions`
- `cm_param_set_index::Int = 1`, `condition_index::Int = 1` on `SMFitPlot`
- Colorblind-friendly default colors: `#0072B2` (converged) / `#D55E00` (not converged)

**Attributes passed to `plot`:** every Plots.jl attribute passed to `plot` takes precedence over the recipe's default (titles, labels, colors, line widths and styles, the band's `fillalpha`, the layout). The recipes force only the data of each series (including `yerror` and `ribbon`), the subplot of each series, and the series type of the threshold, fitted-value and CI lines (`:hline`, `:vline`). Series order is fixed and documented, so row-matrix attributes line up: `SMFitPlot` per panel SM line then CM data; `SMFitResult` per panel converged then not converged (a series with no points is left out); `ProfileCurve` profile, threshold, fitted value, lower CI end, upper CI end (CI ends only when bounded), panels in order for `ProfileLikelihoodResult`; `SampledPredictions` one series per panel. A series that is out of the legend by default (panels after the first of `SMFitResult`, the upper CI end) gets the caller's label only when `label` is a row matrix with an entry for it.

**Testing:**
- `RecipesBase.apply_recipe(Dict{Symbol,Any}(), obj)` exercises each recipe without a backend
- Attributes put in that dictionary must reach every series in place of the recipe's defaults

**Acceptance criteria:**
- All `apply_recipe` calls return non-empty results without errors.
- A title, label, line width, color and `fillalpha` passed to `plot` win over the recipe's defaults; with none passed, the figures look as specified above.
- Loading SmoreBase without any plotting backend does not error.
- `docs/src/ext/plotting.md` documents the Plots recipes and states there is no Makie extension (result types expose public fields for users who build their own).

---

### Feature: CMData from PhysiCellModelManager (PCMM extension)

**One-line description:** Build `CMData`, and the matching `CMSample` of CM parameters, directly from PhysiCellModelManager.jl simulation output.

**Priority:** Should-have

**Behavioral specification:**
- `PhysiCellModelManager` is a weak dependency; `SmoreBasePhysiCellModelManagerExt` activates on `using PhysiCellModelManager`. All PCMM-specific code lives in the extension: it adds methods to the existing `CMData` and `CMSample` functions and nothing to `src/`.
- `CMData(T; cell_types=:all, include_dead=false, time_unit=:min, obs_times=nothing, time_tol=1e-6)` accepts:
  - `Sampling`, `Trial`, or `PCMMOutput` — one CM parameter set per monad (deduplicated);
  - `AbstractVector{<:Monad}` — one CM parameter set per monad;
  - `Monad` — one CM parameter set from its replicates;
  - `AbstractVector{<:Simulation}` — one CM parameter set; all simulations must belong to one monad (`ArgumentError` otherwise);
  - `Simulation` — one CM parameter set from a single run.
- Output shape `[n_times × n_cell_types × 1 × n_cm_param_sets]`; μ = replicate mean, σ = sample SD of the population count (`NaN` for a single replicate; 0 is kept).
- Parameter sets are ordered as PCMM's `monadsTable` sorts the monads (by every varied parameter, first column primary); labels `"name=value, …"`, falling back to `"monad<id>"`.
- `CMSample(T)` for `Sampling`/`Trial`/`PCMMOutput`/`Vector{Monad}` returns the numeric varied parameters as `[n_monads × n_varied]`, rows in the same order as `CMData(T)`'s parameter sets, columns named by PCMM short names (a grid gives a `GridCMSample`). `ArgumentError` for a single monad/simulation or when nothing numeric varies.
- `cell_types`: `:all` (sorted names), a name, or a vector of names → CMData variables in that order; an unknown name errors listing the available ones. All simulations must have the same cell types.
- `time_unit` (default `:min`, PhysiCell's native unit; also `:s`, `:h`, `:d`, `:w`, `:mo`, `:y`, matching PCMM's plotting symbols) sets the unit of `times` and `obs_times`.
- `obs_times` selects save times, matched within `time_tol`; a missing time or an empty `obs_times` errors. Order and duplicates are left to the user.
- Replicates must share save times; all parameter sets must share (selected) times.

**Core change:** zero/`NaN` σ are left in the data; `SMFitProblem` rejects them under `GaussianNLL` (see Feature: SMFitProblem).

**Acceptance criteria:**
- Extension tests (PCMM loaded, no PhysiCell project) cover aggregation, cell-type selection, time units, `obs_times`, single-replicate NaN σ, and every error path. They live in `test/pcmm/` with their own environment and run in their own CI job, so PCMM's dependencies do not constrain the versions the main test suite resolves.
- On a real PCMM grid sampling, the result matches the hand-built CMData from the project script it replaces.

**Out of scope (deferred):**
- An "individual runs" mode (fit to each replicate instead of mean ± SD); needs a replicate-axis `AbstractCMData` subtype and a matching loss in core — separate feature.
- Substrate or other non-population observables; multiple conditions (each call yields one condition).

---

## Ruled Out / Deferred

- **Raw cell-level CM data in `CMData`**: defer to a future `CellTableCMData` subtype.
- **Separate `WeightedSSE` loss type**: `GaussianNLL` subsumes it.
- **Full `OrdinaryDiffEq` as a direct dependency**: weak dep to keep the package lean.
