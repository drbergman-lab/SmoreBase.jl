"""
    SMUQResult

Abstract supertype of the results of [`quantifyUncertainty`](@ref).
[`ProfileLikelihoodResult`](@ref) is the concrete type that [`ProfileLikelihood`](@ref) gives.
[`sampleSMParameters`](@ref) accepts any subtype for which a `sampleSMParameters` method exists.
[`sampleSMPredictions`](@ref) also needs the time grid: a `times` field, or a
`SmoreBase._predictionTimes` method for the subtype.

# Example
```jldoctest
julia> ProfileLikelihoodResult <: SMUQResult
true
```
"""
abstract type SMUQResult end

"""
    SMFitResult{T<:Real}

What [`fitSurrogate`](@ref) returns: the fitted surrogate model (SM) parameters of every CM
parameter set. Row `i` of each field belongs to CM parameter set `i` of the data.

# Fields
- `parameters` — fitted SM parameters `[n_cm_param_sets × n_sm_params]`, columns in the order of
  `prior.names`
- `errors` — value of the objective (the loss summed over conditions) at the fitted parameters,
  one per CM parameter set. With [`GaussianNLL`](@ref) the log-likelihood at the fit is
  `-errors[i]`
- `initial_parameters` — the starting values used, `[n_cm_param_sets × n_sm_params]`
- `prior` — the [`ParameterPrior`](@ref) of the problem (prior range and parameter names)
- `converged` — one flag per CM parameter set: `true` when the final objective value is finite
  (neither `NaN` nor infinite). The optimizer's own return code is `optim_results[i].retcode`
- `optim_results` — the solution object that Optimization.jl returned for each CM parameter set

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> fit = fitSurrogate(SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior));

julia> size(fit.parameters), fit.converged, fit.prior.names
((1, 2), Bool[1], ["r", "K"])
```
"""
struct SMFitResult{T<:Real}
    parameters::Matrix{T}
    errors::Vector{T}
    initial_parameters::Matrix{T}
    prior::ParameterPrior
    converged::BitVector
    optim_results::Vector{Any}
end

"""
    ProfileCurve{T<:Real}

The profile likelihood of one surrogate model (SM) parameter for one CM parameter set, with its
confidence interval (CI). A [`ProfileLikelihoodResult`](@ref) holds one per SM parameter in its
`profiles` field. How the values are laid out and how the CI ends are found is described under
[`ProfileLikelihood`](@ref).

# Fields
- `parameter_index` — index of the profiled parameter
- `parameter_name` — its name, from the prior
- `profile_values` — the values at which the parameter was fixed, in increasing order; the
  fitted value is one of them
- `log_likelihoods` — profile log-likelihood at each profile value (the negative of the
  re-optimized objective)
- `optimal_parameters` — full parameter vector at each profile value `[n_points × n_params]`;
  row `j` has the profiled parameter at `profile_values[j]` and all other parameters at their
  re-optimized values
- `ci_lower`, `ci_upper` — the two ends of the CI. `nothing` marks an open side: the profile
  does not cross the threshold on that side within the profiled range. A number marks a bounded
  side
- `threshold` — `L* − 0.5 × χ²₁,α`
- `reference_ll` — `L*`, the log-likelihood at the fitted parameters (`-fit.errors[i]`)

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, 1);

julia> curve = uq.profiles[1];

julia> curve.parameter_name, length(curve.profile_values), size(curve.optimal_parameters)
("r", 21, (21, 2))

julia> curve.ci_lower < 0.6 < curve.ci_upper
true

julia> round(curve.reference_ll - curve.threshold; digits = 2)
1.92
```
"""
struct ProfileCurve{T<:Real}
    parameter_index::Int
    parameter_name::String
    profile_values::Vector{T}
    log_likelihoods::Vector{T}
    optimal_parameters::Matrix{T}
    ci_lower::Union{Nothing,T}
    ci_upper::Union{Nothing,T}
    threshold::T
    reference_ll::T
end

"""
    ProfileLikelihoodResult{T<:Real} <: SMUQResult

What [`quantifyUncertainty`](@ref) returns for one CM parameter set with the
[`ProfileLikelihood`](@ref) method: the fitted surrogate model (SM) parameters of that set, and
one profile and confidence interval (CI) per SM parameter around them.

A result stands alone: it holds the fit of its own CM parameter set, not the fit of the others.
Several results come back together as a [`ProfileLikelihoodResults`](@ref).

# Fields
- `cm_param_set_index` — which CM parameter set of the data this result is for
- `parameters` — the fitted SM parameters of that set, in the order of the prior's names. Every
  profile is built around them
- `log_likelihood` — the log-likelihood at `parameters`; the CI threshold is measured from it
- `converged` — whether the fit of this set ended at a finite objective
- `prior` — the [`ParameterPrior`](@ref) of the fit
- `profiles` — one [`ProfileCurve`](@ref) per SM parameter, in the order of the prior's names
- `times` — the data's time grid (used by [`sampleSMPredictions`](@ref)); `nothing` when the
  data has no time axis
- `method` — the `ProfileLikelihood` settings that produced these profiles (`n_points`,
  `confidence_level`, `bounds`), as passed to `quantifyUncertainty`; required, so a result
  built by hand must supply the settings too

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> result = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, 1);

julia> result isa ProfileLikelihoodResult
true

julia> [curve.parameter_name for curve in result.profiles]
2-element Vector{String}:
 "r"
 "K"

julia> result.cm_param_set_index, round.(result.parameters; digits = 2), result.method.n_points
(1, [0.6, 4.0], 21)
```
"""
struct ProfileLikelihoodResult{T<:Real} <: SMUQResult
    cm_param_set_index::Int
    parameters::Vector{T}
    log_likelihood::T
    converged::Bool
    prior::ParameterPrior
    profiles::Vector{ProfileCurve{T}}
    times::Union{Nothing,Vector{T}}
    method::ProfileLikelihood
end

function Base.show(io::IO, r::ProfileLikelihoodResult)
    print(io, "ProfileLikelihoodResult(CM parameter set ", r.cm_param_set_index, ", ",
          length(r.profiles), " profiles)")
end

"""
    ProfileLikelihoodResults{T<:Real} <: AbstractVector{ProfileLikelihoodResult{T}}

What [`quantifyUncertainty`](@ref) returns for several CM parameter sets with the
[`ProfileLikelihood`](@ref) method: one [`ProfileLikelihoodResult`](@ref) per CM parameter set,
in the order the sets were asked for.

It is a vector: index it, loop over it, or broadcast over it as over a
`Vector{ProfileLikelihoodResult}`. Position `k` is the `k`-th set asked for, which is CM
parameter set `k` only when every set was profiled; each element's `cm_param_set_index` says
which set it is, and [`cmParamSetIndices`](@ref) lists them all.

# Fields
- `results` — the `Vector{ProfileLikelihoodResult{T}}`

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = hcat(logistic(t, [0.4, 4.0], "c1"), logistic(t, [0.6, 4.0], "c1")),
                     sd = fill(0.05, length(t), 2), times = t, cm_param_sets = 2);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, [2, 1]);

julia> uq isa ProfileLikelihoodResults, length(uq)
(true, 2)

julia> cmParamSetIndices(uq)
2-element Vector{Int64}:
 2
 1

julia> round.(fittedParameters(uq); digits = 2)   # one row per element, in the order of uq
2×2 Matrix{Float64}:
 0.6  4.0
 0.4  4.0
```
"""
struct ProfileLikelihoodResults{T<:Real} <: AbstractVector{ProfileLikelihoodResult{T}}
    results::Vector{ProfileLikelihoodResult{T}}
end

Base.size(r::ProfileLikelihoodResults) = size(r.results)
Base.IndexStyle(::Type{<:ProfileLikelihoodResults}) = IndexLinear()
Base.getindex(r::ProfileLikelihoodResults, i::Int) = r.results[i]
Base.getindex(r::ProfileLikelihoodResults, I::AbstractVector{<:Integer}) =
    ProfileLikelihoodResults(r.results[I])

"""
    cmParamSetIndices(uq::ProfileLikelihoodResults) -> Vector{Int}

The CM parameter set of each element of `uq`, in the order of `uq`.

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = hcat(logistic(t, [0.4, 4.0], "c1"), logistic(t, [0.6, 4.0], "c1")),
                     sd = fill(0.05, length(t), 2), times = t, cm_param_sets = 2);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data,
                              ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]));

julia> cmParamSetIndices(quantifyUncertainty(ProfileLikelihood(n_points = 11), problem))
2-element Vector{Int64}:
 1
 2
```
"""
cmParamSetIndices(uq::ProfileLikelihoodResults) = [r.cm_param_set_index for r in uq]

"""
    fittedParameters(uq::ProfileLikelihoodResults) -> Matrix

The fitted SM parameters of each element of `uq`, one row per element in the order of `uq`
(`[length(uq) × n_sm_params]`). When every CM parameter set was profiled, row `i` is CM
parameter set `i`, the layout of `SMFitResult.parameters`.

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = hcat(logistic(t, [0.4, 4.0], "c1"), logistic(t, [0.6, 4.0], "c1")),
                     sd = fill(0.05, length(t), 2), times = t, cm_param_sets = 2);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data,
                              ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]));

julia> round.(fittedParameters(quantifyUncertainty(ProfileLikelihood(n_points = 11), problem)); digits = 2)
2×2 Matrix{Float64}:
 0.4  4.0
 0.6  4.0
```
"""
fittedParameters(uq::ProfileLikelihoodResults) =
    permutedims(reduce(hcat, (r.parameters for r in uq)))

"""
    SampledPredictions{T<:Real}

What [`sampleSMPredictions`](@ref) returns: surrogate model (SM) parameter vectors drawn from an
uncertainty quantification result, and the SM prediction at each of them.

The sample index is the last dimension of both arrays.

# Fields
- `parameters` — sampled SM parameters `[n_sm_params × nSamples]`
- `predictions` — SM predictions `[n_times × n_variables × nSamples]`, for the first condition
  of the data
- `times` — time grid at which the SM was evaluated

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, 1);

julia> samples = sampleSMPredictions(problem, uq; nSamples = 50);

julia> samples isa SampledPredictions
true

julia> size(samples.parameters), size(samples.predictions), samples.times == t
((2, 50), (11, 1, 50), true)
```
"""
struct SampledPredictions{T<:Real}
    parameters::Matrix{T}
    predictions::Array{T,3}
    times::Union{Nothing,Vector{T}}
end
