# Apply the inverse CDF of a profile LL curve to a vector of pre-drawn u-values in [0,1].
# Builds a trapezoid-rule CDF from exp(ll) weights, then inverts by piecewise-linear
# interpolation. Separating CDF application from u-value generation lets the caller use
# any sampling scheme (iid, Sobol, LHS) for the unit-hypercube points.
function _applyProfileInverseCDF(
    profile_values  :: AbstractVector,
    log_likelihoods :: AbstractVector,
    u_values        :: AbstractVector,
)
    xs = profile_values
    w  = exp.(log_likelihoods .- maximum(log_likelihoods))

    m   = length(xs)
    cdf = Vector{Float64}(undef, m)
    cdf[1] = 0.0
    for i in 2:m
        cdf[i] = cdf[i-1] + 0.5 * (w[i-1] + w[i]) * (xs[i] - xs[i-1])
    end
    cdf ./= cdf[end]

    samples = Vector{Float64}(undef, length(u_values))
    for k in eachindex(u_values)
        u = u_values[k]
        i = searchsortedlast(cdf, u)
        i = clamp(i, 1, m - 1)
        Δc = cdf[i+1] - cdf[i]
        t  = Δc < eps(Float64) ? 0.0 : (u - cdf[i]) / Δc
        samples[k] = xs[i] + t * (xs[i+1] - xs[i])
    end
    return samples
end

# ── SM parameter sampling ──────────────────────────────────────────────────────
#
# `sampleSMParameters` is the public, per-UQ-result extension point: it maps an
# `SMUQResult` to a matrix of drawn SM-parameter vectors [n_sm_params × nSamples].
# `sampleSMPredictions` calls it, so adding a method here is all a new UQ result
# type needs in order to flow through the prediction-sampling stage.
#
# Profile draws go through `_sampleFromProfiles`, which samples each parameter independently
# from its marginal profile curve. `sampleSMParametersInBounds` covers the uniform-box case
# (a flat profile reduces the inverse-CDF draw to the affine map onto [lb, ub]) in closed
# form; both share `_sobolUnit` for the underlying low-discrepancy points.

# Shared unit-hypercube point generator: a [n_params × nSamples] low-discrepancy Sobol
# grid in [0,1] with a per-dimension Cranley-Patterson shift. Both the profile sampler
# and the bounds sampler draw from this, so they consume the RNG identically.
function _sobolUnit(n_params::Int, nSamples::Int, rng::AbstractRNG)
    U     = QuasiMonteCarlo.sample(nSamples, zeros(n_params), ones(n_params), SobolSample())
    shift = rand(rng, n_params)           # Cranley-Patterson shift: one uniform offset per dimension
    return mod.(U .+ shift, 1.0)         # wrap to [0,1] — preserves low-discrepancy structure
end

# Core sampler: draw [n_sm_params × nSamples] from a set of marginal profile curves.
# Each parameter is drawn independently from its profile-LL-weighted marginal via
# piecewise-linear inverse-CDF sampling, driven by the shared Sobol points.
function _sampleFromProfiles(
    profiles::AbstractVector{<:ProfileCurve},
    nSamples::Int,
    rng::AbstractRNG,
)
    n_params = length(profiles)
    U        = _sobolUnit(n_params, nSamples, rng)

    params = Matrix{Float64}(undef, n_params, nSamples)
    for (i, pc) in enumerate(profiles)
        params[i, :] = _applyProfileInverseCDF(pc.profile_values, pc.log_likelihoods, U[i, :])
    end
    return params
end

"""
    sampleSMParameters(uqResult::SMUQResult; nSamples = 100, rng = Random.default_rng()) -> Matrix

Draw surrogate model (SM) parameter vectors from an uncertainty quantification result. Returns
a matrix `[n_sm_params × nSamples]`, one column per draw.

For a [`ProfileLikelihoodResult`](@ref), each SM parameter is drawn independently of the others
from its own profile, over the whole profiled range: each interval between neighboring profile
values gets a probability proportional to the trapezoid-rule integral of `exp(log-likelihood)`
over it, and draws are uniform within an interval. Draws are therefore not
confined to the confidence interval (CI), and correlations between SM parameters are not
reproduced. The draws come from a Sobol sequence with a random shift, so they cover the range
more evenly than independent random numbers would.

# Keyword arguments
- `nSamples::Int` — number of parameter vectors to draw (default 100)
- `rng` — random number generator for the shift (default `Random.default_rng()`); pass a seeded
  generator for reproducible draws

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, 1);

julia> draws = sampleSMParameters(uq; nSamples = 64);

julia> size(draws)
(2, 64)

julia> all(0.01 .<= draws[1, :] .<= 2.0)   # r stays within the profiled range
true
```

# Extended help

## Developer notes

This function is the hook for a custom UQ method: for `MyResult <: SMUQResult`, define
`SmoreBase.sampleSMParameters(r::MyResult; nSamples, rng)` and
[`sampleSMPredictions`](@ref) works with it. Without a method, the call throws an
`ArgumentError`. The profile sampler is `_sampleFromProfiles` in `src/sampling.jl`
(piecewise-linear inverse CDF from a trapezoid rule, driven by Sobol points with a
Cranley-Patterson shift).
"""
function sampleSMParameters(
    uq::SMUQResult;
    nSamples::Int=100,
    rng::AbstractRNG=Random.default_rng(),
)
    throw(ArgumentError(
        "No `sampleSMParameters` method is defined for $(typeof(uq)). " *
        "Define `SmoreBase.sampleSMParameters(r::MyResult; nSamples, rng)` for your custom `MyResult <: SMUQResult`."
    ))
end

sampleSMParameters(
    uq::ProfileLikelihoodResult;
    nSamples::Int    = 100,
    rng::AbstractRNG = Random.default_rng(),
) = _sampleFromProfiles(uq.profiles, nSamples, rng)

"""
    _predictionTimes(uqResult::SMUQResult) -> Vector

Return the time grid on which [`sampleSMPredictions`](@ref) evaluates the surrogate model (SM)
for `uqResult`. The default returns the `times` field of the result, and throws an
`ArgumentError` if there is none. A custom `SMUQResult` subtype without a `times` field adds a
method.
"""
function _predictionTimes(uqResult::SMUQResult)
    if hasproperty(uqResult, :times)
        return getproperty(uqResult, :times)
    end
    throw(ArgumentError(
        "UQ result $(typeof(uqResult)) must provide a `times` field or overload `_predictionTimes(::$(typeof(uqResult)))`."
    ))
end

"""
    sampleSMParametersInBounds(lb, ub; nSamples = 100, rng = Random.default_rng()) -> Matrix

Draw `nSamples` surrogate model (SM) parameter vectors uniformly within the box whose lower
ends are `lb` and upper ends are `ub`. Returns a matrix `[n_sm_params × nSamples]`, one column
per draw.

Use it to sample within a box of confidence interval (CI) ends, for example ends interpolated
between CM parameter sets; SmoreGSA.jl does this. The draws come from the same shifted Sobol
sequence as [`sampleSMParameters`](@ref).

`lb` and `ub` must have the same length, every `lb[i]` must be at most `ub[i]`, and `nSamples`
must be at least 1; otherwise an `ArgumentError` is thrown.

# Keyword arguments
- `nSamples::Int` — number of parameter vectors to draw (default 100)
- `rng` — random number generator for the shift (default `Random.default_rng()`)

# Example
```jldoctest
julia> draws = sampleSMParametersInBounds([0.3, 3.0], [0.9, 5.0]; nSamples = 8);

julia> size(draws)
(2, 8)

julia> all(0.3 .<= draws[1, :] .<= 0.9) && all(3.0 .<= draws[2, :] .<= 5.0)
true
```

# Extended help

## Developer notes

For anyone changing the sampler: this is the flat-profile case of `sampleSMParameters` in
closed form, `lb + u·(ub − lb)`: it shares `_sobolUnit` with the profile sampler, uses the
random number generator in the same way, and builds no curve objects. The tests assert that the
result is bit-identical to sending flat profiles through the profile sampler.
"""
function sampleSMParametersInBounds(
    lb::AbstractVector,
    ub::AbstractVector;
    nSamples::Int    = 100,
    rng::AbstractRNG = Random.default_rng(),
)
    nSamples >= 1 || throw(ArgumentError("nSamples must be >= 1 (got $nSamples)."))
    length(lb) == length(ub) ||
        throw(ArgumentError("lb and ub must have the same length (got $(length(lb)) and $(length(ub)))."))
    all(lb .<= ub) ||
        throw(ArgumentError("each lb[i] must be <= ub[i]; an interpolated CI box may have crossed."))
    U = _sobolUnit(length(lb), nSamples, rng)
    return lb .+ U .* (ub .- lb)         # closed form of the flat-profile inverse CDF
end

"""
    sampleSMPredictions(problem, uqResult; nSamples = 100, rng = Random.default_rng()) -> SampledPredictions

Propagate the uncertainty of the surrogate model (SM) parameters to the SM's predictions: draw
`nSamples` SM parameter vectors from `uqResult` with [`sampleSMParameters`](@ref) and evaluate
the SM at each of them.

The SM is evaluated on the time grid stored in `uqResult`, under the first condition of the
data only.

# Arguments
- `problem::SMFitProblem` — the problem the result belongs to (its SM and data are used)
- `uqResult::SMUQResult` — one result of [`quantifyUncertainty`](@ref), that is, the result of
  one CM parameter set (an element of the vector that the no-index form returns)

# Keyword arguments
- `nSamples::Int` — number of parameter vectors to draw (default 100, at least 1)
- `rng` — random number generator (default `Random.default_rng()`)

# Returns
A [`SampledPredictions`](@ref) with:
- `parameters` — `[n_sm_params × nSamples]`
- `predictions` — `[n_times × n_variables × nSamples]`
- `times` — the time grid used for evaluation (from the UQ result)

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, 1);

julia> samples = sampleSMPredictions(problem, uq; nSamples = 200);

julia> size(samples.parameters), size(samples.predictions)
((2, 200), (11, 1, 200))

julia> samples.times == t
true
```

# Extended help

## Developer notes

For anyone writing a custom UQ result type: any `SMUQResult` subtype works if it has a
`sampleSMParameters` method and either a `times` field or a method of the internal
`SmoreBase._predictionTimes`.
"""
function sampleSMPredictions(
    problem::SMFitProblem,
    uqResult::SMUQResult;
    nSamples::Int    = 100,
    rng::AbstractRNG = Random.default_rng(),
)
    nSamples >= 1 || throw(ArgumentError("nSamples must be >= 1 (got $nSamples)."))
    params = sampleSMParameters(uqResult; nSamples = nSamples, rng = rng)

    # Evaluate SM at each sample (first condition only in v0)
    times      = _predictionTimes(uqResult)
    cond_label = _conditions(problem.data)[1]
    A_test     = _evaluate(problem.sm, times, params[:, 1], cond_label)
    n_t, n_out = size(A_test)

    preds = Array{Float64,3}(undef, n_t, n_out, nSamples)
    preds[:, :, 1] = A_test
    for s in 2:nSamples
        preds[:, :, s] = _evaluate(problem.sm, times, params[:, s], cond_label)
    end

    return SampledPredictions{Float64}(params, preds, times)
end
