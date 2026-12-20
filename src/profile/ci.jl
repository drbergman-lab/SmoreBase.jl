# Global switch for degenerate-CI warnings; toggled by `setDegenerateCIWarnings`.
const degenerate_ci_warnings = Ref(true)

"""
    setDegenerateCIWarnings(enabled::Bool) -> Bool

Turn the warnings for degenerate profile-likelihood confidence intervals (CIs) on or off for
the whole session, and return the previous setting. [`quantifyUncertainty`](@ref) emits such a
warning every time it computes a CI with a `NaN` end or with zero width
(`ci_lower == ci_upper`). The warnings are on by default.

# Arguments
- `enabled` — `true` to emit the warnings, `false` to silence them.

# Returns
The previous setting, so it can be restored.

# Example
```jldoctest
julia> previous = setDegenerateCIWarnings(false)   # silence the warnings
true

julia> setDegenerateCIWarnings(previous)           # restore; returns the setting just replaced
false
```

To silence the warnings for one call only:

```julia
previous = setDegenerateCIWarnings(false)
try
    uq = quantifyUncertainty(ProfileLikelihood(), problem)
finally
    setDegenerateCIWarnings(previous)
end
```
"""
function setDegenerateCIWarnings(enabled::Bool)
    prev = degenerate_ci_warnings[]
    degenerate_ci_warnings[] = enabled
    return prev
end

# Compute confidence interval from a profile likelihood curve by linear interpolation.
# Returns (ci_lower, ci_upper); either can be `nothing` if the profile does not cross
# the threshold on that side. Emits a warning (every time, unless silenced with
# `setDegenerateCIWarnings(false)`) when a bound is NaN or both bounds coincide.
function _computeCI(
    profile_values::AbstractVector,
    log_likelihoods::AbstractVector,
    threshold::Real;
    parameter_name::AbstractString = "?",
)
    n = length(profile_values)
    peak_idx = argmax(log_likelihoods)

    ci_lower = _findCrossing(profile_values, log_likelihoods, threshold, 1, peak_idx, :left)
    ci_upper = _findCrossing(profile_values, log_likelihoods, threshold, peak_idx, n, :right)

    if degenerate_ci_warnings[]
        _warnDegenerateCI(ci_lower, ci_upper, parameter_name)
    end
    return ci_lower, ci_upper
end

# Search for the threshold crossing in the range [lo_idx, hi_idx].
# direction :left  → scan from peak leftward (find last crossing below threshold)
# direction :right → scan from peak rightward (find first crossing below threshold)
function _findCrossing(
    vals::AbstractVector,
    lls::AbstractVector,
    threshold::Real,
    lo_idx::Int,
    hi_idx::Int,
    direction::Symbol,
)
    if direction == :left
        # scan from peak toward lower index; find rightmost index where ll < threshold
        for i in (hi_idx - 1):-1:lo_idx
            if lls[i] < threshold && lls[i + 1] >= threshold
                return _linearInterp(vals[i], vals[i + 1], lls[i], lls[i + 1], threshold)
            end
        end
    else  # :right
        # scan from peak toward higher index; find leftmost index where ll < threshold
        for i in lo_idx:(hi_idx - 1)
            if lls[i] >= threshold && lls[i + 1] < threshold
                return _linearInterp(vals[i], vals[i + 1], lls[i], lls[i + 1], threshold)
            end
        end
    end
    return nothing
end

# Linear interpolation to find the x-value where the line (x1,y1)-(x2,y2) equals target.
function _linearInterp(x1, x2, y1, y2, target)
    return x1 + (target - y1) * (x2 - x1) / (y2 - y1)
end

function _warnDegenerateCI(ci_lower, ci_upper, parameter_name)
    hint = "This indicates a degenerate profile, e.g. -Inf log-likelihood at the points " *
           "neighboring the MLE or a zero-width sweep. Silence with `setDegenerateCIWarnings(false)`."
    if (!isnothing(ci_lower) && isnan(ci_lower)) || (!isnothing(ci_upper) && isnan(ci_upper))
        @warn "Profile-likelihood CI for parameter `$(parameter_name)` has a NaN bound " *
              "(ci_lower = $(ci_lower), ci_upper = $(ci_upper)). " * hint
    elseif !isnothing(ci_lower) && !isnothing(ci_upper) && ci_lower == ci_upper
        @warn "Profile-likelihood CI for parameter `$(parameter_name)` has zero width " *
              "(ci_lower == ci_upper == $(ci_lower)). " * hint
    end
    return nothing
end

"""
    ciBox(result::ProfileLikelihoodResult) -> (lower::Vector{Float64}, upper::Vector{Float64})

The box of surrogate model (SM) parameters spanned by the marginal confidence intervals (CIs) of
one profile likelihood result: entry `i` of `lower` and `upper` holds the CI of SM parameter
`i`. An open side of a CI (`nothing` in [`ProfileCurve`](@ref)) takes the end of the range that
was profiled on that side, the first or last profile value, so the box is always finite. That
range is the `bounds` of [`ProfileLikelihood`](@ref) when given, and the SM prior range
otherwise.

SmoreFit.jl and SmoreGSA.jl both build their SM parameter boxes with this function, so an open
side is filled the same way everywhere.

# Arguments
- `result` — a [`ProfileLikelihoodResult`](@ref) for one CM parameter set.

# Returns
Two vectors with one entry per SM parameter, in the order of the prior's names.

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, 1);

julia> lower, upper = ciBox(uq);

julia> length(lower), length(upper)
(2, 2)

julia> lower[1] < 0.6 < upper[1]
true

julia> all(lower .<= upper)
true
```
"""
function ciBox(result::ProfileLikelihoodResult)
    n     = length(result.profiles)
    lower = Vector{Float64}(undef, n)
    upper = Vector{Float64}(undef, n)
    for (i, pc) in enumerate(result.profiles)
        lower[i] = something(pc.ci_lower, first(pc.profile_values))
        upper[i] = something(pc.ci_upper, last(pc.profile_values))
    end
    return lower, upper
end
