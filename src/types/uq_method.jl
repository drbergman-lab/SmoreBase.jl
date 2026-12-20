"""
    AbstractUQMethod

Abstract supertype of the methods that quantify the uncertainty of fitted surrogate model (SM)
parameters. The method is the first argument of [`quantifyUncertainty`](@ref).
[`ProfileLikelihood`](@ref) is the method SmoreBase.jl provides.

# Example
```jldoctest
julia> ProfileLikelihood() isa AbstractUQMethod
true
```

# Extended help

## Developer notes

A new method is a subtype `MyMethod <: AbstractUQMethod`, a result type
`MyResult <: SMUQResult`, and methods of `quantifyUncertainty(::MyMethod, ::SMFitProblem, ...)`
and `sampleSMParameters(::MyResult; nSamples, rng)`. See the "Custom UQ methods" page of the
manual.
"""
abstract type AbstractUQMethod end

"""
    ProfileLikelihood(; n_points = 50, confidence_level = 0.95, bounds = nothing)

Settings for profile-likelihood uncertainty quantification of the surrogate model (SM)
parameters; pass it as the first argument of [`quantifyUncertainty`](@ref).

For each SM parameter, `quantifyUncertainty` builds a grid of `n_points` profile values over that
parameter's range, with the fitted value (the maximum-likelihood estimate, MLE) as one of the
points. At each profile value it fixes the parameter, re-optimizes all the others, and records
the log-likelihood. The confidence interval (CI) follows from Wilks' theorem:

    CI = {θᵢ : PL(θᵢ) ≥ L* − 0.5 × χ²₁,α}

where `L*` is the log-likelihood at the MLE and `χ²₁,α = quantile(Chisq(1), confidence_level)`.

**Layout of the profile values.** The `n_points` values run from the lower to the upper end of
the range. The MLE is one of them; the other `n_points − 1` are divided between the two sides
in proportion to the distance from the MLE to each end, with at least one on each side, and are
equally spaced within a side. If the MLE lies on an end of the range, all values are equally
spaced on the one side that exists. Each side is scanned outward from the MLE, and each
re-optimization starts from the result at the previous profile value.

**Finding a CI end.** On each side of the profile's maximum, the CI end is where the profile
crosses the threshold `L* − 0.5 × χ²₁,α`, located by linear interpolation between the two
neighboring profile values that straddle it (the crossing nearest the maximum on the lower
side, the first one on the upper side).

**Open and bounded sides.** If the profile stays at or above the threshold all the way to an end
of the range, there is no crossing on that side: the CI is open there, and `ci_lower` or
`ci_upper` of the [`ProfileCurve`](@ref) is `nothing`. A side with a crossing is bounded.

# Fields (each is a keyword argument of the constructor)
- `n_points` — number of profile values per parameter (default 50). At least 3 are needed when
  the MLE is strictly inside the range, and at least 2 when it lies on an end; fewer than 2
  throws an `ArgumentError`
- `confidence_level` — confidence level of the CI (default 0.95, which gives the threshold
  `L* − 1.92`); must be strictly between 0 and 1
- `bounds` — the range to profile over, as a [`ParameterPrior`](@ref) (only its range ends are
  used); `nothing` (default) uses the prior range of the problem's `prior`. The `bounds` apply to
  every parameter: the profiled one is swept over its range, and the others are re-optimized
  within theirs. A narrower range than the prior range gives a finer grid for the same
  `n_points`. Every end must be finite, and the range must contain the fitted values;
  `quantifyUncertainty` throws an `ArgumentError` naming any fitted value outside it

# Example
```jldoctest
julia> method = ProfileLikelihood(n_points = 21);

julia> method.n_points, method.confidence_level, method.bounds
(21, 0.95, nothing)

julia> narrow = ProfileLikelihood(bounds = ParameterPrior([0.3, 3.0], [0.9, 5.0]));

julia> extrema(narrow.bounds.distributions[1])   # the range swept for the first parameter
(0.3, 0.9)
```
"""
struct ProfileLikelihood <: AbstractUQMethod
    n_points::Int
    confidence_level::Float64
    bounds::Union{Nothing,ParameterPrior}

    function ProfileLikelihood(n_points::Integer, confidence_level::Real,
                               bounds::Union{Nothing,ParameterPrior})
        n_points >= 2 || throw(ArgumentError(
            "`n_points` must be at least 2 (got $n_points)."
        ))
        0 < confidence_level < 1 || throw(ArgumentError(
            "`confidence_level` must be strictly between 0 and 1 (got $confidence_level)."
        ))
        return new(n_points, confidence_level, bounds)
    end
end

ProfileLikelihood(;
    n_points::Int            = 50,
    confidence_level::Float64 = 0.95,
    bounds                   = nothing,
) = ProfileLikelihood(n_points, confidence_level, bounds)
