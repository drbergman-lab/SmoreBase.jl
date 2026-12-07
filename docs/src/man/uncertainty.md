# Profile likelihood and CIs

`quantifyUncertainty` with `ProfileLikelihood` gives a profile likelihood and a confidence interval (CI) for every surrogate model (SM) parameter, at each complex model (CM) parameter set.

```@example uq
using SmoreBase

logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t = collect(0.0:5.0:50.0)

μ    = hcat([vec(logistic(t, [rate, 4.0], "c1")) for rate in (0.4, 0.6, 0.8)]...)
data = CMData(mean = μ, sd = fill(0.05, size(μ)), times = t, cm_param_sets = 3)

prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior)
fit     = fitSurrogate(problem)
nothing # hide
```

## All CM parameter sets, one, or some

!!! tierbrief
    With no index, every CM parameter set is profiled and a vector of results comes back. With
    an integer index, one result comes back. With a vector of indices, a vector comes back.

!!! tierfull
    Each result is a [`ProfileLikelihoodResult`](@ref) for one CM parameter set. Its `profiles`
    field holds one [`ProfileCurve`](@ref) per SM parameter, in the order of the prior's names;
    `fit_result` is the fit the profiles were built around, and `method` the settings used.

    The no-index form always returns a vector, also when the data hold a single CM parameter
    set; this is the form whose result SmoreFit.jl and SmoreGSA.jl take. Results are in the
    order of the data, or of the indices you gave.

    Profiling is the expensive step: for each CM parameter set it runs `n_points` optimizations
    per SM parameter. The `executor` keyword spreads the CM parameter sets over threads or
    processes exactly as in [Fitting the SM](fitting.md). The data must have a time axis.

```@example uq
method = ProfileLikelihood(n_points = 21)

uq_all  = quantifyUncertainty(method, problem, fit)            # Vector, one per CM parameter set
uq_one  = quantifyUncertainty(method, problem, fit, 2)         # one result
uq_some = quantifyUncertainty(method, problem, fit, [3, 1])    # Vector, in this order

length(uq_all), typeof(uq_one) <: ProfileLikelihoodResult, length(uq_some)
```

!!! tierdev
    The work is in the four-argument method with an integer index, in `src/profile/profile.jl`.
    The vector method maps it over the indices with the resolved executor, and the no-index
    method calls the vector method with `1:n_cm_param_sets(problem.data)`. Each method has one
    return type.

!!! tierjournal "2026-07-02 — Three methods, method argument first"
    Decided: separate methods for no index, one index and a vector of indices, with the UQ
    method as the first argument (the extension point for other methods).
    Rejected: one method with `cm_param_set_index::Union{Int,Colon} = 1`, which returns two
    different types from one signature; and an explicit `:` method, redundant with the no-index
    call.
    Why batch at all: callers with several CM parameter sets were writing the same loop.

### Without fitting first

!!! tierbrief
    Leave out the fit result and `quantifyUncertainty` fits first, from the default starting
    values. The fit is stored in each result's `fit_result`.

!!! tierfull
    This is a shortcut for the case where the default starting values work. The fit always
    covers every CM parameter set of the data, even when one index is requested. To control
    the starting values or the optimizer, call [`fitSurrogate`](@ref) yourself.

```@example uq
uq_direct = quantifyUncertainty(method, problem, 2)
round.(uq_direct.fit_result.parameters; digits = 3)
```

## How the profile values are laid out

!!! tierbrief
    Each profile has `n_points` values from one end of the parameter's range to the other. The
    fitted value is always one of them.

!!! tierfull
    A profile fixes one SM parameter at each value in turn and re-optimizes all the others, so
    `log_likelihoods[j]` is the best log-likelihood achievable with the parameter held at
    `profile_values[j]`. Row `j` of `optimal_parameters` is the full parameter vector found
    there.

    The fitted value splits the range in two. The other `n_points − 1` values are shared
    between the two sides in proportion to their lengths, with at least one value on each side,
    and are equally spaced within a side. So the spacing is about the same on both sides, and
    the two ends of the range are always included. If the fitted value sits on an end of the
    range, there is only one side and all values are equally spaced on it.

    Each side is computed outward from the fitted value, and each re-optimization starts from
    the solution at the previous value, which keeps the optimizer near the ridge of the
    likelihood.

    `n_points` must be at least 3 when the fitted value is inside the range, and at least 2
    when it is on an end.

```@example uq
curve = quantifyUncertainty(ProfileLikelihood(n_points = 11), problem, fit, 2).profiles[1]

(parameter = curve.parameter_name,
 values    = round.(curve.profile_values; digits = 3),
 fitted_at = argmax(curve.log_likelihoods))
```

!!! tierdev
    With `frac_left = (mle − lb) / (ub − lb)`, the number of values left of the fitted value is
    `round(frac_left * (n_points − 1))`, clamped to `1 … n_points − 2`. The limits on
    `n_points` are `@assert`s, so a violation is an `AssertionError`.

!!! tierjournal "2026-05-20 — The fitted value is always a profile value"
    Problem: a regular grid from one end of the range to the other almost never contains the
    fitted value. For a sharply identified parameter the log-likelihood could drop below the
    threshold within one step, no grid point was above it, and both CI sides were reported as
    open for a parameter that was in fact well identified.
    Decided: include the fitted value and split the remaining points in proportion to the
    distance to each end. Rejected: an equal split, which wastes points when the fitted value
    is near one end.

## How a CI end is found

!!! tierbrief
    The CI is where the profile is above a threshold below its maximum. Each end is found by
    linear interpolation between the two neighbouring profile values on either side of the
    threshold.

!!! tierfull
    By Wilks' theorem the threshold is `L* − 0.5 × χ²₁,α`, where `L*` is the log-likelihood at
    the fitted parameters and `χ²₁,α` the `confidence_level` quantile of the chi-squared
    distribution with one degree of freedom. For the default level of 0.95 this is `L* − 1.92`.
    A curve stores the threshold in `threshold` and `L*` in `reference_ll`.

    Starting from the highest point of the profile and moving outward on each side, the CI end
    is placed where the straight line between two neighbouring profile values crosses the
    threshold.

    The accuracy of an end is therefore limited by the spacing of the profile values, which is
    fixed in advance and not refined around the ends. When the profile falls far below the
    threshold within one step of the fitted value, the straight line crosses the threshold
    closer to the fitted value than the true profile does, and the CI comes out too narrow.
    Raise `n_points`, or narrow the range with `bounds` (below), until several profile values
    lie inside the CI.

    In the example below only one profile value, the fitted one, lies inside the CI, so its
    ends are of this coarse kind. The section on `bounds` repeats the profile on a finer grid.

```@example uq
curve = uq_one.profiles[1]   # r at the second CM parameter set

(ci_lower  = round(curve.ci_lower; digits = 4),
 ci_upper  = round(curve.ci_upper; digits = 4),
 drop      = round(curve.reference_ll - curve.threshold; digits = 2),
 values_in_ci = count(v -> curve.ci_lower <= v <= curve.ci_upper, curve.profile_values))
```

!!! tierdev
    `_computeCI` and `_findCrossing` are in `src/profile/ci.jl`. The search starts at
    `argmax(log_likelihoods)`, which is normally the fitted value's index, and takes the
    crossing nearest to it on each side.

## Open and bounded CI sides

!!! tierbrief
    A side of a CI is bounded when the profile crosses the threshold on that side, and open
    when it does not within the profiled range. An open side is stored as `nothing`.

!!! tierfull
    An open side means that, within the range, the data do not limit the parameter in that
    direction: the other parameters can compensate for any value up to the end of the range.
    A parameter with both sides open is not identifiable from these data. This is information,
    not a failure, and SmoreFit.jl uses it in its identifiability gate.

    Check for `nothing` before doing arithmetic on `ci_lower` or `ci_upper`. A common
    convention, when a number is needed, is to use the end of the profiled range for an open
    side: `something(curve.ci_upper, last(curve.profile_values))`.

    Below, the data stop at `t = 5`, long before growth levels off. The growth rate `r` is
    still determined, but the capacity `K` is not: its CI is open on both sides.

```@example uq
early       = collect(0.0:1.0:5.0)
early_data  = CMData(mean = vec(logistic(early, [0.6, 4.0], "c1")), sd = fill(0.01, length(early)),
                     times = early)
early_uq    = quantifyUncertainty(ProfileLikelihood(n_points = 21),
                                  SMFitProblem(CustomSurrogateModel(fn = logistic), early_data, prior), 1)

[(curve.parameter_name, curve.ci_lower, curve.ci_upper) for curve in early_uq.profiles]
```

## The `bounds` option

!!! tierbrief
    `ProfileLikelihood(bounds = ParameterPrior(lower, upper))` profiles over the range you give
    in place of the prior range.

!!! tierfull
    Only the range ends of `bounds` are used; its names are ignored, and its parameters must be
    in the same order as the problem's prior.

    The option has two effects. The profiled parameter is swept over its range in `bounds`, so
    a narrower range puts the same number of profile values closer together and locates the CI
    ends more accurately. And the other parameters are re-optimized within their ranges in
    `bounds`, not within the prior range.

    Three things to keep in mind. The range must contain the fitted values; this is not
    checked. Every end must be finite, or an `ArgumentError` is thrown; this is also how to
    profile a problem whose prior has an unbounded distribution. And a side that is open
    within narrow `bounds` only says that the profile did not cross the threshold inside them.

    Below, the same parameter is profiled over the prior range with 21 values and over a
    narrower range with 41. The second CI is about ten times wider. It is the accurate one:
    several profile values fall inside it, and a profile with 201 values over the same narrow
    range gives ends within 0.0001 of these.

```@example uq
narrow = ProfileLikelihood(n_points = 41, bounds = ParameterPrior([0.55, 3.8], [0.65, 4.2]))
curve_narrow = quantifyUncertainty(narrow, problem, fit, 2).profiles[1]

ci_width(c) = round(c.ci_upper - c.ci_lower; digits = 4)
inside(c)   = count(v -> c.ci_lower <= v <= c.ci_upper, c.profile_values)

(prior_range = (width = ci_width(curve), values_in_ci = inside(curve)),
 narrow      = (width = ci_width(curve_narrow), values_in_ci = inside(curve_narrow)))
```

!!! tierdev
    The settings are stored in every result (`result.method`), so a result records the
    `n_points`, `confidence_level` and `bounds` that produced it. SmoreFit.jl reads them from
    there.

!!! tierjournal "2026-11-16 — Results record the settings that produced them"
    Decided: `ProfileLikelihoodResult` has a required `method` field. A result assembled by
    hand must supply the settings too.

## Another confidence level

!!! tierbrief
    `confidence_level` sets the level of the CI; the default is 0.95.

```@example uq
curve99 = quantifyUncertainty(ProfileLikelihood(n_points = 21, confidence_level = 0.99),
                              problem, fit, 2).profiles[1]
round(curve99.reference_ll - curve99.threshold; digits = 2)
```

## Warnings for degenerate CIs

!!! tierbrief
    A CI with a `NaN` end, or with both ends equal, triggers a warning each time it is
    computed. `setDegenerateCIWarnings(false)` turns the warnings off.

!!! tierfull
    Both cases mean the profile itself is degenerate: for example, a log-likelihood of `-Inf`
    at the values next to the fitted one, which makes the interpolation undefined. The warning
    names the parameter. [`setDegenerateCIWarnings`](@ref) switches the warnings for the whole
    session and returns the previous setting, so that it can be restored.

```@example uq
previous = setDegenerateCIWarnings(false)
quiet    = quantifyUncertainty(method, problem, fit, 1)
setDegenerateCIWarnings(previous)
nothing # hide
```

!!! tierjournal "2026-11-12 — Warn on degenerate CIs, every time"
    Decided: `_computeCI` warns on a `NaN` end or zero width, with no limit on repeats, and
    `setDegenerateCIWarnings` silences it globally. Why here: downstream code such as
    SmoreFit.jl's box-overlap score treats such a CI as zero volume, so the warning is raised
    where every caller of `quantifyUncertainty` sees it.
