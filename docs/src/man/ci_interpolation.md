# CI interpolation across CM parameter sets

Profiling gives a confidence interval (CI) for each surrogate model (SM) parameter at the complex model (CM) parameter sets that were run; an interpolator gives CI ends at CM parameter values in between.

## What is implemented

!!! tierbrief
    One method works: `LinearCIInterp()` on a `GridCMSample`. `RBFCIInterp()` is a placeholder
    and does nothing yet.

!!! tierfull
    SmoreBase.jl defines the interpolator types so that SmoreFit.jl and SmoreGSA.jl share them.
    Both packages take the interpolator as a keyword argument, `interp` in SmoreFit.jl's
    `buildPosterior` and `interpolator` in SmoreGSA.jl's `runSensitivity`, with
    `LinearCIInterp()` as the default in both. You rarely call the interpolation yourself.

    **`RBFCIInterp` in full.** The type is exported, can be constructed with `RBFCIInterp()`,
    and is accepted wherever an [`AbstractCIInterpolator`](@ref) is. No interpolation is
    defined for it. Building an interpolant with it throws
    `CI bound interpolation not implemented for <sample type> + RBFCIInterp`, whichever CM
    sample type it is paired with. It marks where radial basis function interpolation for
    scattered CM parameter sets would go.

    So interpolating CI ends requires CM parameter sets on a regular grid. With a
    `ScatteredCMSample`, the per-set results can still be used, but nothing is available
    between the sets.

| CM sample | Interpolator | Status |
|---|---|---|
| [`GridCMSample`](@ref) | [`LinearCIInterp`](@ref) | Implemented: multilinear interpolation on the grid |
| [`GridCMSample`](@ref) | [`RBFCIInterp`](@ref) | Not implemented: throws an error |
| [`ScatteredCMSample`](@ref) | [`LinearCIInterp`](@ref) | Not implemented: throws an error |
| [`ScatteredCMSample`](@ref) | [`RBFCIInterp`](@ref) | Not implemented: throws an error |

```@example interp
using SmoreBase

for (sample, method) in ((GridCMSample([0.4, 0.6, 0.8]), RBFCIInterp()),
                         (ScatteredCMSample([0.4 1.0; 0.6 3.0; 0.9 2.0]), RBFCIInterp()),
                         (ScatteredCMSample([0.4 1.0; 0.6 3.0; 0.9 2.0]), LinearCIInterp()))
    n_sets = size(sample.params, 1)
    try
        SmoreBase._buildBoundsInterpolant(sample, zeros(n_sets, 1), ones(n_sets, 1), method)
    catch err
        println(sprint(showerror, err))
    end
end
```

!!! tierjournal "2026-05-24 — CM samples and CI interpolators live in SmoreBase.jl"
    Decided: `AbstractCIInterpolator`, `LinearCIInterp`, `RBFCIInterp` and
    `_buildBoundsInterpolant` moved here from SmoreGSA.jl, together with the new CM sample
    types, so that SmoreGSA.jl and SmoreFit.jl use one implementation. Interpolations.jl became
    a dependency.

## Multilinear interpolation on a grid

!!! tierbrief
    From a table of lower ends and a table of upper ends, one row per CM parameter set and one
    column per SM parameter, the interpolant returns the two vectors of ends at any CM
    parameter point inside the grid.

!!! tierfull
    Multilinear means linear along each CM parameter: linear interpolation for one CM
    parameter, bilinear for two, and so on. Each SM parameter's lower end and upper end are
    interpolated separately. At a grid point the interpolant returns that CM parameter set's
    own ends.

    A point outside the grid throws a `BoundsError`; there is no extrapolation.

    An open CI side has no number to interpolate. Whoever builds the tables must first put a
    number there. SmoreFit.jl uses the end of the profiled range, and SmoreGSA.jl the end of
    the prior range.

    The function that builds the interpolant, `SmoreBase._buildBoundsInterpolant`, is internal
    and not exported; the example calls it to show what the sibling packages do with the
    profile results.

```@example interp
logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t        = collect(0.0:5.0:50.0)
cm_rates = [0.4, 0.6, 0.8]

μ       = hcat([vec(logistic(t, [rate, 4.0], "c1")) for rate in cm_rates]...)
data    = CMData(mean = μ, sd = fill(0.2, size(μ)), times = t, cm_param_sets = 3)
prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior)
uq      = quantifyUncertainty(ProfileLikelihood(), problem)

cm_sample = GridCMSample(cm_rates; names = ["cm_rate"])

# Tables [n_cm_param_sets × n_sm_params]; an open side falls back to the end of the profile.
lowerEnd(curve) = something(curve.ci_lower, first(curve.profile_values))
upperEnd(curve) = something(curve.ci_upper, last(curve.profile_values))
lower = [lowerEnd(uq[i].profiles[j]) for i in eachindex(uq), j in 1:length(prior)]
upper = [upperEnd(uq[i].profiles[j]) for i in eachindex(uq), j in 1:length(prior)]

get_bounds = SmoreBase._buildBoundsInterpolant(cm_sample, lower, upper, LinearCIInterp())

lb, ub = get_bounds([0.5])     # halfway between the first two CM parameter sets
round.(lb; digits = 3), round.(ub; digits = 3)
```

!!! tierdev
    `_buildBoundsInterpolant(cm_sample, lb_table, ub_table, method)` is in
    `src/types/ci_interp.jl`. The tables must be `Matrix{Float64}`. For a grid and
    `LinearCIInterp` it returns a `CIBoundsInterpolant`, a callable struct holding one
    `Interpolations.interpolate(axes, values, Gridded(Linear()))` object per SM parameter and
    per end; `reshapeToGrid` places each table column on the grid first. A catch-all method
    throws for every other combination. To add a method, define a subtype of
    `AbstractCIInterpolator` and a `_buildBoundsInterpolant` method for it and for the CM
    sample type it supports; [Custom CI interpolators](../extend/custom_interp.md) gives the
    contract and an example.

!!! tierjournal "2026-11-16 — The interpolant is a named type"
    Decided: `_buildBoundsInterpolant` returns a `CIBoundsInterpolant` struct, not an anonymous
    function, so that results that store it (SmoreFit.jl's posterior result) can be saved and
    loaded with JLD2 under a stable type name.
