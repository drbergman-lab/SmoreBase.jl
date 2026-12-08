# Custom CI interpolators

A new way of interpolating confidence interval (CI) ends between complex model (CM) parameter sets is a subtype of `AbstractCIInterpolator` and one method of `SmoreBase._buildBoundsInterpolant`.

## The method to define

!!! tierbrief
    Define `MyInterp <: AbstractCIInterpolator` and
    `SmoreBase._buildBoundsInterpolant(sample, lb_table, ub_table, ::MyInterp)`, which returns a
    callable `θ_CM -> (lb, ub)`.

!!! tierfull
    The arguments are the CM sample the interpolator supports (a [`GridCMSample`](@ref), a
    [`ScatteredCMSample`](@ref), or a CM sample type of your own), and two tables of CI ends,
    `lb_table` and `ub_table`. Both tables are `Matrix{Float64}`, of size
    `[n_cm_param_sets × n_sm_params]`, and row `k` belongs to row `k` of `sample.params`. An open
    CI side has already been replaced by a number before the tables reach you: see
    [CI interpolation across CM parameter sets](../man/ci_interpolation.md) for how SmoreFit.jl
    and SmoreGSA.jl choose it.

    The return value must be callable on a vector of CM parameter values, `θ_CM`, and return a
    tuple of two vectors: the lower and the upper CI end of each surrogate model (SM) parameter
    at `θ_CM`. Make it a subtype of `Function`: SmoreFit.jl stores it in a field typed
    `Union{Nothing,Function}`. A named struct, as below, rather than an anonymous function, also
    lets a result that holds it be saved and loaded with JLD2.

    The interpolator reaches the sibling packages through their keyword arguments, `interp` in
    SmoreFit.jl's `buildPosterior` and `interpolator` in SmoreGSA.jl's `runSensitivity`.
    SmoreFit.jl builds the interpolant only when the CM sample is a `GridCMSample`; SmoreGSA.jl
    builds it for whatever CM sample it is given.

    The example below gives the CI ends of the nearest CM parameter set, for CM parameter sets
    that are not on a grid.

| Argument | Type | Holds |
|---|---|---|
| `sample` | the CM sample type you support | the CM parameter sets, one per row of `sample.params` |
| `lb_table` | `Matrix{Float64}`, `[n_cm_param_sets × n_sm_params]` | lower CI end of each SM parameter at each CM parameter set |
| `ub_table` | `Matrix{Float64}`, `[n_cm_param_sets × n_sm_params]` | upper CI end, same layout |
| `method` | your `AbstractCIInterpolator` subtype | the interpolator's settings, if any |

```@example custominterp
using SmoreBase

struct NearestCIInterp <: AbstractCIInterpolator end

struct NearestBounds <: Function
    params::Matrix{Float64}   # [n_cm_param_sets × n_cm_params]
    lb::Matrix{Float64}       # [n_cm_param_sets × n_sm_params]
    ub::Matrix{Float64}
end

function (f::NearestBounds)(θ_CM::AbstractVector)
    k = argmin([sum(abs2, row .- θ_CM) for row in eachrow(f.params)])
    return f.lb[k, :], f.ub[k, :]
end

SmoreBase._buildBoundsInterpolant(sample::ScatteredCMSample, lb_table::Matrix{Float64},
                                  ub_table::Matrix{Float64}, ::NearestCIInterp) =
    NearestBounds(sample.params, lb_table, ub_table)

sample = ScatteredCMSample([0.4 1.0; 0.6 3.0; 0.9 2.0])
lower  = [0.35 3.6; 0.55 3.8; 0.85 3.9]   # CI ends of the SM parameters r and K
upper  = [0.45 4.4; 0.65 4.2; 0.95 4.1]

get_bounds = SmoreBase._buildBoundsInterpolant(sample, lower, upper, NearestCIInterp())
get_bounds([0.62, 2.7])   # nearest is the second CM parameter set
```

!!! tierdev
    The built-in methods and the catch-all are in `src/types/ci_interp.jl`. The catch-all is
    typed `(::AbstractCMSample, ::Matrix{Float64}, ::Matrix{Float64}, ::AbstractCIInterpolator)`
    and throws an `ErrorException` naming the combination, so a method for a specific sample
    type and interpolator type always wins over it. Tables of another element type do not reach
    any method and raise a `MethodError`; the sibling packages build `Matrix{Float64}` tables.
    `SmoreBase._buildBoundsInterpolant` is not exported, so the method must be added with the
    `SmoreBase.` prefix.
