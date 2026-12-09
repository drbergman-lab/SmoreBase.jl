using Interpolations: interpolate, Gridded, Linear

"""
    AbstractCIInterpolator

Abstract supertype of the methods that interpolate the confidence interval (CI) ends of the
surrogate model (SM) parameters between CM parameter sets. Profiling gives a CI per SM parameter
at each CM parameter set; an interpolator turns those into CI ends at any point of the CM
parameter space in between.

The type of the CM sample and the type of the interpolator together select the implementation.
[`LinearCIInterp`](@ref) with a [`GridCMSample`](@ref) interpolates multilinearly on a regular
grid. Every other combination, including every use of [`RBFCIInterp`](@ref) and every use of a
[`ScatteredCMSample`](@ref), throws an error when the interpolant is built. Interpolation for CM
parameter sets that are not on a grid, and other methods, radial basis functions among them, are
planned.

SmoreBase.jl defines these types; SmoreFit.jl and SmoreGSA.jl take one as a keyword argument.

# Example
```jldoctest
julia> LinearCIInterp() isa AbstractCIInterpolator
true
```

# Extended help

## Developer notes

For anyone adding an interpolation method: the interpolant is built by the internal
`SmoreBase._buildBoundsInterpolant(cm_sample, lb_table, ub_table, method)`, where the two
tables are `[n_cm_param_sets × n_sm_params]` matrices of lower and upper CI ends. It returns
a callable `get_bounds(θ_CM) -> (lb, ub)`. A new method is a subtype of
`AbstractCIInterpolator` plus a `_buildBoundsInterpolant` method for it.
"""
abstract type AbstractCIInterpolator end

"""
    LinearCIInterp()

Multilinear interpolation of confidence interval (CI) ends on a regular grid of CM parameter
sets: linear in one CM parameter, bilinear in two, and so on. It requires a
[`GridCMSample`](@ref) and takes no arguments.

A query point must lie within the grid: outside the range of the grid's axes the interpolant
throws a `BoundsError`, because CI ends are not extrapolated.

# Example
Lower and upper CI ends of one SM parameter at three CM parameter sets, interpolated halfway
between the first two (`_buildBoundsInterpolant` is the internal function that SmoreFit.jl and
SmoreGSA.jl call):

```jldoctest
julia> cm_sample = GridCMSample([0.4, 0.6, 0.8]; names = ["cm_rate"]);

julia> lower = reshape([1.0, 2.0, 4.0], :, 1); upper = reshape([2.0, 3.0, 6.0], :, 1);

julia> get_bounds = SmoreBase._buildBoundsInterpolant(cm_sample, lower, upper, LinearCIInterp())
CIBoundsInterpolant(1 SM parameters)

julia> get_bounds([0.5])
([1.5], [2.5])
```
"""
struct LinearCIInterp <: AbstractCIInterpolator end

"""
    RBFCIInterp()

Radial basis function interpolation of confidence interval (CI) ends between CM parameter sets
that do not lie on a grid ([`ScatteredCMSample`](@ref)). This interpolation is planned. To
interpolate CI ends today, use [`LinearCIInterp`](@ref) with a [`GridCMSample`](@ref).

The type can be constructed and passed as an argument. Building an interpolant with it
throws `CI bound interpolation not implemented for <sample type> + RBFCIInterp`, for a
`ScatteredCMSample` and for a `GridCMSample` alike.

# Example
```jldoctest
julia> RBFCIInterp() isa AbstractCIInterpolator
true
```
"""
struct RBFCIInterp <: AbstractCIInterpolator end

# ── implementations ─────────────────────────────────────────────────────────────────────

"""
    CIBoundsInterpolant{I} <: Function

Callable returned by `_buildBoundsInterpolant` for a `GridCMSample`:
`get_bounds(θ_CM::AbstractVector) -> (lb::Vector{Float64}, ub::Vector{Float64})`, the SM
parameter CI bounds interpolated at CM point `θ_CM`.

Holds one interpolant per SM parameter per bound (`itp_lb`, `itp_ub`). As a named struct, a
saved result holding it (e.g. written with JLD2) refers to it by a stable type name.
"""
struct CIBoundsInterpolant{I} <: Function
    itp_lb::Vector{I}
    itp_ub::Vector{I}
end

function (f::CIBoundsInterpolant)(θ_CM::AbstractVector)
    lb = [itp(θ_CM...) for itp in f.itp_lb]
    ub = [itp(θ_CM...) for itp in f.itp_ub]
    return lb, ub
end

Base.show(io::IO, f::CIBoundsInterpolant) =
    print(io, "CIBoundsInterpolant(", length(f.itp_lb), " SM parameters)")
Base.show(io::IO, ::MIME"text/plain", f::CIBoundsInterpolant) = show(io, f)

"""
    _buildBoundsInterpolant(layout, lb_table, ub_table, method) -> get_bounds

Return a callable `get_bounds(θ_CM::AbstractVector) -> (lb::Vector, ub::Vector)` that
interpolates SM parameter CI bounds at an arbitrary CM parameter point. For a `GridCMSample`
with `LinearCIInterp` this is a `CIBoundsInterpolant`.

`lb_table` and `ub_table` are `[n_cm_param_sets × n_sm_params]` — rows correspond to rows of
`layout.params`.
"""
function _buildBoundsInterpolant(
    layout   :: GridCMSample,
    lb_table :: Matrix{Float64},
    ub_table :: Matrix{Float64},
    ::LinearCIInterp,
)
    # One Interpolations.jl interpolant per SM parameter per bound. `reshapeToGrid` scatters
    # each per-cm_param_set-row column onto the grid.
    grid_axes = Tuple(layout.axes)
    itp(col) = interpolate(grid_axes, reshapeToGrid(layout, col), Gridded(Linear()))
    return CIBoundsInterpolant(
        [itp(lb_table[:, j]) for j in axes(lb_table, 2)],
        [itp(ub_table[:, j]) for j in axes(ub_table, 2)],
    )
end

# Catch-all: unimplemented combination.
function _buildBoundsInterpolant(
    layout   :: AbstractCMSample,
    ::Matrix{Float64},
    ::Matrix{Float64},
    method   :: AbstractCIInterpolator,
)
    error("CI bound interpolation not implemented for $(typeof(layout)) + $(typeof(method))")
end
