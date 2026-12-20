"""
    AbstractCMSample

Abstract supertype of the containers that hold the complex model (CM) parameter sets the CM was
run at: one row per CM parameter set, one column per CM parameter. Row `k` belongs to CM
parameter set `k` of the data, and so to the `k`-th result of [`quantifyUncertainty`](@ref).

The concrete subtypes record how the CM parameter sets are arranged: on a regular grid
([`GridCMSample`](@ref)) or not ([`ScatteredCMSample`](@ref)). [`CMSample`](@ref) picks between
the two. SmoreFit.jl and SmoreGSA.jl take a CM sample as an argument and dispatch on its type,
for example to interpolate confidence interval (CI) ends between CM parameter sets.

# Example
```jldoctest
julia> GridCMSample([0.1, 0.2, 0.3]; names = ["rate"]) isa AbstractCMSample
true
```
"""
abstract type AbstractCMSample end

"""
    GridCMSample(params::AbstractMatrix; names = nothing)

CM parameter sets on a regular grid: the rows of `params` are every combination of the values
used for each CM parameter (their Cartesian product), in any order.

# Arguments
- `params` — `[n_cm_param_sets × n_cm_params]` matrix; rows must form the Cartesian product of
  unique sorted values in each column
- `names` — CM parameter names, one per column of `params`; defaults to auto-generated
  `"cm_1", "cm_2", ...` if not supplied

# Fields
- `params` — raw matrix `[n_cm_param_sets × n_cm_params]`
- `axes`   — `axes[d]` holds the sorted unique values along CM dimension `d`
- `names`  — CM parameter names, one per column of `params`

Throws `ArgumentError` if the rows are not consistent with a Cartesian product structure, or if
`names` is supplied with the wrong length.

# Example
```jldoctest
julia> one_d = GridCMSample([1.0; 2.0; 3.0; 4.0; 5.0;;]);  # one CM parameter, five CM parameter sets

julia> one_d.names
1-element Vector{String}:
 "cm_1"

julia> cm_sample = GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]; names = ["cm_r", "cm_K"]);

julia> cm_sample.axes
2-element Vector{Vector{Float64}}:
 [1.0, 2.0]
 [0.1, 0.2]
```
"""
struct GridCMSample <: AbstractCMSample
    params :: Matrix{Float64}
    axes   :: Vector{Vector{Float64}}
    names  :: Vector{String}
end

function GridCMSample(params::AbstractMatrix; names::Union{Nothing,Vector{String}} = nothing)
    mat = Matrix{Float64}(params)
    # Validate `names` before the grid-shape checks below, so a names-length mistake on an
    # otherwise-valid grid doesn't get misreported by CMSample's grid/scattered fallback as
    # "not a regular grid".
    names_eff = _cmSampleNames(names, size(mat, 2))
    axes = [sort(unique(c)) for c in eachcol(mat)]
    n_rows = size(mat, 1)
    n_rows == prod(length.(axes)) || throw(ArgumentError(
        "GridCMSample: expected $(prod(length.(axes))) rows (Cartesian product of " *
        "per-dimension unique values) but got $n_rows"
    ))
    length(Set(Tuple(r) for r in eachrow(mat))) == n_rows || throw(ArgumentError(
        "GridCMSample: rows are not unique — not a valid Cartesian product grid"
    ))
    return GridCMSample(mat, axes, names_eff)
end

"""
    GridCMSample(axes::AbstractVector{<:Real}...; names = nothing)

Build a `GridCMSample` from the values used for each CM parameter, one vector per CM parameter.
The rows of `params` are every combination of those values, with the first CM parameter varying
fastest. Give the CM output in the same row order.

# Arguments
- `axes...` — one vector per CM parameter, holding the values used along that dimension; need
  not be pre-sorted
- `names` — CM parameter names, one per vector in `axes`; defaults to auto-generated
  `"cm_1", "cm_2", ...` if not supplied

Throws `ArgumentError` if called with no axis vectors, if any vector has repeated values, or if
`names` has the wrong length.

# Example
```jldoctest
julia> cm_sample = GridCMSample([1.0, 2.0], [0.1, 0.2]; names = ["cm_r", "cm_K"]);

julia> cm_sample.params
4×2 Matrix{Float64}:
 1.0  0.1
 2.0  0.1
 1.0  0.2
 2.0  0.2
```
"""
function GridCMSample(axes::AbstractVector{<:Real}...; names::Union{Nothing,Vector{String}} = nothing)
    isempty(axes) && throw(ArgumentError(
        "GridCMSample: at least one axis vector is required"
    ))
    names_eff = _cmSampleNames(names, length(axes))
    sorted_axes = Vector{Float64}[]
    for a in axes
        length(Set(a)) == length(a) || throw(ArgumentError(
            "GridCMSample: each axis vector must contain unique values"
        ))
        push!(sorted_axes, sort(Float64.(a)))
    end
    mat = Matrix{Float64}(undef, prod(length.(sorted_axes)), length(sorted_axes))
    for (k, combo) in enumerate(Iterators.product(sorted_axes...))
        mat[k, :] .= combo
    end
    return GridCMSample(mat, sorted_axes, names_eff)
end

"""
    ScatteredCMSample(params::AbstractMatrix; names = nothing)

CM parameter sets that do not lie on a regular grid, for example a Latin hypercube or a random
sample of the CM parameter space.

Interpolation of confidence interval (CI) ends between CM parameter sets that are not on a grid
is planned. Today, building an interpolant for a `ScatteredCMSample` throws an error; see
[`AbstractCIInterpolator`](@ref).

# Arguments
- `params` — `[n_cm_param_sets × n_cm_params]` matrix
- `names` — CM parameter names, one per column of `params`; defaults to auto-generated
  `"cm_1", "cm_2", ...` if not supplied

# Fields
- `params` — the matrix, as `Matrix{Float64}`
- `names` — the CM parameter names

Throws `ArgumentError` if `names` is supplied with the wrong length.

# Example
```jldoctest
julia> cm_sample = ScatteredCMSample([0.13 0.7; 0.42 0.2; 0.91 0.55]; names = ["cm_r", "cm_K"]);

julia> size(cm_sample.params)
(3, 2)
```

# Extended help

## Developer notes

For anyone implementing interpolation for scattered layouts: consider a `kdtree::KDTree` field
(from NearestNeighbors.jl) built in the constructor, so that local methods (inverse distance
weighting, local RBF with k nearest neighbors) do not rebuild it per call.
"""
struct ScatteredCMSample <: AbstractCMSample
    params :: Matrix{Float64}
    names  :: Vector{String}
end

function ScatteredCMSample(params::AbstractMatrix; names::Union{Nothing,Vector{String}} = nothing)
    mat = Matrix{Float64}(params)
    return ScatteredCMSample(mat, _cmSampleNames(names, size(mat, 2)))
end

# Shared default-naming/validation for GridCMSample and ScatteredCMSample constructors.
function _cmSampleNames(names::Union{Nothing,Vector{String}}, n_cm_params::Int)
    names === nothing && return ["cm_$i" for i in 1:n_cm_params]
    length(names) == n_cm_params || throw(ArgumentError(
        "names has length $(length(names)) but params has $n_cm_params columns"
    ))
    return names
end

"""
    CMSample(params::AbstractMatrix; names = nothing) -> AbstractCMSample

Build a [`GridCMSample`](@ref) from `params` if its rows form a regular grid (every combination
of the values in each column), and a [`ScatteredCMSample`](@ref) otherwise. Use it to pass a
`[n_cm_param_sets × n_cm_params]` matrix of CM parameter sets without choosing the type yourself.

`names` holds the CM parameter names, one per column; the default is `"cm_1", "cm_2", …`. A wrong
length throws an `ArgumentError`.

When the result is a `ScatteredCMSample`, an `@info` message says so, because a matrix meant as
a grid often fails the check through floating-point differences between values that should be
equal.

# Example
```jldoctest
julia> CMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]) isa GridCMSample  # a 2×2 grid
true
```

`CMSample([0.13 0.7; 0.42 0.2; 0.91 0.55])` returns a `ScatteredCMSample`.
"""
function CMSample(params::AbstractMatrix; names::Union{Nothing,Vector{String}} = nothing)
    # Validate/normalize `names` up front so a names-length mistake throws cleanly here,
    # instead of being caught below and misreported as "not a regular grid".
    names_eff = _cmSampleNames(names, size(params, 2))
    try
        return GridCMSample(params; names = names_eff)
    catch e
        e isa ArgumentError || rethrow()
        @info "CM parameter matrix could not be interpreted as a regular grid; " *
              "falling back to ScatteredCMSample. If you expected a grid layout, " *
              "check for floating-point inconsistencies in your CM parameter values."
        return ScatteredCMSample(params; names = names_eff)
    end
end

"""
    _gridIndices(g::GridCMSample) -> Vector{CartesianIndex}

Map each cm_param_set row of `g.params` to its `CartesianIndex` in the grid spanned by `g.axes`.
The `k`-th entry locates row `k` so that per-row vectors can be scattered onto a grid array.
"""
function _gridIndices(g::GridCMSample)
    axes   = g.axes
    params = g.params
    n_cm   = length(axes)
    return [
        CartesianIndex(ntuple(d -> searchsortedfirst(axes[d], params[k, d]), n_cm))
        for k in 1:size(params, 1)
    ]
end

"""
    reshapeToGrid(g::GridCMSample, v::AbstractVector) -> Array

Arrange a vector `v` with one value per CM parameter set (one per row of `g.params`) on the CM
grid: an array of size `length.(g.axes)`, in which `v[k]` sits at the grid position of row `k`.
Index `i` along dimension `d` of the result belongs to the value `g.axes[d][i]` of CM parameter
`d`, whatever the order of the rows.

`length(v)` must equal the number of CM parameter sets (`ArgumentError` otherwise). The function
is defined only for a [`GridCMSample`](@ref); any other [`AbstractCMSample`](@ref) throws an
error.

# Example
```jldoctest
julia> g = GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]);

julia> reshapeToGrid(g, [11, 12, 21, 22])
2×2 Matrix{Int64}:
 11  12
 21  22
```
"""
function reshapeToGrid(g::GridCMSample, v::AbstractVector)
    length(v) == size(g.params, 1) || throw(ArgumentError(
        "reshapeToGrid: length(v)=$(length(v)) must equal the number of cm_param_sets " *
        "$(size(g.params, 1))"
    ))
    idx = _gridIndices(g)
    out = Array{eltype(v)}(undef, length.(g.axes)...)
    for k in eachindex(v)
        out[idx[k]] = v[k]
    end
    return out
end

reshapeToGrid(s::AbstractCMSample, ::AbstractVector) =
    error("reshapeToGrid is only defined for GridCMSample, got $(typeof(s))")

"""
    validateCMPrior(cm_sample::AbstractCMSample, cm_prior::ParameterPrior) -> Nothing

Check that a prior on the CM parameters fits a CM sample, and throw an `ArgumentError` naming
the problem when it does not. Two checks are made:

1. The prior has one distribution per CM parameter, that is per column of the sample's
   `params`. A custom `AbstractCMSample` without a `params` field skips this check.
2. For a [`GridCMSample`](@ref), the support of each prior distribution lies within the grid's
   range for that CM parameter, so every CM parameter value the prior can produce can be
   interpolated from the grid.

SmoreGSA.jl calls it before a sensitivity analysis over `cm_prior`, and SmoreFit.jl can call it
wherever it takes a prior on the CM parameters.

# Arguments
- `cm_sample` — the CM parameter sets the profiles were computed on.
- `cm_prior` — one distribution per CM parameter.

# Returns
`nothing` when both checks pass.

# Example
```jldoctest
julia> grid = GridCMSample([1.0, 2.0], [0.1, 0.2]; names = ["cm_r", "cm_K"]);

julia> validateCMPrior(grid, ParameterPrior([1.0, 0.1], [2.0, 0.2]))

julia> try
           validateCMPrior(grid, ParameterPrior([0.5, 0.1], [2.0, 0.2]))   # cm_r below the grid
       catch err
           err isa ArgumentError
       end
true
```
"""
function validateCMPrior(cm_sample::AbstractCMSample, cm_prior::ParameterPrior)
    if hasproperty(cm_sample, :params)
        n_sample = size(cm_sample.params, 2)
        n_prior  = length(cm_prior.distributions)
        n_sample == n_prior || throw(ArgumentError(
            "cm_prior has $n_prior distribution(s) but cm_sample has $n_sample CM parameter(s) " *
            "(columns of its params); give one prior distribution per CM parameter"
        ))
    end
    _validatePriorVsGrid(cm_sample, cm_prior)
    return nothing
end

_validatePriorVsGrid(::AbstractCMSample, ::ParameterPrior) = nothing

function _validatePriorVsGrid(cm_sample::GridCMSample, cm_prior::ParameterPrior)
    for d in eachindex(cm_sample.axes)
        dist = cm_prior.distributions[d]
        lo, hi = minimum(dist), maximum(dist)
        grid_lo, grid_hi = first(cm_sample.axes[d]), last(cm_sample.axes[d])
        if lo < grid_lo || hi > grid_hi
            throw(ArgumentError(
                "cm_prior dimension $d support [$lo, $hi] extends outside the CM parameter " *
                "grid [$grid_lo, $grid_hi]; either widen the grid or narrow the prior"
            ))
        end
    end
    return nothing
end
