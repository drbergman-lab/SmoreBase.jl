"""
    AbstractCMData

Abstract supertype of the containers that hold complex model (CM) output for surrogate model
(SM) fitting. [`CMData`](@ref) is the concrete type SmoreBase.jl provides; it stores a mean and a
standard deviation (or a full covariance) per time, variable, condition and CM parameter set.

Every function that takes CM output ([`SMFitProblem`](@ref), [`fitSurrogate`](@ref),
[`quantifyUncertainty`](@ref)) accepts any subtype.

# Example
```jldoctest
julia> CMData(mean = [1.0, 2.0], sd = [0.1, 0.1], times = [0.0, 1.0]) isa AbstractCMData
true
```

# Extended help

## Developer notes

A subtype must define `SmoreBase._sliceCmParamSet(data, i)` and
`SmoreBase.n_cm_param_sets(data)`, and may override `SmoreBase._conditions(data)` and
`SmoreBase._times(data)`. The full contract is on the "Custom CM data types" page of the
manual and in the [`AbstractCMDataSlice`](@ref) docstring.
"""
abstract type AbstractCMData end

"""
    AbstractCMDataSlice <: AbstractCMData

Abstract supertype of the view of one CM parameter set inside an [`AbstractCMData`](@ref)
container. A slice has no CM-parameter-set axis, so `n_cm_param_sets` is not defined on it.
[`CMDataSlice`](@ref) is the concrete type used for [`CMData`](@ref).

A slice is what a loss function receives: the `data_slice` argument of the function wrapped by a
[`CustomLoss`](@ref) is an `AbstractCMDataSlice`.

Custom `AbstractCMData` subtypes must implement:
```julia
_sliceCmParamSet(data::MyType, pi::Int) -> AbstractCMDataSlice  # always required
n_cm_param_sets(data::MyType) -> Int                             # required by fitSurrogate
```
The following have working defaults but should be overridden when applicable:
```julia
_conditions(data::MyType) -> ConditionSpec   # default: ConditionSpec() (single condition)
_times(data::MyType) -> Union{Nothing,Vector} # default: nothing (endpoint data)
```
`n_conditions` and `n_times` are derived automatically from `_conditions` and `_times`
respectively — do not implement them unless you need a more efficient specialization.

For `AbstractCMDataSlice` subtypes (needed only if not returning `CMDataSlice` from
`_sliceCmParamSet`):
```julia
_times(slice::MySlice) -> Union{Nothing,Vector}  # default: nothing; override for time-series
_mean(slice::MySlice) -> AbstractArray           # required if using GaussianNLL
_sd(slice::MySlice)   -> AbstractArray           # required if using GaussianNLL
_cov(slice::MySlice)  -> Union{Nothing,AbstractArray}  # required if using GaussianNLL
```

# Example
```jldoctest
julia> data = CMData(mean = [1.0 4.0; 2.0 5.0; 3.0 6.0], sd = fill(0.1, 3, 2),
                     times = [0.0, 1.0, 2.0], cm_param_sets = 2);

julia> slice = SmoreBase._sliceCmParamSet(data, 2);   # the second CM parameter set

julia> slice isa AbstractCMDataSlice
true

julia> size(slice.μ), slice.μ[:, 1, 1] == [4.0, 5.0, 6.0]   # [n_times, n_variables, n_conditions]
((3, 1, 1), true)
```
"""
abstract type AbstractCMDataSlice <: AbstractCMData end

"""
    CMData(; μ, σ, Σ = nothing, times = nothing, variables = nothing, conditions = nothing,
             cm_param_sets = nothing, dim_order = nothing) -> CMData
    CMData(; mean, sd, cov = nothing, kwargs...) -> CMData

Container for the summary statistics of complex model (CM) runs that a surrogate model (SM) is
fitted to: a mean and a standard deviation (or a full covariance) per time, variable, condition
and CM parameter set.

Arrays are stored in a canonical 4-D layout, `[n_times, n_variables, n_conditions,
n_cm_param_sets]`. One CM parameter set under one condition gives an `[n_times × n_variables]`
matrix; conditions and CM parameter sets are the two outer axes. The constructor accepts
lower-dimensional arrays and arrays in another axis order and brings them to this layout.

Returns a `CMData{T}` with `T = float(eltype(μ))`.

# Fields
- `μ` — mean observations `[n_times, n_variables, n_conditions, n_cm_param_sets]`
- `σ` — pointwise noise level treated as a known standard deviation in the likelihood (same shape as `μ`);
  the caller controls the convention — pass the sample standard deviation `σ_rep` for a fixed noise
  floor, or the standard error `σ_rep/√R` if the likelihood should tighten with replicate count `R`
- `Σ` — optional full covariance between variables,
  `[n_variables, n_variables, n_times, n_conditions, n_cm_param_sets]`; `nothing` (the default)
  means the variables are independent. When `Σ` is given, [`GaussianNLL`](@ref) uses it and does
  not read `σ`
- `times` — time grid (`nothing` when the time axis is absent)
- `variable_labels` — names of the output variables
- `condition_labels` — labels of the experimental conditions; the SM receives one of these
  strings as its `condition` argument
- `cm_param_set_labels` — labels of the CM parameter sets

# Keyword arguments
- `μ` or `mean` — the means (required). Giving both spellings throws an `ArgumentError`.
- `σ` or `sd` — the standard deviations (required), same shape as the means.
- `Σ` or `cov` — the covariance (default `nothing`). It must already be 5-D in the layout above;
  only its shape is checked.
- `times`, `variables`, `conditions`, `cm_param_sets` — the four axes (default `nothing` each);
  see below.
- `dim_order` — which axis each array dimension holds (default `nothing`: matched by size).

All four axes are controlled by kwargs that each accept:
- `nothing` (default) — axis is absent from the lower-D input; size is 1
- `Int` — axis is present; gives the size; labels are auto-generated (`times` excluded)
- `Vector` — axis is present; gives the labels and size (`times` stores actual time values)

For an N-D input array, exactly N of the four axis kwargs must be non-nothing.
The N kwargs identify which axis occupies each dimension of the input array.

**Auto-matching:** when all N kwarg sizes are distinct, each array dimension is matched to the
unique kwarg whose size equals `size(A, dim)`, and the array is permuted into canonical order.

**`dim_order`:** required when any two present kwargs have the same size (ambiguous matching).
Supply a length-N `Vector` or `Tuple` of `Symbol`s (`:times`, `:variables`, `:conditions`,
`:cm_param_sets`) declaring which axis occupies each array dimension. The array is then validated
and permuted into canonical order.

Both Unicode (`μ`, `σ`, `Σ`) and ASCII (`mean`, `sd`, `cov`) aliases are accepted.
Supplying both forms for the same field throws `ArgumentError`.

Axes given as an `Int` or left out get the labels `"y1", "y2", …` (variables), `"c1", "c2", …`
(conditions) and `"ps1", "ps2", …` (CM parameter sets).

# Examples
```jldoctest
julia> t = collect(0.0:1.0:5.0);

julia> data = CMData(mean = zeros(6), sd = fill(0.1, 6), times = t);  # one variable, condition, CM parameter set

julia> size(data.μ)
(6, 1, 1, 1)

julia> data = CMData(μ = zeros(6, 2), σ = fill(0.1, 6, 2), times = t,
                     variables = ["tumor", "immune"]);  # [n_times × n_variables]

julia> data.variable_labels, data.condition_labels, data.cm_param_set_labels
(["tumor", "immune"], ["c1"], ["ps1"])

julia> data = CMData(μ = zeros(3, 6), σ = fill(0.1, 3, 6),
                     times = t, conditions = 3);  # [n_conditions × n_times], matched by size

julia> size(data.μ)
(6, 1, 3, 1)

julia> data = CMData(μ = zeros(6, 6), σ = fill(0.1, 6, 6), times = t, cm_param_sets = 6,
                     dim_order = [:times, :cm_param_sets]);  # equal sizes: dim_order is required

julia> n_cm_param_sets(data)
6

julia> data = CMData(μ = zeros(2, 3), σ = fill(0.1, 2, 3),
                     variables = ["tumor", "immune"], conditions = 3);  # no time axis

julia> data.times === nothing
true
```
"""
struct CMData{T<:Real} <: AbstractCMData
    μ::Array{T,4}                  # [n_times, n_variables, n_conditions, n_cm_param_sets]
    σ::Array{T,4}
    Σ::Union{Nothing,Array{T}}     # [n_variables, n_variables, n_times, n_conditions, n_cm_param_sets]
    times::Union{Nothing,Vector{T}}
    variable_labels::Vector{String}
    condition_labels::Vector{String}
    cm_param_set_labels::Vector{String}
end

function CMData(;
    μ = nothing, mean = nothing,
    σ = nothing, sd   = nothing,
    Σ = nothing, cov  = nothing,
    times      = nothing,
    variables  = nothing,
    conditions = nothing,
    cm_param_sets = nothing,
    dim_order  = nothing,
)
    _μ = _resolveRequiredAlias(μ, mean, "μ", "mean")
    _σ = _resolveRequiredAlias(σ, sd,   "σ", "sd")
    _Σ = _resolveOptionalAlias(Σ, cov,  "Σ", "cov")

    n_t  = _axisSize(times)
    n_v  = _axisSize(variables)
    n_c  = _axisSize(conditions)
    n_ps = _axisSize(cm_param_sets)

    _μ4 = _reshapeTo4D(_μ, n_t, n_v, n_c, n_ps, times, variables, conditions, cm_param_sets, dim_order)
    _σ4 = _reshapeTo4D(_σ, n_t, n_v, n_c, n_ps, times, variables, conditions, cm_param_sets, dim_order)

    size(_μ4) == size(_σ4) ||
        throw(ArgumentError("μ and σ must have the same shape; got $(size(_μ4)) vs $(size(_σ4))"))

    _var_labels  = _axisLabels(variables,  n_v,  "y")
    _cond_labels = _axisLabels(conditions, n_c,  "c")
    _ps_labels   = _axisLabels(cm_param_sets, n_ps, "ps")

    !isnothing(_Σ) && _validateCovariance(_Σ, size(_μ4, 1), size(_μ4, 2), size(_μ4, 3), size(_μ4, 4))

    T = float(eltype(_μ4))
    return CMData{T}(
        convert(Array{T,4}, _μ4),
        convert(Array{T,4}, _σ4),
        isnothing(_Σ) ? nothing : convert(Array{T}, _Σ),
        isnothing(times) ? nothing : convert(Vector{T}, times),
        _var_labels,
        _cond_labels,
        _ps_labels,
    )
end

# ── private helpers ───────────────────────────────────────────────────────────

function _resolveRequiredAlias(unicode_val, ascii_val, unicode_name, ascii_name)
    !isnothing(unicode_val) && !isnothing(ascii_val) &&
        throw(ArgumentError("Supply either `$unicode_name` or `$ascii_name`, not both"))
    val = !isnothing(unicode_val) ? unicode_val : ascii_val
    isnothing(val) && throw(ArgumentError("Must supply `$unicode_name` (or `$ascii_name`)"))
    return val
end

function _resolveOptionalAlias(unicode_val, ascii_val, unicode_name, ascii_name)
    !isnothing(unicode_val) && !isnothing(ascii_val) &&
        throw(ArgumentError("Supply either `$unicode_name` or `$ascii_name`, not both"))
    return !isnothing(unicode_val) ? unicode_val : ascii_val
end

_axisSize(::Nothing)         = 1
_axisSize(n::Integer)        = Int(n)
_axisSize(v::AbstractVector) = length(v)

function _axisLabels(kwarg, n::Int, prefix::String)
    kwarg isa AbstractVector && return String.(kwarg)
    return n == 1 ? ["$(prefix)1"] : ["$(prefix)$(i)" for i in 1:n]
end

# Reshape A to canonical 4-D [n_t, n_v, n_c, n_ps].
#
# Exactly ndims(A) of the four axis kwargs must be non-nothing. Each non-nothing kwarg
# identifies one axis. The N present axes are matched to the N array dimensions either
# automatically (by unique size) or via the explicit dim_order argument. The result is
# permuted into canonical order and reshaped to 4-D.
function _reshapeTo4D(A::AbstractArray, n_t, n_v, n_c, n_ps,
                      times_kwarg, variables_kwarg, conditions_kwarg, cm_param_sets_kwarg,
                      dim_order)
    full_shape = (n_t, n_v, n_c, n_ps)
    N = ndims(A)

    # Collect present axes in canonical order
    present_syms  = Symbol[]
    present_sizes = Int[]
    if !isnothing(times_kwarg); push!(present_syms, :times);      push!(present_sizes, n_t);  end
    if !isnothing(variables_kwarg); push!(present_syms, :variables);  push!(present_sizes, n_v);  end
    if !isnothing(conditions_kwarg); push!(present_syms, :conditions); push!(present_sizes, n_c);  end
    if !isnothing(cm_param_sets_kwarg); push!(present_syms, :cm_param_sets); push!(present_sizes, n_ps); end
    n_present = length(present_syms)

    n_present == N ||
        throw(ArgumentError(
            "$(N)-D μ/σ requires exactly $N non-nothing axis kwargs " *
            "(got $n_present: [$(join(present_syms, ", "))])"
        ))

    present_dict = Dict(zip(present_syms, present_sizes))

    # Determine which axis occupies each input dimension
    dim_axes = if !isnothing(dim_order)
        _dimAxesFromOrder(A, [Symbol(s) for s in dim_order], present_dict)
    elseif length(unique(present_sizes)) < n_present
        dup = unique(s for s in present_sizes if count(==(s), present_sizes) > 1)
        throw(ArgumentError(
            "Axis sizes $dup appear more than once among the present kwargs " *
            "$(present_syms); supply `dim_order` to resolve the ambiguity.\n" *
            "  Example: dim_order = $(present_syms)"
        ))
    else
        _dimAxesFromSizes(A, present_dict)
    end

    # Build permutation to canonical order [:times, :variables, :conditions, :cm_param_sets]
    canonical = [:times, :variables, :conditions, :cm_param_sets]
    perm = [findfirst(==(sym), dim_axes)
            for sym in canonical if haskey(present_dict, sym)]

    A_ordered = perm == collect(1:N) ? A : permutedims(A, perm)
    return reshape(A_ordered, full_shape)
end

# Match array dims to axes by unique size.
function _dimAxesFromSizes(A::AbstractArray, present_dict::Dict{Symbol,Int})
    size_to_sym = Dict(v => k for (k, v) in present_dict)
    dim_axes = Vector{Symbol}(undef, ndims(A))
    for i in 1:ndims(A)
        s = size(A, i)
        haskey(size_to_sym, s) ||
            throw(ArgumentError(
                "dimension $i has size $s which does not match any present axis size " *
                "(present: $(join(["$k → size $v" for (k, v) in present_dict], ", ")))"
            ))
        dim_axes[i] = size_to_sym[s]
    end
    # Verify bijection: every present axis matched exactly once
    for sym in keys(present_dict)
        sym in dim_axes ||
            throw(ArgumentError(
                "axis :$sym (size $(present_dict[sym])) was not matched to any array " *
                "dimension; check that the array shape $(size(A)) is consistent with " *
                "the axis sizes"
            ))
    end
    return dim_axes
end

# Match array dims to axes via explicit dim_order.
function _dimAxesFromOrder(A::AbstractArray, dim_syms::Vector{Symbol},
                           present_dict::Dict{Symbol,Int})
    N = ndims(A)
    length(dim_syms) == N ||
        throw(ArgumentError(
            "dim_order has $(length(dim_syms)) entries but array has $N dimensions"
        ))
    length(unique(dim_syms)) == N ||
        throw(ArgumentError("dim_order has repeated axis names; each axis must appear once"))
    for (i, sym) in enumerate(dim_syms)
        haskey(present_dict, sym) ||
            throw(ArgumentError(
                "dim_order refers to :$sym which is not among the non-nothing axis kwargs " *
                "(present: $(collect(keys(present_dict))))"
            ))
        size(A, i) == present_dict[sym] ||
            throw(ArgumentError(
                "dim_order says dimension $i is :$sym (expected size $(present_dict[sym])) " *
                "but the array has size $(size(A, i)) in that dimension"
            ))
    end
    return dim_syms
end

function _validateCovariance(Σ, n_t, n_v, n_c, n_ps)
    ndims(Σ) == 5 ||
        throw(ArgumentError(
            "Σ must be a 5-D array [n_variables, n_variables, n_times, n_conditions, n_cm_param_sets]; " *
            "got $(ndims(Σ))-D"
        ))
    size(Σ) == (n_v, n_v, n_t, n_c, n_ps) ||
        throw(ArgumentError("Σ shape must be ($n_v, $n_v, $n_t, $n_c, $n_ps); got $(size(Σ))"))
end

# ── convenience accessors ─────────────────────────────────────────────────────

n_times(d::CMData)      = size(d.μ, 1)
n_variables(d::CMData)  = size(d.μ, 2)
n_conditions(d::CMData) = size(d.μ, 3)
n_cm_param_sets(d::CMData) = size(d.μ, 4)

# Defaults for AbstractCMData: derived from other required accessors.
# Custom subtypes get these for free if they implement _times and _conditions.
function n_times(d::AbstractCMData)
    times = _times(d)
    return isnothing(times) ? 1 : length(times)
end
n_conditions(d::AbstractCMData) = length(_conditions(d))

"""
    n_times(data::AbstractCMData) -> Int

Number of time points in `data`. It is 1 when the data have no time axis.

Works on a [`CMData`](@ref), a [`CMDataSlice`](@ref), and any [`AbstractCMData`](@ref) subtype.

# Example
```jldoctest
julia> data = CMData(mean = zeros(6, 2), sd = ones(6, 2), times = collect(0.0:5.0), variables = 2);

julia> n_times(data)
6
```

# Extended help

## Developer notes

The fallback for a custom [`AbstractCMData`](@ref) subtype is `length(SmoreBase._times(data))`,
or 1 when `_times` returns `nothing`. Define `_times`, not `n_times`.
"""
n_times

"""
    n_variables(data) -> Int

Number of output variables in `data`, a [`CMData`](@ref) or a [`CMDataSlice`](@ref).

# Example
```jldoctest
julia> data = CMData(mean = zeros(6, 2), sd = ones(6, 2), times = collect(0.0:5.0), variables = 2);

julia> n_variables(data)
2
```

# Extended help

## Developer notes

There is no fallback for a custom [`AbstractCMData`](@ref) subtype, and fitting does not call
this function. Define it on a custom type only for your own use.
"""
n_variables

"""
    n_conditions(data::AbstractCMData) -> Int

Number of experimental conditions in `data`.

Works on a [`CMData`](@ref), a [`CMDataSlice`](@ref), and any [`AbstractCMData`](@ref) subtype.

# Example
```jldoctest
julia> data = CMData(mean = zeros(6, 3), sd = ones(6, 3), times = collect(0.0:5.0),
                     conditions = ["control", "low", "high"]);

julia> n_conditions(data)
3
```

# Extended help

## Developer notes

The fallback for a custom [`AbstractCMData`](@ref) subtype is
`length(SmoreBase._conditions(data))`. Define `_conditions`, not `n_conditions`.
"""
n_conditions

"""
    n_cm_param_sets(data) -> Int

Number of CM parameter sets in `data`. [`fitSurrogate`](@ref) runs one fit per CM parameter set.

Defined for [`CMData`](@ref). It is not defined for a slice ([`AbstractCMDataSlice`](@ref)), which
holds exactly one CM parameter set.

# Example
```jldoctest
julia> data = CMData(mean = zeros(6, 4), sd = ones(6, 4), times = collect(0.0:5.0), cm_param_sets = 4);

julia> n_cm_param_sets(data)
4
```

# Extended help

## Developer notes

A custom [`AbstractCMData`](@ref) subtype must define this method; there is no fallback.
"""
n_cm_param_sets

"""
    _times(d::AbstractCMData) -> Union{Nothing, Vector}

Return the time grid for `d`, or `nothing` if the time axis is absent.
Default implementation returns `nothing`; `CMData` overrides with its `times` field.
Custom subtypes may override to expose their own time grid.
"""
_times(::AbstractCMData)          = nothing
_times(d::CMData)                 = d.times

"""
    _variableLabels(d::AbstractCMData) -> Union{Nothing, Vector{String}}

Return the variable labels for `d`, or `nothing` if unlabeled.
Default returns `nothing`; `CMData` overrides with its `variable_labels` field.
"""
_variableLabels(::AbstractCMData) = nothing
_variableLabels(d::CMData)        = d.variable_labels

"""
    _conditionLabels(d::AbstractCMData) -> Union{Nothing, Vector{String}}

Return the condition labels for `d`, or `nothing` if unlabeled.
Default returns `nothing`; `CMData` overrides with its `condition_labels` field.
"""
_conditionLabels(::AbstractCMData) = nothing
_conditionLabels(d::CMData)        = d.condition_labels

"""
    _conditions(d::AbstractCMData) -> ConditionSpec

Return the experimental conditions for `d` as a `ConditionSpec`.
The default returns `ConditionSpec()` (single `"default"` condition).
Custom `AbstractCMData` subtypes with multiple conditions must override this method.
`CMData` overrides with its `condition_labels` field.
"""
_conditions(::AbstractCMData) = ConditionSpec()
_conditions(d::CMData)        = ConditionSpec(d.condition_labels)

"""
    _cmParamSetLabels(d::AbstractCMData) -> Union{Nothing, Vector{String}}

Return the CM parameter set labels for `d`, or `nothing` if unlabeled.
Default returns `nothing`; `CMData` overrides with its `cm_param_set_labels` field.
"""
_cmParamSetLabels(::AbstractCMData) = nothing
_cmParamSetLabels(d::CMData)        = d.cm_param_set_labels

# ── CMDataSlice ───────────────────────────────────────────────────────────────

"""
    CMDataSlice(μ, σ, Σ, times, variable_labels, condition_labels, cm_param_set_label)
    CMDataSlice{T}(μ, σ, Σ, times, variable_labels, condition_labels, cm_param_set_label)

The data of one CM parameter set of a [`CMData`](@ref), as views into the parent arrays: no data
are copied. This is the `data_slice` that the function wrapped by a [`CustomLoss`](@ref) receives.

SmoreBase.jl creates slices itself during fitting, with the internal
`SmoreBase._sliceCmParamSet(data::CMData, i)`. Construct one directly only when you implement
that function for your own [`AbstractCMData`](@ref) subtype.

The array types are type parameters (`M`, `S`, `C`), so field access is type-stable and
`_computeLoss` does not dispatch at run time. They are inferred by the positional constructor
`CMDataSlice(μ, σ, Σ, times, variable_labels, condition_labels, cm_param_set_label)`;
`CMDataSlice{T}(…)` converts the arrays to element type `T` first. In method signatures,
`CMDataSlice{Float64}` matches every `Float64` slice.

# Fields
- `μ` — mean view `[n_times, n_variables, n_conditions]`
- `σ` — noise view (same shape as `μ`)
- `Σ` — optional full-covariance view `[n_variables, n_variables, n_times, n_conditions]`, or `nothing`
- `times` — shared reference to the parent time grid, or `nothing`
- `variable_labels`, `condition_labels` — shared references to parent label vectors, or `nothing`
- `cm_param_set_label` — label string for this CM parameter set, or `nothing`

# Example
```jldoctest
julia> data = CMData(mean = zeros(6, 3), sd = ones(6, 3), times = collect(0.0:5.0), cm_param_sets = 3);

julia> slice = SmoreBase._sliceCmParamSet(data, 2);

julia> size(slice.μ), slice.cm_param_set_label
((6, 1, 1), "ps2")

julia> n_times(slice), n_variables(slice), n_conditions(slice)
(6, 1, 1)
```
"""
struct CMDataSlice{
    T<:Real,
    M<:AbstractArray{T,3},
    S<:AbstractArray{T,3},
    C<:Union{Nothing,AbstractArray{T,4}},
} <: AbstractCMDataSlice
    μ::M                                        # [n_times, n_variables, n_conditions]
    σ::S
    Σ::C                                        # [n_variables, n_variables, n_times, n_conditions]
    times::Union{Nothing,Vector{T}}
    variable_labels::Union{Nothing,Vector{String}}
    condition_labels::Union{Nothing,Vector{String}}
    cm_param_set_label::Union{Nothing,String}

    function CMDataSlice(
        μ::AbstractArray{T,3},
        σ::AbstractArray{T,3},
        Σ::Union{Nothing,AbstractArray{T,4}},
        times,
        variable_labels,
        condition_labels,
        cm_param_set_label,
    ) where {T<:Real}
        return new{T,typeof(μ),typeof(σ),typeof(Σ)}(
            μ, σ, Σ, times, variable_labels, condition_labels, cm_param_set_label,
        )
    end
end

function CMDataSlice{T}(μ, σ, Σ, times, variable_labels, condition_labels, cm_param_set_label) where {T<:Real}
    return CMDataSlice(
        convert(AbstractArray{T,3}, μ),
        convert(AbstractArray{T,3}, σ),
        isnothing(Σ) ? nothing : convert(AbstractArray{T,4}, Σ),
        times, variable_labels, condition_labels, cm_param_set_label,
    )
end

"""
    _sliceCmParamSet(data::CMData, pi::Int) -> CMDataSlice

Return a zero-copy view of `data` restricted to the CM parameter set with index `pi`.

Custom `AbstractCMData` subtypes must implement their own method returning an
`AbstractCMDataSlice`. The slice is passed to `_computeLoss` and to user-supplied
`CustomLoss` functions as the `data` argument.
"""
function _sliceCmParamSet(data::CMData, pi::Int)
    return CMDataSlice(
        @view(data.μ[:, :, :, pi]),
        @view(data.σ[:, :, :, pi]),
        isnothing(data.Σ) ? nothing : @view(data.Σ[:, :, :, :, pi]),
        _times(data),
        _variableLabels(data),
        _conditionLabels(data),
        _cmParamSetLabels(data)[pi],
    )
end

n_times(d::CMDataSlice)      = size(d.μ, 1)
n_variables(d::CMDataSlice)  = size(d.μ, 2)
n_conditions(d::CMDataSlice) = size(d.μ, 3)

_times(d::CMDataSlice)           = d.times
_variableLabels(d::CMDataSlice)  = d.variable_labels
_conditionLabels(d::CMDataSlice) = d.condition_labels

"""
    _mean(d::AbstractCMDataSlice) -> AbstractArray

Return the mean array for this slice, shape `[n_times, n_variables, n_conditions]`.

Custom `AbstractCMDataSlice` subtypes must implement this method to use `GaussianNLL`.
Field names may use any convention — Unicode is not required.
"""
_mean(d::CMDataSlice) = d.μ

"""
    _sd(d::AbstractCMDataSlice) -> AbstractArray

Return the standard-deviation array for this slice, same shape as `_mean`.

Custom `AbstractCMDataSlice` subtypes must implement this method to use `GaussianNLL`.
"""
_sd(d::CMDataSlice) = d.σ

"""
    _cov(d::AbstractCMDataSlice) -> Union{Nothing, AbstractArray}

Return the full covariance array for this slice
(`[n_variables, n_variables, n_times, n_conditions]`), or `nothing` for independent noise.

Custom `AbstractCMDataSlice` subtypes must implement this method to use `GaussianNLL`.
"""
_cov(d::CMDataSlice) = d.Σ
