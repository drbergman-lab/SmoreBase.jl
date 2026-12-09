"""
    ConditionSpec(labels::Vector{String})
    ConditionSpec(label::String)
    ConditionSpec()

The labels of the experimental conditions under which the complex model (CM) was run, for
example `"control"` and `"treated"`. `ConditionSpec()` is the single condition `"default"`.

A condition is only a label. The surrogate model (SM) gives it a meaning: for each condition, the
SM (its `pre_processor` first, then its function) is called with that label as the `condition`
argument, and it is up to the SM to change parameters or dynamics accordingly.

With a [`CMData`](@ref) you do not build a `ConditionSpec` yourself: the conditions are taken
from the `conditions` keyword of `CMData`. `length(spec)` is the number of conditions and
`spec[i]` the `i`-th label.

# Examples
```jldoctest
julia> spec = ConditionSpec(["control", "treated"]);

julia> length(spec), spec[2]
(2, "treated")

julia> ConditionSpec("monotherapy").labels
1-element Vector{String}:
 "monotherapy"

julia> ConditionSpec().labels
1-element Vector{String}:
 "default"
```

# Extended help

## Developer notes

A custom [`AbstractCMData`](@ref) subtype with more than one condition returns a
`ConditionSpec` from `SmoreBase._conditions(data)`; the fallback is `ConditionSpec()`.
"""
struct ConditionSpec
    labels::Vector{String}
end

ConditionSpec(label::String) = ConditionSpec([label])
ConditionSpec() = ConditionSpec(["default"])

Base.length(cs::ConditionSpec) = length(cs.labels)
Base.getindex(cs::ConditionSpec, i) = cs.labels[i]

