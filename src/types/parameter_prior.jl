"""
    ParameterPrior(lower, upper; names = ["p1", "p2", …])
    ParameterPrior(distributions, names)

The prior on the surrogate model (SM) parameters: one univariate distribution and one name per
parameter. `length(prior)` is the number of parameters.

- `ParameterPrior(lower, upper; names)` takes the two ends of the prior range of each parameter
  and stores `Uniform(lower[i], upper[i])`. Every `lower[i]` must be strictly less than
  `upper[i]`, and the two vectors must have the same length; otherwise an `ArgumentError` is
  thrown.
- `ParameterPrior(distributions, names)` takes one `Distributions.UnivariateDistribution` per
  parameter, and `names` as a `Vector{String}` (positional, no default).

Fitting and profiling use two things from each distribution. Its support (`minimum` and
`maximum`) is the prior range: the bounds of the optimization in [`fitSurrogate`](@ref) and the
range swept by [`ProfileLikelihood`](@ref). Its median is the default starting value of the fit.
The density itself does not enter the fit, which maximizes the likelihood alone. Give every
distribution a bounded support (`Uniform`, or `truncated(...)`): profiling throws an
`ArgumentError` when a range end is infinite.

# Fields
- `distributions` — one `UnivariateDistribution` per SM parameter
- `names` — the SM parameter names

# Examples
```jldoctest
julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> length(prior), prior.names
(2, ["r", "K"])

julia> extrema(prior.distributions[1])   # the prior range of r
(0.01, 2.0)
```

One distribution per parameter (this form needs `using Distributions`):

```julia
using Distributions
prior = ParameterPrior(
    [truncated(Normal(1.0, 0.5), 0.0, 2.0), Uniform(1.0, 20.0)],
    ["r", "K"],
)
```

# Extended help

## Developer notes

For code that reads a prior: the bounds are read with the internal
`SmoreBase._lowerBounds(prior)` and `SmoreBase._upperBounds(prior)`. Neither constructor checks
that `names` has one entry per distribution.
"""
struct ParameterPrior
    distributions::Vector{<:UnivariateDistribution}
    names::Vector{String}
end

function ParameterPrior(
    lower::AbstractVector,
    upper::AbstractVector;
    names::Vector{String} = ["p$i" for i in eachindex(lower)],
)
    length(lower) == length(upper) ||
        throw(ArgumentError("lower and upper must have the same length"))
    all(lower .< upper) ||
        throw(ArgumentError("all lower bounds must be strictly less than upper bounds"))
    return ParameterPrior(
        UnivariateDistribution[Uniform(Float64(l), Float64(u)) for (l, u) in zip(lower, upper)],
        names,
    )
end

_lowerBounds(prior::ParameterPrior) = Float64[minimum(d) for d in prior.distributions]
_upperBounds(prior::ParameterPrior) = Float64[maximum(d) for d in prior.distributions]

Base.length(prior::ParameterPrior) = length(prior.distributions)
