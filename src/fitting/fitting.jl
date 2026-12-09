"""
    fitSurrogate(problem::SMFitProblem; executor = :serial, optimOptions = (;)) -> SMFitResult
    fitSurrogate(problem::SMFitProblem, P0; executor = :serial, optimOptions = (;)) -> SMFitResult

Fit the surrogate model (SM) of `problem` to the complex model (CM) data, once per CM parameter
set, and return the fitted SM parameters as an [`SMFitResult`](@ref).

Each CM parameter set gets its own optimization: the loss, summed over the conditions, is
minimized over the prior range of the SM parameters with `Fminbox(LBFGS())` from Optim.jl (called
through Optimization.jl), with gradients from ForwardDiff.jl.

# Arguments
- `problem` — the [`SMFitProblem`](@ref): SM, CM data, prior and loss
- `P0` — the starting values of the optimization:
  - omitted — the median of each parameter's prior distribution, used for every CM parameter
    set. For a prior given as a range this is the midpoint of the range
  - an `AbstractVector` of length `n_sm_params` — one starting point, used for every CM
    parameter set
  - an `AbstractMatrix` `[n_cm_param_sets × n_sm_params]` — one starting point per CM parameter
    set (row `i` for CM parameter set `i`). A wrong size throws an `ArgumentError`

# Keyword arguments
- `executor` — how the fits of the CM parameter sets are run (default `:serial`):
  - `:serial` — one after another, with `map`
  - `:threads` — on several threads, with `ThreadsX.map`. Run `using ThreadsX` first, and start
    Julia with more than one thread
  - `:distributed` — on worker processes, with `Distributed.pmap`. Run `using Distributed` first,
    add workers, and load SmoreBase.jl and your model code on them with `@everywhere`
  - any function that behaves like `map`: it is called as `executor(f, 1:n_cm_param_sets)` and
    must return the results of `f` in order
  - any other symbol throws an `ArgumentError`
- `optimOptions` — a `NamedTuple` of keyword arguments passed on to Optimization.jl's `solve`
  (default `(;)`), for example `(; maxiters = 200)`

# Returns
An [`SMFitResult`](@ref). Row `i` of `parameters` holds the fitted SM parameters of CM parameter
set `i`, within the prior range.

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = hcat(logistic(t, [0.4, 4.0], "c1"), logistic(t, [0.6, 4.0], "c1")),
                     sd = fill(0.05, length(t), 2), times = t, cm_param_sets = 2);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> fit = fitSurrogate(problem);  # starting values: the prior medians

julia> round.(fit.parameters; digits = 2)
2×2 Matrix{Float64}:
 0.4  4.0
 0.6  4.0

julia> fit.initial_parameters
2×2 Matrix{Float64}:
 1.005  5.25
 1.005  5.25

julia> fit = fitSurrogate(problem, [0.5, 5.0]; executor = map);  # one starting point, a map-like executor

julia> round.(fit.parameters; digits = 2)
2×2 Matrix{Float64}:
 0.4  4.0
 0.6  4.0
```

# Extended help

## Developer notes

For anyone changing how the fits are run: the executor is resolved by `SmoreBase._resolveExecutor` in `src/fitting/parallel.jl`.
`:threads` and `:distributed` look the module up among the loaded modules at call time, so
neither ThreadsX.jl nor Distributed is a dependency of SmoreBase.jl. Each task returns
`(parameters, objective, converged, solution)` for one CM parameter set.
"""
function fitSurrogate(
    problem::SMFitProblem,
    P0::AbstractMatrix;
    executor                 = :serial,
    optimOptions::NamedTuple = (;),
)
    n_ps     = n_cm_param_sets(problem.data)
    n_params = length(problem.prior)

    size(P0, 1) == n_ps ||
        throw(ArgumentError("P0 has $(size(P0, 1)) rows but data has $n_ps cm_param_sets"))
    size(P0, 2) == n_params ||
        throw(ArgumentError("P0 has $(size(P0, 2)) columns but prior has $n_params parameters"))

    map_fn = _resolveExecutor(executor)
    params, errors, conv, opt_results = _fitAllCmParamSets(problem, P0, optimOptions, map_fn)

    return SMFitResult{Float64}(
        params,
        errors,
        convert(Matrix{Float64}, P0),
        problem.prior,
        conv,
        opt_results,
    )
end

function fitSurrogate(problem::SMFitProblem, P0::AbstractVector; kwargs...)
    n_ps = n_cm_param_sets(problem.data)
    P0_mat = repeat(reshape(collect(Float64, P0), 1, :), n_ps, 1)
    return fitSurrogate(problem, P0_mat; kwargs...)
end

function fitSurrogate(problem::SMFitProblem; kwargs...)
    P0 = median.(problem.prior.distributions)
    return fitSurrogate(problem, P0; kwargs...)
end
