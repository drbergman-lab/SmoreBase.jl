"""
    quantifyUncertainty(method, problem, fitResult; executor = :serial) -> Vector{ProfileLikelihoodResult}
    quantifyUncertainty(method, problem, fitResult, cm_param_set_index::Integer) -> ProfileLikelihoodResult
    quantifyUncertainty(method, problem, fitResult, cm_param_set_indices::AbstractVector{<:Integer}; executor = :serial) -> Vector{ProfileLikelihoodResult}

Quantify the uncertainty of the fitted surrogate model (SM) parameters, for all CM parameter
sets, for one, or for a chosen subset. With `method = ProfileLikelihood()` the result holds a
profile likelihood and a confidence interval (CI) for every SM parameter.

This is the step after [`fitSurrogate`](@ref). Its results go to
[`sampleSMPredictions`](@ref), and to SmoreFit.jl and SmoreGSA.jl.

The three forms differ in which CM parameter sets they treat and in what they return:
- no index — every CM parameter set of `problem.data`. Returns a `Vector` with one
  [`ProfileLikelihoodResult`](@ref) per CM parameter set, in the order of the data, also when
  there is only one CM parameter set
- `cm_param_set_index::Integer` — one CM parameter set. Returns a single
  `ProfileLikelihoodResult`, not a vector
- `cm_param_set_indices::AbstractVector{<:Integer}` — the listed CM parameter sets, in the
  listed order. Returns a `Vector`

How the profile values are laid out, how a CI end is found, what an open CI side is, and the
`bounds` option are described under [`ProfileLikelihood`](@ref).

# Arguments
- `method` — the method and its settings, an [`AbstractUQMethod`](@ref) such as
  `ProfileLikelihood()`
- `problem` — the [`SMFitProblem`](@ref) (SM, CM data, prior, loss)
- `fitResult` — the [`SMFitResult`](@ref) from `fitSurrogate`. It may be left out (see the
  `fitResult`-free forms): the fit is then run first, from the prior medians, and stored in the
  `fit_result` field of each result

# Keyword arguments
- `executor` — how the CM parameter sets are profiled: `:serial` (default), `:threads`,
  `:distributed`, or any function that behaves like `map`, exactly as for
  [`fitSurrogate`](@ref). The forms that take a single `cm_param_set_index` do not accept it

The data must have a time axis: the result stores the data's time grid, and a
[`CMData`](@ref) built without `times` cannot be profiled.

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = hcat(logistic(t, [0.4, 4.0], "c1"), logistic(t, [0.6, 4.0], "c1")),
                     sd = fill(0.05, length(t), 2), times = t, cm_param_sets = 2);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> fit = fitSurrogate(problem);

julia> uq_all = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, fit);  # every CM parameter set

julia> length(uq_all)
2

julia> uq_one = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, fit, 2);  # just the second

julia> [curve.parameter_name for curve in uq_one.profiles]
2-element Vector{String}:
 "r"
 "K"

julia> curve = uq_one.profiles[1];

julia> curve.ci_lower < 0.6 < curve.ci_upper   # both sides bounded
true
```

# Extended help

## Developer notes

To add a method, define `MyMethod <: AbstractUQMethod` and
`quantifyUncertainty(::MyMethod, ::SMFitProblem, ::SMFitResult, ...)` methods returning a
subtype of [`SMUQResult`](@ref). Each existing method has one fixed return type; the no-index
form calls the vector form with `1:n_cm_param_sets(problem.data)`, which maps the
single-index form over the indices with the resolved executor.
"""
function quantifyUncertainty(method::ProfileLikelihood, problem::SMFitProblem, fitResult::SMFitResult;
                              executor = :serial)
    return quantifyUncertainty(method, problem, fitResult, 1:n_cm_param_sets(problem.data); executor)
end

function quantifyUncertainty(method::ProfileLikelihood, problem::SMFitProblem, fitResult::SMFitResult,
                              cm_param_set_indices::AbstractVector{<:Integer}; executor = :serial)
    map_fn = _resolveExecutor(executor)
    return Vector{ProfileLikelihoodResult{Float64}}(
        map_fn(i -> quantifyUncertainty(method, problem, fitResult, i), cm_param_set_indices)
    )
end

"""
    quantifyUncertainty(method, problem::SMFitProblem; executor = :serial) -> Vector{ProfileLikelihoodResult}
    quantifyUncertainty(method, problem::SMFitProblem, cm_param_set_index::Integer) -> ProfileLikelihoodResult
    quantifyUncertainty(method, problem::SMFitProblem, cm_param_set_indices::AbstractVector{<:Integer}; executor = :serial) -> Vector{ProfileLikelihoodResult}

`fitResult`-free forms: fit `problem` first with [`fitSurrogate`](@ref), starting from the prior
medians, then profile around the fitted values. The fit is kept: it is the `fit_result` field of
each returned [`ProfileLikelihoodResult`](@ref).

The `executor` keyword applies to the fit as well as to the profiling. The single-index form
takes no `executor` and fits serially. In every form the fit covers all CM parameter sets of the
data, whichever of them are then profiled.

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, 1);  # fits, then profiles

julia> round.(uq.fit_result.parameters; digits = 2)
1×2 Matrix{Float64}:
 0.6  4.0
```
"""
function quantifyUncertainty(method::ProfileLikelihood, problem::SMFitProblem; executor = :serial)
    fitResult = fitSurrogate(problem; executor)
    return quantifyUncertainty(method, problem, fitResult; executor)
end

function quantifyUncertainty(method::ProfileLikelihood, problem::SMFitProblem,
                              cm_param_set_index::Integer)
    fitResult = fitSurrogate(problem)
    return quantifyUncertainty(method, problem, fitResult, cm_param_set_index)
end

function quantifyUncertainty(method::ProfileLikelihood, problem::SMFitProblem,
                              cm_param_set_indices::AbstractVector{<:Integer}; executor = :serial)
    fitResult = fitSurrogate(problem; executor)
    return quantifyUncertainty(method, problem, fitResult, cm_param_set_indices; executor)
end

function quantifyUncertainty(
    method::ProfileLikelihood,
    problem::SMFitProblem,
    fitResult::SMFitResult,
    cm_param_set_index::Integer,
)
    n_params = length(problem.prior)
    lb = !isnothing(method.bounds) ? _lowerBounds(method.bounds) : _lowerBounds(problem.prior)
    ub = !isnothing(method.bounds) ? _upperBounds(method.bounds) : _upperBounds(problem.prior)

    bad = findall(i -> isinf(lb[i]) || isinf(ub[i]), 1:n_params)
    if !isempty(bad)
        names_str = join([problem.prior.names[i] for i in bad], ", ")
        @warn "Profile sweep range is unbounded for parameter(s): $names_str. " *
              "Pass explicit `bounds::ParameterPrior` to `ProfileLikelihood` to set finite sweep limits."
        throw(ArgumentError(
            "Cannot build profile grid: parameter(s) [$names_str] have infinite sweep bounds. " *
            "Provide finite bounds via `ProfileLikelihood(bounds = ParameterPrior(lower, upper))`."
        ))
    end

    p_mle      = fitResult.parameters[cm_param_set_index, :]
    L_star     = -fitResult.errors[cm_param_set_index]     # errors store the objective (= -LL)
    threshold  = L_star - 0.5 * quantile(Chisq(1), method.confidence_level)
    data_slice = _sliceCmParamSet(problem.data, cm_param_set_index)
    conditions = _conditions(problem.data)

    profiles = Vector{ProfileCurve{Float64}}(undef, n_params)

    outside = findall(i -> !(lb[i] <= p_mle[i] <= ub[i]), 1:n_params)
    if !isempty(outside)
        details = join(["$(problem.prior.names[i]) = $(p_mle[i]) (range [$(lb[i]), $(ub[i])])"
                        for i in outside], ", ")
        throw(ArgumentError(
            "The profile range must contain the fitted values, but for CM parameter set " *
            "$cm_param_set_index these lie outside it: $details. Widen `bounds` in " *
            "`ProfileLikelihood`, or leave it as `nothing` to use the prior range."
        ))
    end

    for i in 1:n_params
        mle_val = p_mle[i]

        grid, center_idx = if mle_val == lb[i]
            collect(range(mle_val, ub[i]; length = method.n_points)), 1
        elseif mle_val == ub[i]
            collect(range(lb[i], mle_val; length=method.n_points)), method.n_points
        else
            method.n_points > 2 || throw(ArgumentError(
                "`n_points` must be at least 3 when the fitted value of " *
                "$(problem.prior.names[i]) lies inside its range, so the profile can go " *
                "both ways from it (got $(method.n_points))."
            ))
            # Proportional split: allocate grid points in proportion to distance from MLE to each boundary
            frac_left = (mle_val - lb[i]) / (ub[i] - lb[i])
            n_left = min(method.n_points - 2, # leave at least 2 points for the right side (including MLE)
                max(1, # ensure at least 1 point on the left side (excluding MLE)
                    round(Int, frac_left * (method.n_points - 1))
                )
            ) # excluding the MLE point, how many points to the left
            n_right = method.n_points - n_left - 1   # excluding the MLE point, how many points to the right

            left_grid = collect(range(lb[i], mle_val; length=n_left + 1))  # include MLE point
            right_grid = collect(range(mle_val, ub[i]; length=n_right + 1))  # include MLE point
            [left_grid; right_grid[2:end]], n_left + 1  # deduplicate MLE point → n_points total
        end

        lls        = Vector{Float64}(undef, method.n_points)
        opt_params = Matrix{Float64}(undef, method.n_points, n_params)

        # Evaluate the MLE grid point
        lls[center_idx], opt_params[center_idx, :] =
            _profileLL(problem.sm, data_slice, copy(p_mle), conditions, problem.loss, i, mle_val, lb, ub)

        # Left scan: outward from MLE toward lb
        p_warm = opt_params[center_idx, :]
        for j in (center_idx-1):-1:1
            lls[j], opt_params[j, :] =
                _profileLL(problem.sm, data_slice, p_warm, conditions, problem.loss, i, grid[j], lb, ub)
            p_warm = opt_params[j, :]
        end

        # Right scan: outward from MLE toward ub
        p_warm = opt_params[center_idx, :]
        for j in (center_idx + 1):method.n_points
            lls[j], opt_params[j, :] =
                _profileLL(problem.sm, data_slice, p_warm, conditions, problem.loss, i, grid[j], lb, ub)
            p_warm = opt_params[j, :]
        end

        ci_lower, ci_upper = _computeCI(grid, lls, threshold; parameter_name = problem.prior.names[i])

        profiles[i] = ProfileCurve{Float64}(
            i,
            problem.prior.names[i],
            grid,
            lls,
            opt_params,
            ci_lower,
            ci_upper,
            threshold,
            L_star,
        )
    end

    return ProfileLikelihoodResult{Float64}(profiles, fitResult, _times(problem.data), method)
end

# Compute the profile log-likelihood at a fixed value `v` for parameter `fixed_idx`.
# Re-optimizes all remaining parameters within their bounds.
function _profileLL(
    sm::AbstractSurrogateModel,
    data_slice::AbstractCMDataSlice,
    p_init::Vector{Float64},
    conditions::ConditionSpec,
    loss::AbstractLoss,
    fixed_idx::Int,
    fixed_val::Float64,
    lb::Vector{Float64},
    ub::Vector{Float64},
)
    n_params = length(p_init)

    # Indices of free (non-fixed) parameters
    free_idx = setdiff(1:n_params, fixed_idx)

    # If all parameters are fixed (n_params == 1), evaluate directly
    if isempty(free_idx)
        p_full = copy(p_init)
        p_full[fixed_idx] = fixed_val
        obj = _buildObjective(sm, data_slice, conditions, loss)
        return -obj(p_full, nothing), p_full
    end

    p_init_free = p_init[free_idx]
    lb_free     = lb[free_idx]
    ub_free     = ub[free_idx]

    full_obj = _buildObjective(sm, data_slice, conditions, loss)

    function reduced_obj(p_free, _hyper)
        T = eltype(p_free)
        p_full = Vector{T}(undef, n_params)
        p_full[free_idx]  = p_free
        p_full[fixed_idx] = T(fixed_val)
        return full_obj(p_full, nothing)
    end

    opt_fn = OptimizationFunction(reduced_obj, Optimization.AutoForwardDiff())
    prob   = OptimizationProblem(opt_fn, collect(Float64, p_init_free), nothing;
                                 lb = lb_free, ub = ub_free)
    sol    = solve(prob, Fminbox(LBFGS()))

    p_full = Vector{Float64}(undef, n_params)
    p_full[free_idx]  = sol.u
    p_full[fixed_idx] = fixed_val
    return -sol.objective, p_full
end
