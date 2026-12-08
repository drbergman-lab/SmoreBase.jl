"""
    AbstractLoss

Abstract supertype of the loss functions that [`fitSurrogate`](@ref) minimizes. A loss compares
a surrogate model (SM) prediction with the complex model (CM) data of one CM parameter set under
one condition; the objective of a fit is the sum over conditions.

SmoreBase.jl provides [`GaussianNLL`](@ref) (the default) and [`CustomLoss`](@ref), which wraps
a function you supply.

# Example
```jldoctest
julia> GaussianNLL() isa AbstractLoss
true
```
"""
abstract type AbstractLoss end

"""
    GaussianNLL()

Gaussian negative log-likelihood, the default loss of an [`SMFitProblem`](@ref). It takes no
arguments.

For data without a covariance (`Σ === nothing` in the [`CMData`](@ref)), the loss of one
condition is

`NLL = 0.5 * sum((pred - μ)^2 / σ^2) + 0.5 * sum(log(2π σ^2))`

summed over times and variables, where `pred` is the SM prediction `[n_times × n_variables]`.
`pred` must have the same size as the data of one condition; otherwise a `DimensionMismatch` is
thrown. Every `σ` must be positive and finite: `SMFitProblem` checks this for a `CMData`.

For data with a covariance, the loss is the multivariate Gaussian negative log-likelihood of the
residual at each time, with that time's `[n_variables × n_variables]` covariance, summed over
times. `σ` is not read.

# Example
```jldoctest
julia> data = CMData(mean = [1.0, 2.0, 3.0], sd = [0.5, 0.5, 0.5], times = [0.0, 1.0, 2.0]);

julia> sm = CustomSurrogateModel(fn = (t, p, condition) -> reshape(p[1] .+ p[2] .* t, :, 1));

julia> problem = SMFitProblem(sm, data, ParameterPrior([0.0, 0.0], [5.0, 5.0]; names = ["a", "b"]));

julia> problem.loss
GaussianNLL()
```
"""
struct GaussianNLL <: AbstractLoss end

"""
    CustomLoss(fn)

A loss defined by the function `fn`, used in place of [`GaussianNLL`](@ref) by passing
`loss = CustomLoss(fn)` to [`SMFitProblem`](@ref).

`fn` is called as `fn(A_pred, data_slice, condition_idx)` and returns a number:

- `A_pred` — the surrogate model (SM) prediction for the current condition,
  `[n_times × n_variables]`
- `data_slice` — the data of the CM parameter set being fitted, an
  [`AbstractCMDataSlice`](@ref); for a [`CMData`](@ref) it is a [`CMDataSlice`](@ref) with fields
  `μ` and `σ` of shape `[n_times, n_variables, n_conditions]`
- `condition_idx` — the index of the current condition along the slice's condition axis

The objective of a fit is the sum of `fn` over the conditions. During fitting `A_pred` holds
`ForwardDiff.Dual` numbers, so `fn` must accept any `Real` element type.

[`quantifyUncertainty`](@ref) treats the negative of the loss as a log-likelihood, so a
confidence interval has its stated level only if `fn` is a negative log-likelihood, up to an
additive constant.

# Example
Sum of squared residuals, ignoring the standard deviations:

```jldoctest
julia> sse(A_pred, data_slice, condition_idx) = sum(abs2, A_pred .- data_slice.μ[:, :, condition_idx]);

julia> data = CMData(mean = [1.0, 2.0, 3.0], sd = [0.5, 0.5, 0.5], times = [0.0, 1.0, 2.0]);

julia> sm = CustomSurrogateModel(fn = (t, p, condition) -> reshape(p[1] .+ p[2] .* t, :, 1));

julia> prior = ParameterPrior([0.0, 0.0], [5.0, 5.0]; names = ["a", "b"]);

julia> fit = fitSurrogate(SMFitProblem(sm, data, prior; loss = CustomLoss(sse)));

julia> round.(fit.parameters; digits = 2)
1×2 Matrix{Float64}:
 1.0  1.0
```
"""
struct CustomLoss{F} <: AbstractLoss
    fn::F
end

"""
    _computeLoss(loss, A_pred, data_slice, condition_idx) -> Float64

Compute scalar loss between SM prediction matrix `A_pred` (`[n_times × n_variables]`)
and the corresponding condition slice of `data_slice` at `condition_idx`.

`data_slice` must be an `AbstractCMDataSlice` — the view of one CM parameter set produced by
`_sliceCmParamSet`. The `cm_param_set_idx` dimension has already been dropped.
"""
function _computeLoss(
    ::GaussianNLL,
    A_pred::AbstractMatrix,
    data::AbstractCMDataSlice,
    ki::Int,
)
    Σ = _cov(data)
    if isnothing(Σ)
        return _gaussianNLLIndependent(A_pred, _mean(data), _sd(data), ki)
    else
        μ_view = @view _mean(data)[:, :, ki]
        nll = 0.0
        n_t = size(A_pred, 1)
        for ti in 1:n_t
            Σ_t = @view Σ[:, :, ti, ki]
            r = vec(A_pred[ti, :]) .- vec(μ_view[ti, :])
            nll += 0.5 * (logdet(Σ_t) + dot(r, Σ_t \ r) + size(Σ_t, 1) * log(2π))
        end
        return nll
    end
end

# Independent-noise Gaussian NLL for condition `ki`:
# `0.5 * Σ (A_pred - μ)² / σ² + 0.5 * Σ log(2π σ²)`, in one column-major pass (times fastest,
# then variables) with no temporary arrays. The squared-residual accumulator takes `A_pred`'s
# element type, so ForwardDiff `Dual`s pass through during fitting.
function _gaussianNLLIndependent(A_pred::AbstractMatrix, μ::AbstractArray, σ::AbstractArray, ki::Int)
    rows, cols = axes(A_pred)
    (rows, cols) == (axes(μ, 1), axes(μ, 2)) == (axes(σ, 1), axes(σ, 2)) || throw(DimensionMismatch(
        "prediction has size $(size(A_pred)), but the data's mean and sd have " *
        "$((size(μ, 1), size(μ, 2))) and $((size(σ, 1), size(σ, 2))) per condition"
    ))
    checkbounds(μ, rows, cols, ki)
    checkbounds(σ, rows, cols, ki)
    sq = zero(float(promote_type(eltype(A_pred), eltype(μ), eltype(σ))))
    lg = zero(float(eltype(σ)))
    @inbounds for j in cols, i in rows
        s   = σ[i, j, ki]
        sq += (A_pred[i, j] - μ[i, j, ki])^2 / s^2
        lg += log(2π * s^2)
    end
    return 0.5 * sq + 0.5 * lg
end

function _computeLoss(loss::CustomLoss, A_pred, data::AbstractCMDataSlice, ki::Int)
    return loss.fn(A_pred, data, ki)
end
