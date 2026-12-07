# Custom losses

`CustomLoss(fn)` replaces the default Gaussian negative log-likelihood with a function of your own.

## The function to write

!!! tierbrief
    `fn(prediction, data_slice, condition_idx)` returns a number: the mismatch between the
    surrogate model (SM) prediction and the complex model (CM) data for one condition of one
    CM parameter set.

!!! tierfull
    The arguments:

    - `prediction` is the SM output for the current condition, `[n_times × n_variables]`.
    - `data_slice` holds the data of the CM parameter set being fitted. For a
      [`CMData`](@ref) it is a [`CMDataSlice`](@ref): `data_slice.μ` and `data_slice.σ` are
      `[n_times, n_variables, n_conditions]`, `data_slice.Σ` is the covariance or `nothing`,
      and `data_slice.times` is the time grid. For a custom data type it is whatever that
      type's slice is (see [Custom CM data types](custom_data.md)).
    - `condition_idx` is the index of the current condition; use it to select from the third
      dimension of `μ` and `σ`.

    What the function must do:

    - Return a single real number. The fit minimizes the sum of these numbers over the
      conditions.
    - Work with automatic differentiation. During fitting `prediction` holds
      `ForwardDiff.Dual` numbers: write generic code, and do not copy the prediction into a
      `Float64` array.
    - Be a negative log-likelihood, up to an additive constant, if you want confidence
      intervals (CIs). [`quantifyUncertainty`](@ref) treats the negative of the loss as a
      log-likelihood and applies a fixed threshold to it. A loss on another scale, such as a
      plain sum of squares, still fits correctly, but the CIs from it do not have their stated
      level.

    Nothing about the data is checked for a custom loss; in particular the standard deviations
    are not required to be positive.

```@example customloss
using SmoreBase

# Laplace (double-exponential) negative log-likelihood: less sensitive to outliers than the
# Gaussian one. The data's σ is used as the scale b of the Laplace distribution.
function laplaceNLL(prediction, data_slice, condition_idx)
    μ = @view data_slice.μ[:, :, condition_idx]
    b = @view data_slice.σ[:, :, condition_idx]
    return sum(abs.(prediction .- μ) ./ b .+ log.(2 .* b))
end

loss = CustomLoss(laplaceNLL)
nothing # hide
```

!!! tierdev
    `CustomLoss{F}` stores the function in its `fn` field; `_computeLoss(::CustomLoss, ...)`
    in `src/types/loss.jl` calls it with the three arguments. The sum over conditions is in
    `_buildObjective` (`src/fitting/objective.jl`). `_validateLossData` has no method for
    `CustomLoss`, which is why no data check runs.

!!! tierjournal "2026-05-22 — The loss receives a slice, not the whole container"
    Decided: the function's signature is `fn(prediction, data_slice, condition_idx)`. It had
    also taken the index of the CM parameter set and the full data; the slice removes both.

!!! tierjournal "2026-06-22 — One way to customize the loss"
    Decided: the unused `custom_error_fn` field on the SM types was removed. It was documented
    as replacing the default loss, but nothing read it. A custom loss is a `CustomLoss` passed
    to `SMFitProblem`.

## Using it

!!! tierbrief
    Pass `loss = CustomLoss(fn)` to `SMFitProblem`. Fitting, profiling and sampling then use
    it.

!!! tierfull
    In the example one data point is an outlier, 2 units too high. The Gaussian loss is pulled
    by it; the Laplace loss recovers the growth rate 0.6 and capacity 4 of the other points.
    Because the Laplace loss is a negative log-likelihood, the profile CI from it is
    meaningful.

```@example customloss
logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t = collect(0.0:5.0:50.0)

μ      = vec(logistic(t, [0.6, 4.0], "c1"))
μ[6]  += 2.0                                    # an outlier at t = 25
data   = CMData(mean = μ, sd = fill(0.2, length(t)), times = t)

sm    = CustomSurrogateModel(fn = logistic)
prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])

gaussian_fit = fitSurrogate(SMFitProblem(sm, data, prior))
laplace_fit  = fitSurrogate(SMFitProblem(sm, data, prior; loss = loss))

round.(gaussian_fit.parameters; digits = 2), round.(laplace_fit.parameters; digits = 2)
```

```@example customloss
problem = SMFitProblem(sm, data, prior; loss = loss)
method  = ProfileLikelihood(n_points = 41, bounds = ParameterPrior([0.4, 3.0], [0.8, 5.0]))
curve   = quantifyUncertainty(method, problem, laplace_fit, 1).profiles[1]

curve.parameter_name, round(curve.ci_lower; digits = 3), round(curve.ci_upper; digits = 3)
```

## A loss type of your own

!!! tierbrief
    A subtype of `AbstractLoss` with a `SmoreBase._computeLoss` method is the alternative to
    `CustomLoss`.

!!! tierfull
    `CustomLoss` covers every case where a function is enough. The alternative is a subtype of
    [`AbstractLoss`](@ref) with a method of the internal
    `SmoreBase._computeLoss(loss, prediction, data_slice, condition_idx)`. That is worth it
    only when you need to dispatch on the loss type elsewhere, for example to add a
    `SmoreBase._validateLossData(loss, data)` method that checks the data when the problem is
    built.

```@example customloss
struct SumOfSquares <: AbstractLoss end

SmoreBase._computeLoss(::SumOfSquares, prediction, data_slice::AbstractCMDataSlice, condition_idx::Int) =
    sum(abs2, prediction .- @view data_slice.μ[:, :, condition_idx])

clean = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.2, length(t)), times = t)
round.(fitSurrogate(SMFitProblem(sm, clean, prior; loss = SumOfSquares())).parameters; digits = 2)
```
