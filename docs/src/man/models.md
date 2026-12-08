# Surrogate models, priors and losses

How to define the surrogate model (SM), the prior range of its parameters and the loss, and bundle them with the complex model (CM) data into an `SMFitProblem`.

## Surrogate models

!!! tierbrief
    An SM maps a time grid, an SM parameter vector and a condition label to a prediction matrix
    with one row per time and one column per output variable. Use `ODESurrogateModel` for an
    ODE system and `CustomSurrogateModel` for any function.

!!! tierfull
    The SM is the fast stand-in for the CM: a model with few parameters whose output can be
    matched to the CM's. Its columns must line up with the variables of the
    [`CMData`](@ref), and its rows with the data's times.

    [`CustomSurrogateModel`](@ref) wraps a function `fn(t, p, condition)`: a closed-form
    solution, a numerical solve you run yourself, a lookup table. Anything else the function
    needs, such as an initial value, it captures from the surrounding code.
    [`ODESurrogateModel`](@ref) takes the right-hand side of an ODE system and solves it with
    OrdinaryDiffEq.jl; see the [OrdinaryDiffEq.jl](../ext/ode.md) page.

    Fitting differentiates the SM with ForwardDiff.jl, so the function must work when `p` holds
    dual numbers. In practice: do not convert `p` to `Float64`, and do not write results into an
    array created with a fixed `Float64` element type.

```@example models
using SmoreBase

# Closed-form solution of du = r·u·(1 − u/K), u(0) = 0.01, with p = [r, K].
logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
sm = CustomSurrogateModel(fn = logistic)

round.(sm.fn([0.0, 10.0, 50.0], [0.6, 4.0], "c1"); digits = 3)   # [n_times × n_variables]
```

!!! tierdev
    Evaluation goes through the internal `SmoreBase._evaluate(sm, t, p, condition)`, which
    applies the pre-processor, the model, then the post-processor. There is no exported
    function for evaluating an SM. A new SM type needs only an `_evaluate` method; see
    [Custom surrogate model types](../extend/custom_model.md).

!!! tierjournal "2026-07-06 — One CustomSurrogateModel for every function-defined SM"
    Decided: `AnalyticalSurrogateModel` and `CustomSolverSurrogateModel` merged into
    `CustomSurrogateModel`. Once the solver type's `y0` field was seen to be passed straight
    back to the user's function, the two types were structurally the same, and "Analytical" was
    a poor name for a numerical PDE solve. No deprecation aliases: before 1.0, and every call
    site was touched anyway.

### Pre- and post-processors

!!! tierbrief
    Both SM types accept `pre_processor`, applied to `(p, condition)` before the model, and
    `post_processor`, applied to the prediction matrix after it.

!!! tierfull
    A pre-processor `(p, condition) -> (p_new, condition_new)` separates the parameters that
    are fitted from the parameters the model takes. Typical uses are fitting on a log scale and
    applying the effect of a condition; the second is shown in
    [CM data and CM samples](data.md). A post-processor `A -> A_new` maps the model's output to
    the observed variables, for example summing two state variables into a total.

    Below, the SM is fitted in `log10(r)` and `log10(K)`: the pre-processor converts back.

```@example models
log_sm = CustomSurrogateModel(fn = logistic, pre_processor = (p, condition) -> (10 .^ p, condition))

log_sm.pre_processor([log10(0.6), log10(4.0)], "c1")[1]
```

## The prior on the SM parameters: `ParameterPrior`

!!! tierbrief
    `ParameterPrior(lower, upper; names)` sets a prior range per SM parameter.
    `ParameterPrior(distributions, names)` takes one distribution per parameter.

!!! tierfull
    Both constructors give the same kind of object: one univariate distribution and one name
    per SM parameter. The first stores a uniform distribution over each range.

    The prior does three things. The support of each distribution is the prior range: the fit
    never leaves it, and by default the profiles sweep across it. The median of each
    distribution is the default starting value of the fit. The names label the parameters in
    every result. The shape of the density is not used when fitting; the fit maximizes the
    likelihood alone. A non-uniform distribution therefore changes the starting value and, in
    SmoreGSA.jl, how a prior on CM parameters is sampled, but not where the optimum is.

    Every distribution needs a bounded support. Profiling throws an `ArgumentError` when an
    end of a range is infinite, and a fit over an infinite range can wander off; wrap an
    unbounded distribution in `truncated`.

```@example models
using Distributions

by_range = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])

by_distribution = ParameterPrior(
    [truncated(Normal(0.6, 0.3), 0.01, 2.0), Uniform(0.5, 10.0)],
    ["r", "K"],
)

median.(by_range.distributions), round.(median.(by_distribution.distributions); digits = 3)
```

!!! tierdev
    The bounds are `minimum` and `maximum` of each distribution, read by
    `SmoreBase._lowerBounds` and `SmoreBase._upperBounds`. Neither constructor checks that
    `names` has one entry per distribution; the range constructor checks only that `lower` and
    `upper` have equal length and that each lower end is below its upper end.

!!! tierjournal "2026-05-19 — ParameterBounds generalized to ParameterPrior"
    Decided: a vector of univariate distributions, with box bounds as `Uniform(lb, ub)` and a
    convenience constructor from two vectors. Why: the same type then serves wherever a
    distribution over parameters is needed downstream, not only bounds.

## Losses

!!! tierbrief
    The loss measures the mismatch between an SM prediction and the CM data. The default,
    `GaussianNLL()`, is the Gaussian negative log-likelihood; `CustomLoss(fn)` wraps your own.

!!! tierfull
    With [`GaussianNLL`](@ref) and independent standard deviations, the loss for one condition
    is `0.5 * sum((prediction - μ)^2 / σ^2) + 0.5 * sum(log(2π σ^2))`, summed over times and
    variables. With a covariance in the data, it is the multivariate Gaussian negative
    log-likelihood of the residual at each time, summed over times. The objective of a fit is
    the loss summed over the conditions.

    Because the loss is a negative log-likelihood, the profile of a parameter is a profile
    likelihood, and the threshold used for a confidence interval (CI) has its usual meaning.
    Weighted least squares is this loss without the constant second term, and gives the same
    fitted parameters.

    [`CustomLoss`](@ref) takes a function `fn(prediction, data_slice, condition_idx)`; see
    [Custom losses](../extend/custom_loss.md).

```@example models
t    = collect(0.0:5.0:50.0)
data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t)

sse(prediction, data_slice, condition_idx) = sum(abs2, prediction .- data_slice.μ[:, :, condition_idx])

default_problem = SMFitProblem(sm, data, by_range)                          # GaussianNLL()
custom_problem  = SMFitProblem(sm, data, by_range; loss = CustomLoss(sse))

typeof(default_problem.loss), typeof(custom_problem.loss) <: CustomLoss
```

!!! tierdev
    `_computeLoss(loss, prediction, slice, k)` in `src/types/loss.jl` dispatches on the loss
    type. The independent-noise branch is a single loop with no temporary arrays and is
    type-stable on a `CMDataSlice`; a prediction whose size differs from the data's throws
    `DimensionMismatch`.

!!! tierjournal "2026-05-19 — No separate weighted-least-squares loss"
    Decided: `GaussianNLL` only. Rejected: a `WeightedSSE` type, which is the same loss without
    the log term when `σ` does not depend on the parameters; two types would have invited
    confusion. Anything else goes through `CustomLoss`.

!!! tierjournal "2026-11-16 — GaussianNLL without allocations"
    Decided: `CMDataSlice` carries its array types as type parameters and the independent-noise
    loss is one loop. A call went from about 2.1 µs and 2 KB to about 17 ns and 0 B. The loop
    sums sequentially, so on conditions with 16 or more entries the value can differ from a
    pairwise `sum` in the last bits.

## Bundling it all: `SMFitProblem`

!!! tierbrief
    `SMFitProblem(sm, data, prior; loss = GaussianNLL())` is the one object that fitting,
    profiling and prediction sampling take.

!!! tierfull
    The conditions are read from the data, so they are not passed separately.

    With `GaussianNLL` and a `CMData` without covariance, the constructor checks that every `σ`
    is positive and finite, and throws an `ArgumentError` naming the first offending entries
    otherwise. A zero standard deviation appears where all replicates agree, typically at the
    initial time, and `NaN` where there was a single replicate; in both cases the likelihood is
    undefined. Leave those entries out of the data, or use a `CustomLoss` that does not divide
    by `σ`.

```@example models
bad = CMData(mean = [0.01, 1.0, 3.9], sd = [0.0, 0.05, 0.05], times = [0.0, 10.0, 50.0])

try
    SMFitProblem(sm, bad, by_range)
catch err
    println(sprint(showerror, err))
end
```

!!! tierdev
    The check is `_validateLossData(loss, data)` in `src/types/fit_problem.jl`. Its fallback
    accepts everything, so custom data types and custom losses are not checked; add a method
    to validate your own combination.

!!! tierjournal "2026-05-22 — One problem object for model, data, prior and loss"
    Decided: `SMFitProblem` bundles the four inputs. Why: profiling had hard-coded the default
    loss and silently ignored a custom loss used for the fit. Rejected: storing the loss in the
    fit result (it is an input, like the model and the data), and adding a loss argument to the
    profiling call (the two calls could still disagree).

!!! tierjournal "2026-11-14 — SMFitProblem rejects unusable standard deviations"
    Decided: with `GaussianNLL`, any `σ` that is not positive and finite is an `ArgumentError`
    at construction. Such data used to give an infinite or `NaN` likelihood without a message.
