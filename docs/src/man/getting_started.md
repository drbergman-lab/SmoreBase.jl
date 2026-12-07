# Getting started

From complex model (CM) output to fitted surrogate model (SM) parameters, their confidence intervals (CIs), and predictions with uncertainty.

!!! tierbrief
    The example uses logistic growth, `du = r·u·(1 − u/K)`, as the SM, with SM parameters `r`
    and `K`, and CM output at three CM parameter sets. It needs OrdinaryDiffEq.jl, installed
    with `pkg> add OrdinaryDiffEq`.

## 1. CM output

!!! tierbrief
    `CMData` holds the mean and the standard deviation of the CM output at each time, for each
    CM parameter set.

!!! tierfull
    In real use the means and standard deviations come from replicate runs of your CM. To keep
    this page self-contained, a stand-in plays the CM: a logistic curve whose growth rate is the
    CM parameter `cm_rate`, run six times with noise at each of three values of `cm_rate`. The
    arrays `μ` and `σ` are `[n_times × n_cm_param_sets]`; the `times` and `cm_param_sets`
    keywords tell `CMData` which dimension is which. [CM data and CM samples](data.md) covers
    several variables, several conditions and a full covariance.

```@example gs
using SmoreBase, OrdinaryDiffEq
using Random, Statistics

t        = collect(0.0:5.0:50.0)
cm_rates = [0.4, 0.6, 0.8]

# Stand-in for the CM: six noisy replicates per CM parameter set.
rng     = MersenneTwister(1)
growth(τ, rate) = 4.0 / (1 + (4.0 / 0.01 - 1) * exp(-rate * τ))
runs    = [growth(τ, rate) * (1 + 0.05 * randn(rng)) + 0.02 * randn(rng)
           for τ in t, rate in cm_rates, replicate in 1:6]
μ       = dropdims(mean(runs; dims = 3); dims = 3)
σ       = dropdims(std(runs; dims = 3); dims = 3)

data = CMData(mean = μ, sd = σ, times = t,
              cm_param_sets = ["cm_rate=$rate" for rate in cm_rates])
size(data.μ)   # [n_times, n_variables, n_conditions, n_cm_param_sets]
```

## 2. The surrogate model and its prior range

!!! tierbrief
    `ODESurrogateModel` wraps the ODE; `ParameterPrior` gives the prior range and the name of
    each SM parameter.

!!! tierfull
    The ODE function has the in-place form `ode_fn(du, u, p, t)` used by OrdinaryDiffEq.jl,
    with the SM parameters in `p`. `y0` is the state at time 0. The prior range bounds the fit:
    fitted values never leave it, and the profiles in step 4 sweep each parameter across it.
    [Surrogate models, priors and losses](models.md) describes the other SM type, priors given
    as distributions, and losses.

```@example gs
sm = ODESurrogateModel(
    ode_fn = (du, u, p, t) -> (du[1] = p[1] * u[1] * (1 - u[1] / p[2])),
    y0     = [0.01],
    solver = Tsit5(),
)

prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(sm, data, prior)   # the loss defaults to GaussianNLL()
nothing # hide
```

## 3. Fit

!!! tierbrief
    `fitSurrogate` runs one fit per CM parameter set. Row `i` of `fit.parameters` holds the
    fitted `r` and `K` of CM parameter set `i`.

!!! tierfull
    With no starting values given, every fit starts from the middle of the prior range.
    [Fitting the SM](fitting.md) covers starting values and running the fits in parallel.

```@example gs
fit = fitSurrogate(problem)
round.(fit.parameters; digits = 3)
```

## 4. Profile the SM parameters

!!! tierbrief
    `quantifyUncertainty` with `ProfileLikelihood` returns one result per CM parameter set, each
    holding a profile and a CI for every SM parameter. The `bounds` option narrows the range
    that is profiled.

!!! tierfull
    A profile fixes one SM parameter at a series of values across a range, re-fits the others
    at each value, and records the log-likelihood. The CI is the set of values whose profile
    log-likelihood is within a threshold of the maximum.

    `n_points` is the number of values per profile (default 50). By default they are spread
    over the whole prior range. Each CI end is interpolated between two neighbouring profile
    values, so values that are far apart give coarse ends, and a narrow CI comes out narrower
    than it should. The fits above suggest where the parameters lie, and `bounds` restricts the
    profiles to that region, which puts the values closer together.
    [Profile likelihood and CIs](uncertainty.md) explains how the values are laid out, how a CI
    end is found, what an open CI side is, and the `bounds` option.

```@example gs
method = ProfileLikelihood(n_points = 41, bounds = ParameterPrior([0.3, 3.5], [0.9, 4.5]))
uq     = quantifyUncertainty(method, problem, fit)

[(cm_param_set = data.cm_param_set_labels[i], parameter = curve.parameter_name,
  ci_lower = round(curve.ci_lower; digits = 3), ci_upper = round(curve.ci_upper; digits = 3))
 for i in eachindex(uq) for curve in uq[i].profiles]
```

## 5. Predictions with uncertainty

!!! tierbrief
    `sampleSMPredictions` draws SM parameter vectors from one profile result and evaluates the
    SM at each.

!!! tierfull
    The result holds the draws (`parameters`, one column per draw) and the SM output for each
    draw (`predictions`, `[n_times × n_variables × nSamples]`). Below, the spread of the
    predictions at the last time point is summarized for the first CM parameter set.
    [Sampling SM parameters and predictions](sampling.md) describes how the draws are made.

```@example gs
samples = sampleSMPredictions(problem, uq[1]; nSamples = 200, rng = MersenneTwister(2))
final   = samples.predictions[end, 1, :]
(size = size(samples.predictions), median = round(median(final); digits = 2),
 low = round(quantile(final, 0.05); digits = 2), high = round(quantile(final, 0.95); digits = 2))
```

## Where the results go next

!!! tierbrief
    The vector `uq`, together with the CM parameter sets as a `CMSample`, is the input of
    SmoreFit.jl and SmoreGSA.jl.

!!! tierfull
    Both packages need to know which CM parameter values each profile belongs to. That is the
    job of a CM sample, with one row per CM parameter set in the same order as the data.
    [SmoreFit.jl](https://drbergman-lab.github.io/SmoreFit.jl/stable/man/posterior/) compares
    the profiles with the profile of real data to find the CM parameter sets that agree with it;
    [SmoreGSA.jl](https://drbergman-lab.github.io/SmoreGSA.jl/stable/man/sensitivity/) runs a
    global sensitivity analysis over the CM parameters. To look at the fit and the profiles,
    see [Plotting](../ext/plotting.md).

```@example gs
cm_sample = GridCMSample(cm_rates; names = ["cm_rate"])
cm_sample.params
```
