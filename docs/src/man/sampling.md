# Sampling SM parameters and predictions

Draw surrogate model (SM) parameter vectors from a profile result, or uniformly from a box, and turn draws into SM predictions with uncertainty.

```@example sampling
using SmoreBase, Random

logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t = collect(0.0:5.0:50.0)

data    = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.2, length(t)), times = t)
prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior)

method = ProfileLikelihood(n_points = 41, bounds = ParameterPrior([0.5, 3.5], [0.7, 4.5]))
uq     = quantifyUncertainty(method, problem, 1)   # the result for one CM parameter set
nothing # hide
```

## SM parameters from a profile result: `sampleSMParameters`

!!! tierbrief
    `sampleSMParameters(uq; nSamples, rng)` returns a matrix with one SM parameter vector per
    column, drawn from the profiles in `uq`.

!!! tierfull
    Each SM parameter is drawn on its own, over the whole profiled range, with weights from
    the exponential of its profile log-likelihood. Each interval between neighbouring profile
    values gets a probability proportional to the trapezoid-rule integral of that exponential
    over the interval, and within an interval the draws are uniform. Three consequences:

    - Draws are not limited to the confidence interval (CI). Values outside it are simply
      less likely.
    - The parameters are drawn independently, so a correlation between them, such as a ridge
      in the likelihood, is not reproduced.
    - The density is only as fine as the profile. With few profile values near the fitted
      value, the draws spread out to the neighbouring profile values. Profile on a grid that
      resolves the CI (see the `bounds` option in [Profile likelihood and CIs](uncertainty.md))
      before sampling.

    The draws come from a Sobol sequence with a random shift, which covers the range more
    evenly than independent random numbers. `rng` controls the shift; pass a seeded generator
    to make the draws repeatable. `nSamples` defaults to 100.

```@example sampling
draws = sampleSMParameters(uq; nSamples = 500, rng = MersenneTwister(1))

curve = uq.profiles[1]   # r
(size      = size(draws),
 ci        = (round(curve.ci_lower; digits = 3), round(curve.ci_upper; digits = 3)),
 in_ci     = round(count(v -> curve.ci_lower <= v <= curve.ci_upper, draws[1, :]) / 500; digits = 2),
 r_extrema = round.(extrema(draws[1, :]); digits = 3))
```

!!! tierdev
    `_sampleFromProfiles` in `src/sampling.jl` builds, per parameter, a cumulative distribution
    by the trapezoid rule on `exp.(ll .- maximum(ll))` and inverts it by linear interpolation
    (`_applyProfileInverseCDF`). The unit-cube points come from `_sobolUnit`: a Sobol sample
    from QuasiMonteCarlo.jl with a Cranley-Patterson shift, one uniform offset per dimension,
    wrapped to the unit interval.

## SM parameters uniformly in a box: `sampleSMParametersInBounds`

!!! tierbrief
    `sampleSMParametersInBounds(lower, upper; nSamples, rng)` draws SM parameter vectors
    uniformly between the two vectors of ends.

!!! tierfull
    Use it when all you have for each SM parameter is an interval, for example CI ends that
    were interpolated between CM parameter sets (see
    [CI interpolation](ci_interpolation.md)). SmoreGSA.jl samples this way. The draws use the
    same shifted Sobol sequence as `sampleSMParameters`.

    Every lower end must be at most its upper end, the two vectors must have the same length,
    and `nSamples` must be at least 1; otherwise an `ArgumentError` is thrown.

```@example sampling
lower = [something(c.ci_lower, first(c.profile_values)) for c in uq.profiles]
upper = [something(c.ci_upper, last(c.profile_values)) for c in uq.profiles]

box_draws = sampleSMParametersInBounds(lower, upper; nSamples = 500, rng = MersenneTwister(1))
size(box_draws), all(lower .<= box_draws .<= upper)
```

## Predictions with uncertainty: `sampleSMPredictions`

!!! tierbrief
    `sampleSMPredictions(problem, uq; nSamples, rng)` draws SM parameters as above and
    evaluates the SM at every draw.

!!! tierfull
    The result is a [`SampledPredictions`](@ref): `parameters` holds the draws, one column
    each; `predictions` is `[n_times × n_variables × nSamples]`; `times` is the time grid. The
    spread of the predictions across draws is the SM's uncertainty about the trajectory, given
    the CM output it was fitted to. This is uncertainty propagation, not sensitivity analysis.

    `uq` is the result for one CM parameter set, so pass one element of the vector that
    `quantifyUncertainty` returns for all of them. The SM is evaluated on the time grid of the
    data, under the first condition only.

```@example sampling
using Statistics

samples = sampleSMPredictions(problem, uq; nSamples = 500, rng = MersenneTwister(1))

band(i) = round.(quantile(samples.predictions[i, 1, :], [0.05, 0.5, 0.95]); digits = 2)
(size = size(samples.predictions), at_t20 = band(5), at_t50 = band(11))
```

!!! tierdev
    Any [`SMUQResult`](@ref) subtype works here if it has a `sampleSMParameters` method and
    either a `times` field or a method of `SmoreBase._predictionTimes`; see
    [Custom UQ methods](../extend/custom_uq.md).

!!! tierjournal "2026-05-19 — Prediction sampling is not sensitivity analysis"
    Decided: sampling SM predictions from the profile results is propagation of SM parameter
    uncertainty, so it lives here as a utility and not in SmoreGSA.jl. In its first version it
    evaluates the first condition only; sampling across conditions was deferred.
