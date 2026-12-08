# Plotting

Loading Plots.jl gives a `plot` recipe for the fit, the profiles and the sampled predictions.

## Loading the recipes

!!! tierbrief
    Install Plots.jl with `pkg> add Plots` and load it next to SmoreBase.jl. Then call `plot`
    on a result. The code below builds the fit, profiles and predictions that the figures on
    this page show.

!!! tierfull
    The recipes are in the package extension `SmoreBasePlotsExt`. It is written against
    RecipesBase.jl, which Plots.jl loads, so SmoreBase.jl itself does not depend on a plotting
    package. Because these are ordinary Plots.jl recipes, the usual attributes pass through:
    `plot(uq[1]; legend = :bottomright, size = (900, 300))`.

    There is no extension for Makie.jl. Every result type has plain fields, listed with each
    figure below, from which a figure can be built in any plotting package.

```@example plotting
using SmoreBase, Plots, Random

logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t = collect(0.0:5.0:50.0)

μ    = hcat([vec(logistic(t, [r, K], "c1")) for (r, K) in ((0.4, 3.8), (0.6, 4.0), (0.8, 4.2))]...)
data = CMData(mean = μ, sd = fill(0.2, size(μ)), times = t, cm_param_sets = 3)

sm      = CustomSurrogateModel(fn = logistic)
prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(sm, data, prior)
fit     = fitSurrogate(problem)
method  = ProfileLikelihood(n_points = 41, bounds = ParameterPrior([0.3, 3.5], [0.9, 4.5]))
uq      = quantifyUncertainty(method, problem, fit)
samples = sampleSMPredictions(problem, uq[2]; nSamples = 200, rng = MersenneTwister(1))
nothing # hide
```

!!! tierdev
    The recipes are in `ext/SmoreBasePlotsExt.jl`, activated by RecipesBase.jl. `SMFitPlot` is
    defined in `src/plots/fit_recipe.jl`, in the main package, so that it can be constructed
    before any plotting package is loaded. The tests call
    `RecipesBase.apply_recipe(Dict{Symbol,Any}(), object)` on each type, which exercises a
    recipe without a plotting backend.

!!! tierjournal "2026-05-21 — Recipes in an extension, SMFitPlot in the main package"
    Decided: RecipesBase.jl is a weak dependency and the recipes live in `SmoreBasePlotsExt`.
    The `SMFitPlot` wrapper stays in the main package: a user constructs it before calling
    `plot`, and should not need a plotting package loaded to do so.

!!! tierjournal "2026-06-24 — No Makie extension"
    Problem: the Makie extension shipped `plot(result) -> Figure` methods that fixed the figure,
    axes and legend, so users could not change legend position, scales, limits or layout.
    Rejected: adding keyword arguments one by one; and Makie recipes, which defined inside an
    extension put their plotting functions out of reach of `using SmoreBase` unless stubs are
    declared and exported from the main package.
    Decided: remove the extension and document the fields instead. The extension added
    convenience, not capability. Do not reintroduce it.

## The fit over the CM data: `SMFitPlot`

!!! tierbrief
    `plot(SMFitPlot(sm, data, fit))` draws the fitted surrogate model (SM) as a line over the
    complex model (CM) means with error bars of ± `σ`, one panel per variable.

!!! tierfull
    The attributes `cm_param_set_index` and `condition_index` (both default 1) choose which CM
    parameter set and which condition to show. The recipe needs a [`CMData`](@ref).

    To build the figure yourself: the points are `data.μ[:, v, condition, set]` against
    `data.times` with `data.σ` as error bars, and the line is the SM evaluated at
    `fit.parameters[set, :]`.

```@example plotting
plot(SMFitPlot(sm, data, fit); cm_param_set_index = 2, size = (500, 320))
savefig("smfitplot.svg"); nothing # hide
```

![SM fit over CM data](smfitplot.svg)

## Fitted parameters across CM parameter sets: `SMFitResult`

!!! tierbrief
    `plot(fit)` shows each fitted SM parameter against the index of the CM parameter set, one
    panel per SM parameter.

!!! tierfull
    Points are blue where `fit.converged` is `true` and orange where it is `false`. The data
    behind it are the columns of `fit.parameters`.

```@example plotting
plot(fit; size = (700, 300))
savefig("smfitresult.svg"); nothing # hide
```

![Fitted SM parameters by CM parameter set](smfitresult.svg)

## Profiles and CIs: `ProfileLikelihoodResult` and `ProfileCurve`

!!! tierbrief
    `plot(uq[i])` draws the profile of every SM parameter for one CM parameter set;
    `plot(uq[i].profiles[j])` draws one.

!!! tierfull
    Each panel shows the profile log-likelihood, the threshold as a dashed horizontal line, the
    fitted value as a solid vertical line, and the ends of the confidence interval (CI) as
    dotted vertical lines. An open CI side has no line.

    The data behind a panel are `curve.profile_values`, `curve.log_likelihoods`,
    `curve.threshold`, `curve.ci_lower` and `curve.ci_upper`.

```@example plotting
plot(uq[2]; size = (800, 320))
savefig("profiles.svg"); nothing # hide
```

![Profile likelihood of each SM parameter](profiles.svg)

## Prediction bands: `SampledPredictions`

!!! tierbrief
    `plot(samples)` draws the median prediction with a band, one panel per variable.

!!! tierfull
    The band spans the central `band_quantile` of the sampled predictions at each time; the
    default 0.9 gives the 5th to the 95th percentile. The data behind it are
    `samples.predictions`, `[n_times × n_variables × nSamples]`, against `samples.times`.

```@example plotting
plot(samples; band_quantile = 0.8, size = (500, 320))
savefig("bands.svg"); nothing # hide
```

![Median prediction with an 80% band](bands.svg)

## Recipe reference

```@autodocs
Modules = [PlotsExt]
```
