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
    package. Every attribute of Plots.jl passed to `plot` works as in any other plot and takes
    precedence over the recipe's choice; the section [Changing the appearance](@ref) below shows
    how.

    Every result type has plain fields, listed with each figure below, from which a figure can
    be built in any plotting package.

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
    recipe without a plotting backend; passing attributes in that dictionary is how they check
    that a caller's value wins.

## The fit over the CM data: `SMFitPlot`

!!! tierbrief
    `plot(SMFitPlot(sm, data, fit))` draws the fitted surrogate model (SM) as a line over the
    complex model (CM) means with error bars of ± `σ`, one panel per variable.

!!! tierfull
    The attributes `cm_param_set_index` and `condition_index` (both default 1) choose which CM
    parameter set and which condition to show. The recipe needs a [`CMData`](@ref).

    Series order: in each panel the SM line, then the CM data. A row matrix with two entries
    reaches the line and the data alike in every panel.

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

    Series order: in each panel the converged points, then the not-converged points; a series
    with no points is left out, the same in every panel. The legend entries are in the first
    panel; a series of another panel joins the legend when `label` is a row matrix with an
    entry for it.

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

    Series order: in each panel the profile, the threshold, the fitted value, the lower CI end,
    the upper CI end, the last two when that side is bounded; panel 1 comes first, then panel
    2, and so on. When every panel has the same number of series, a row matrix with one entry
    per series of a panel reaches the same line in every panel. The upper CI end joins the
    legend when `label` is a row matrix with an entry for it.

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

    Series order: one series per panel, the median with the band as its ribbon. The band takes
    the color of the line unless `fillcolor` is passed.

```@example plotting
plot(samples; band_quantile = 0.8, size = (500, 320))
savefig("bands.svg"); nothing # hide
```

![Median prediction with an 80% band](bands.svg)

## Changing the appearance

!!! tierbrief
    Pass any Plots.jl attribute to `plot`: titles, labels, colors, line widths, the band's
    opacity, the layout. Your value replaces the recipe's.

!!! tierfull
    An attribute passed to `plot` reaches every series of the figure. A row matrix, such as
    `color = [:black :red]`, gives one entry per series, in the series order listed with each
    figure above, and starts again from the first entry when the figure has more series than
    entries. A row-matrix `title`, `xlabel` or `ylabel` has one entry per panel. `layout`
    accepts any layout with at least one panel per variable or parameter, for example
    `(2, 1)` to stack two panels.

    The recipes set only what the figure is made of: the data of each series (including the
    error bars of `SMFitPlot` and the band of `SampledPredictions`), the panel each series is
    drawn in, and the series type of the threshold, fitted-value and CI lines, which are
    single values drawn as horizontal or vertical lines. A series that is out of the legend by
    default stays out of it unless `label` is a row matrix with an entry for it, so that a
    shorter matrix does not repeat its entries in the legend.

```@example plotting
plot(SMFitPlot(sm, data, fit); cm_param_set_index = 2, color = [:black :darkorange],
     label = ["model" "simulation"], title = "Population", size = (500, 320))
savefig("custom_fit.svg"); nothing # hide
```

![SM fit with custom colors, labels and title](custom_fit.svg)

```@example plotting
plot(uq[2]; layout = (2, 1), title = ["growth rate r" "capacity K"], linewidth = 1,
     legend = :bottom, size = (500, 560))
savefig("custom_profiles.svg"); nothing # hide
```

![Profiles stacked, with custom titles and line width](custom_profiles.svg)

```@example plotting
plot(samples; color = :black, fillcolor = :steelblue, fillalpha = 0.15,
     label = "prediction", ylabel = "Population", size = (500, 320))
savefig("custom_bands.svg"); nothing # hide
```

![Prediction band with custom colors and opacity](custom_bands.svg)

## Recipe reference

```@autodocs
Modules = [PlotsExt]
```
