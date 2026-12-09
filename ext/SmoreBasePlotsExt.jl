module SmoreBasePlotsExt

using SmoreBase
using RecipesBase
using Statistics

# In these recipes `-->` sets a default that an attribute passed to `plot` replaces, and `:=`
# forces a value. Forced are only: the data of each series (x, y, `yerror`, `ribbon`), the
# subplot each series goes to, and the series type of the `:hline` and `:vline` series, whose
# data are a single value.
#
# Plots.jl slices a row-matrix attribute such as `color = [:red :blue]` by the position of the
# series in the call, wrapping around. The order of the `@series` blocks is therefore part of
# the interface; it is listed in each docstring and on docs/src/ext/plotting.md.

# Whether a `label` passed to `plot` has an entry for the series at position `k` of the call.
# A series that is out of the legend by default takes the caller's label only then: a shorter
# matrix would wrap around and repeat its entries on it.
function _hasLabelFor(plotattributes, k::Integer)
    l = get(plotattributes, :label, nothing)
    return l isa AbstractMatrix && size(l, 2) >= k
end

# ── SMFitPlot recipe ──────────────────────────────────────────────────────────

@recipe function f(fp::SMFitPlot)
    sm     = fp.sm
    data   = fp.data
    result = fp.result

    ps = pop!(plotattributes, :cm_param_set_index, 1)
    ci = pop!(plotattributes, :condition_index,  1)

    n_v    = n_variables(data)
    times  = data.times
    t_axis = isnothing(times) ? collect(1:size(data.μ, 1)) : times
    x_lbl  = isnothing(times) ? "Index" : "Time"

    layout --> (1, n_v)

    cond_label = data.condition_labels[ci]
    p_fitted   = result.parameters[ps, :]
    ŷ          = SmoreBase._evaluate(sm, t_axis, p_fitted, cond_label)

    # Per panel: the SM line, then the CM data. Every panel has these two series, so a row
    # matrix with two entries reaches the line and the data alike in every panel.
    for v in 1:n_v
        @series begin
            subplot    := v
            seriestype --> :path
            label      --> "SM fit"
            linewidth  --> 2
            title      --> data.variable_labels[v]
            xlabel     --> x_lbl
            ylabel     --> "Value"
            t_axis, ŷ[:, v]
        end

        @series begin
            subplot    := v
            seriestype --> :scatter
            label      --> "CM data"
            yerror     := data.σ[:, v, ci, ps]
            title      --> data.variable_labels[v]
            xlabel     --> x_lbl
            ylabel     --> "Value"
            t_axis, data.μ[:, v, ci, ps]
        end
    end
end

# ── SMFitResult diagnostic recipe ─────────────────────────────────────────────

"""
    plot(result::SMFitResult)

Plots.jl recipe: scatter of the fitted SM parameter values across all CM parameter sets.

One panel per SM parameter. X-axis: index of the CM parameter set (1…n_cm_param_sets);
y-axis: fitted parameter value. By default the points are blue (`#0072B2`) where
`result.converged` is `true` and orange (`#D55E00`) where it is `false`, and the legend
entries "Converged" and "Not converged" are in the first panel only.

Every attribute passed to `plot` takes precedence over these defaults.

# Examples
```julia
using Plots
plot(fit_result)
plot(fit_result; color = [:black :red], title = ["growth rate" "capacity"])
```

# Extended help

Each panel holds the converged points, then the not-converged points; a series is left out
when it has no points, the same in every panel. Panel 1 comes first, then panel 2, and so
on. A row matrix with one entry per series of a panel, such as `color = [:black :red]`,
therefore reaches the same kind of point in every panel. A row-matrix `title`, `xlabel` or
`ylabel` has one entry per panel.

The series of panels 2 onward are out of the legend unless `label` is a row matrix with an
entry for them, that is one entry per series of the whole figure.

The recipe sets the subplot of each series and the data. `layout` defaults to one row of
panels; a layout passed to `plot` needs at least one panel per SM parameter.
"""
@recipe function f(r::SMFitResult)
    n_ps, n_p   = size(r.parameters)
    param_names = r.prior.names

    layout --> (1, n_p)

    idx_conv    = findall(r.converged)
    idx_notconv = findall(.!r.converged)

    k = 0   # position of the series in the call
    for p_idx in 1:n_p
        if !isempty(idx_conv)
            k += 1
            @series begin
                subplot           := p_idx
                seriestype        --> :scatter
                title             --> param_names[p_idx]
                xlabel            --> "Param set"
                ylabel            --> "Fitted value"
                seriescolor       --> "#0072B2"
                markerstrokecolor --> :auto
                if p_idx == 1 || _hasLabelFor(plotattributes, k)
                    label --> (p_idx == 1 ? "Converged" : "")
                else
                    label := ""
                end
                idx_conv, r.parameters[idx_conv, p_idx]
            end
        end

        if !isempty(idx_notconv)
            k += 1
            @series begin
                subplot           := p_idx
                seriestype        --> :scatter
                title             --> param_names[p_idx]
                xlabel            --> "Param set"
                ylabel            --> "Fitted value"
                seriescolor       --> "#D55E00"
                markerstrokecolor --> :auto
                if p_idx == 1 || _hasLabelFor(plotattributes, k)
                    label --> (p_idx == 1 ? "Not converged" : "")
                else
                    label := ""
                end
                idx_notconv, r.parameters[idx_notconv, p_idx]
            end
        end
    end
end

# ── ProfileLikelihoodResult recipe ────────────────────────────────────────────

"""
    plot(result::ProfileLikelihoodResult)

Plots.jl recipe: profile likelihood curves for all SM parameters of one CM parameter set.

One panel per profiled parameter, each drawn by the `ProfileCurve` recipe: the profile
log-likelihood, the threshold (dashed), the fitted value (solid vertical line) and the
ends of the confidence interval (CI) (dotted vertical lines, one per bounded side).

Every attribute passed to `plot` takes precedence over the recipe's defaults and reaches
every panel.

# Examples
```julia
using Plots
plot(uq_result)
plot(uq_result; linewidth = 1, title = ["growth rate" "capacity"], layout = (2, 1))
```

# Extended help

The series of panel 1 come first, then those of panel 2, and so on; within a panel they are
in the order given for `ProfileCurve`. A panel has three series plus one per bounded CI
side. When every panel has the same number of series, a row matrix with one entry per
series of a panel reaches the same line in every panel. A row-matrix `title`, `xlabel` or
`ylabel` has one entry per panel.

`layout` defaults to one row of panels; a layout passed to `plot` needs at least one panel
per SM parameter.
"""
@recipe function f(r::ProfileLikelihoodResult)
    n_p = length(r.profiles)
    layout --> (1, n_p)

    offset = 0   # number of series in the panels before this one
    for (i, pc) in enumerate(r.profiles)
        @series begin
            subplot                := i
            _profile_series_offset := offset
            pc
        end
        offset += 3 + !isnothing(pc.ci_lower) + !isnothing(pc.ci_upper)
    end
end

# ── ProfileCurve recipe ────────────────────────────────────────────────────────

"""
    plot(curve::ProfileCurve)

Plots.jl recipe: the profile likelihood of one SM parameter.

Shows the profile log-likelihood curve, a dashed gray horizontal line at the CI threshold, a
solid black vertical line at the fitted value, and dotted red vertical lines at the CI ends
(one per bounded side; an open side, `nothing`, has no line).

Every attribute passed to `plot` takes precedence over these defaults.

# Examples
```julia
using Plots
plot(uq_result.profiles[1])
plot(uq_result.profiles[1]; color = [:purple :orange :black :green :green], linewidth = 3)
```

# Extended help

The series are, in this order: the profile, the threshold, the fitted value, the lower CI
end (when bounded), the upper CI end (when bounded). A row matrix with one entry per series,
such as `color` above, reaches them in that order.

Default appearance: the profile has width 2 and the first color of the palette; the
threshold is a dashed gray line, the fitted value a solid black line and the CI ends dotted
red lines, all of width 1.5. The title and the x-axis label are the parameter name, the
y-axis label "Log-likelihood". The legend entries are "Profile LL", "CI threshold", "MLE"
and "CI" (on the lower end). The upper CI end is out of the legend unless `label` is a row
matrix with an entry for it.

The recipe sets the data of each series and the series type of the threshold (`:hline`) and
of the fitted value and CI ends (`:vline`), which are a single value each.
"""
@recipe function f(pc::ProfileCurve)
    offset = pop!(plotattributes, :_profile_series_offset, 0)

    mle_idx = argmax(pc.log_likelihoods)
    mle_val = pc.profile_values[mle_idx]

    title  --> pc.parameter_name
    xlabel --> pc.parameter_name
    ylabel --> "Log-likelihood"

    @series begin
        seriestype --> :path
        linewidth  --> 2
        label      --> "Profile LL"
        pc.profile_values, pc.log_likelihoods
    end

    @series begin
        seriestype  := :hline
        linestyle   --> :dash
        seriescolor --> :gray
        linewidth   --> 1.5
        label       --> "CI threshold"
        [pc.threshold]
    end

    @series begin
        seriestype  := :vline
        linestyle   --> :solid
        seriescolor --> :black
        linewidth   --> 1.5
        label       --> "MLE"
        [mle_val]
    end

    if !isnothing(pc.ci_lower)
        @series begin
            seriestype  := :vline
            linestyle   --> :dot
            seriescolor --> :red
            linewidth   --> 1.5
            label       --> "CI"
            [pc.ci_lower]
        end
    end

    if !isnothing(pc.ci_upper)
        k_upper = offset + 4 + !isnothing(pc.ci_lower)
        @series begin
            seriestype  := :vline
            linestyle   --> :dot
            seriescolor --> :red
            linewidth   --> 1.5
            if _hasLabelFor(plotattributes, k_upper)
                label --> ""
            else
                label := ""
            end
            [pc.ci_upper]
        end
    end
end

# ── SampledPredictions recipe ─────────────────────────────────────────────────

"""
    plot(sp::SampledPredictions; band_quantile = 0.9)

Plots.jl recipe: prediction bands from SM parameter sampling.

One panel per output variable. Each panel shows the median trajectory with a band spanning
the central `band_quantile` fraction of samples at each time (default 0.9: the 5th to the
95th percentile).

`sp.times` must not be `nothing`; `sampleSMPredictions` fills it in.

# Plot attributes
- `band_quantile::Float64 = 0.9` — the fraction of samples the band spans.

Every other attribute passed to `plot` takes precedence over the recipe's defaults: a line
of width 2, a band with `fillalpha = 0.3`, the legend entry "90% band" (from
`band_quantile`), and the axis labels "Time" and "Value".

# Examples
```julia
using Plots
samples = sampleSMPredictions(problem, uq_result; nSamples = 200)
plot(samples)
plot(samples; band_quantile = 0.8, fillalpha = 0.15, color = :black)
```

# Extended help

There is one series per panel, the median with the band as its `ribbon`; a row matrix with
one entry per output variable reaches the panels in order. The band takes the color of the
line unless `fillcolor` is passed. The recipe sets the subplot of each series, the median
and the ribbon. `layout` defaults to one row of panels; a layout passed to `plot` needs at
least one panel per output variable.
"""
@recipe function f(sp::SampledPredictions)
    isnothing(sp.times) && error(
        "SampledPredictions has no stored times; cannot plot without a time axis. " *
        "Ensure `sampleSMPredictions` was called with a `ProfileLikelihoodResult` that has `times` set."
    )

    bq   = pop!(plotattributes, :band_quantile, 0.9)
    α_lo = (1 - bq) / 2
    α_hi = 1 - α_lo

    times            = sp.times
    n_t, n_out, n_s  = size(sp.predictions)

    layout --> (1, n_out)

    for v in 1:n_out
        preds_v = sp.predictions[:, v, :]

        lo  = [quantile(view(preds_v, ti, :), α_lo) for ti in 1:n_t]
        hi  = [quantile(view(preds_v, ti, :), α_hi) for ti in 1:n_t]
        med = [median(view(preds_v, ti, :))          for ti in 1:n_t]

        band_pct = Int(round(bq * 100))

        @series begin
            subplot    := v
            seriestype --> :path
            ribbon     := (med .- lo, hi .- med)
            fillalpha  --> 0.3
            linewidth  --> 2
            label      --> "$(band_pct)% band"
            xlabel     --> "Time"
            ylabel     --> "Value"
            times, med
        end
    end
end

end # module
