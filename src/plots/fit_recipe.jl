"""
    SMFitPlot(sm, data, fit_result)

Wrapper that tells `plot` to draw a surrogate model (SM) fit over the complex model (CM) data it
was fitted to. Construct it from the SM, the [`CMData`](@ref) and the [`SMFitResult`](@ref),
and pass it to `plot` from Plots.jl. The recipe needs a `CMData`; it reads its fields directly.

One panel is produced per output variable. Each shows the fitted SM as a line and the CM means
as points with error bars of ± `σ`.

# Plot attributes
- `cm_param_set_index::Int = 1` — which CM parameter set to display
- `condition_index::Int = 1` — which condition to display

Every other attribute passed to `plot` takes precedence over the recipe's defaults: a line of
width 2 labeled "SM fit", points labeled "CM data", the variable label as the panel title, and
the axis labels "Time" (or "Index" without times) and "Value".

# Examples
```julia
using Plots
plot(SMFitPlot(sm, data, fit_result))
plot(SMFitPlot(sm, data, fit_result); cm_param_set_index = 2)
plot(SMFitPlot(sm, data, fit_result); color = [:black :red], label = ["model" "simulation"])
```

The "Plotting" page of the manual shows the figure.

# Extended help

Each panel holds the SM line, then the CM data; panel 1 comes first, then panel 2, and so on.
A row matrix with two entries, such as `color` above, therefore reaches the line and the data
alike in every panel, and a row-matrix `title`, `xlabel` or `ylabel` has one entry per panel.

The recipe sets the subplot of each series, the data and the error bars (`yerror`, from
`data.σ`). `layout` defaults to one row of panels; a layout passed to `plot` needs at least
one panel per variable.
"""
struct SMFitPlot{SM<:AbstractSurrogateModel, D<:AbstractCMData, R<:SMFitResult}
    sm     :: SM
    data   :: D
    result :: R
end
