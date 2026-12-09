# CM data and CM samples

How to put complex model (CM) output into a `CMData`, record the CM parameter sets in a CM sample, and label experimental conditions.

## CM output: `CMData`

!!! tierbrief
    `CMData` takes the mean and the standard deviation of the CM output. Each array dimension
    is one of four axes: times, variables, conditions, CM parameter sets.

!!! tierfull
    A surrogate model (SM) is fitted to summary statistics of replicate CM runs, not to single
    runs. For each time, output variable, experimental condition and CM parameter set,
    [`CMData`](@ref) stores a mean `μ` and a noise level `σ`, which the default loss treats as
    a known standard deviation. What you pass as `σ` is your choice: the standard deviation of
    the replicates, or the standard error of their mean if the fit should tighten as replicates
    are added.

    Internally the arrays are always 4-D, `[n_times, n_variables, n_conditions,
    n_cm_param_sets]`. You pass an array with only the dimensions you have, and name them with
    the keywords `times`, `variables`, `conditions` and `cm_param_sets`. `times` takes the
    vector of time values. Each of the other three takes a vector of labels or an integer (the
    size; labels are then generated).
    An axis you leave out has size 1. The number of keywords you give must equal the number of
    dimensions of the array.

    The mean and standard deviation can be passed as `μ` and `σ` or as `mean` and `sd`; the two
    spellings are equivalent.

```@example data
using SmoreBase

t = collect(0.0:5.0:50.0)
logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)

# One variable, one condition, three CM parameter sets: an [n_times × n_cm_param_sets] array.
μ = hcat([vec(logistic(t, [rate, 4.0], "c1")) for rate in (0.4, 0.6, 0.8)]...)
data = CMData(mean = μ, sd = fill(0.05, size(μ)), times = t, cm_param_sets = 3)

(n_times(data), n_variables(data), n_conditions(data), n_cm_param_sets(data))
```

!!! tierdev
    The constructor is in `src/types/cm_data.jl`. `_reshapeTo4D` matches array dimensions to
    axes and permutes them to the canonical order; both `μ` and `σ` go through it, then their
    shapes are compared. The element type is `float(eltype(μ))`, and `times` is converted to
    the same type.

### Which dimension is which

!!! tierbrief
    When all the axes you name have different sizes, dimensions are matched by size, in any
    order. When two sizes are equal, pass `dim_order`.

!!! tierfull
    `dim_order` lists, for each dimension of the array you pass, the axis it holds: a vector of
    the symbols `:times`, `:variables`, `:conditions` and `:cm_param_sets`. With `dim_order`
    the array may also be in a non-canonical order; it is permuted for you. Without it, two
    named axes of equal size throw an `ArgumentError` that says which sizes clash.

```@example data
# [n_conditions × n_times]: sizes 2 and 11 differ, so the order is worked out.
by_size = CMData(mean = zeros(2, 11), sd = ones(2, 11), times = t,
                 conditions = ["control", "treated"])

# Three variables and three CM parameter sets: sizes clash, so name the dimensions.
by_name = CMData(mean = zeros(11, 3, 3), sd = ones(11, 3, 3), times = t,
                 variables = ["tumor", "immune", "dead"], cm_param_sets = 3,
                 dim_order = [:times, :variables, :cm_param_sets])

size(by_size.μ), size(by_name.μ)
```

### Labels

!!! tierbrief
    Labels come from the vectors you pass; an axis given as an integer, or left out, gets
    generated labels.

!!! tierfull
    Generated labels are `"y1", "y2", …` for variables, `"c1", "c2", …` for conditions and
    `"ps1", "ps2", …` for CM parameter sets. The condition labels matter beyond display: the SM
    receives the label of the condition it is being evaluated under (see
    [Conditions and the pre-processing function](@ref) below).

```@example data
data.variable_labels, data.condition_labels, data.cm_param_set_labels
```

### No time axis

!!! tierbrief
    Leave out `times` for output measured once, such as an endpoint.

!!! tierfull
    `data.times` is then `nothing`, and the SM is called with `nothing` as its time argument.
    Such data can be fitted with a [`CustomSurrogateModel`](@ref) whose function ignores the
    time argument. To profile such output as well, give it one time point, `times = [t_end]`:
    [`quantifyUncertainty`](@ref) needs a time axis, and with `times = nothing` it throws a
    `MethodError`.

```@example data
endpoint = CMData(mean = [1.8, 0.4], sd = [0.1, 0.05], variables = ["tumor", "immune"])
endpoint.times === nothing, size(endpoint.μ)
```

### A full covariance between variables

!!! tierbrief
    Pass `Σ` (or `cov`) to use a covariance matrix between the variables at each time, in
    place of independent standard deviations.

!!! tierfull
    The covariance must be given in its full 5-D shape, `[n_variables, n_variables, n_times,
    n_conditions, n_cm_param_sets]`; unlike the mean, it is not reshaped for you, and only its
    shape is checked. When it is present, the default loss uses it and does not read `σ`, which
    must still be supplied.

```@example data
μ2 = hcat(0.5 .* t, 2.0 .* t)                      # two variables
Σ  = zeros(2, 2, length(t), 1, 1)
for i in eachindex(t)
    Σ[:, :, i, 1, 1] = [0.01 0.005; 0.005 0.02]    # the same covariance at every time
end

correlated = CMData(mean = μ2, sd = fill(0.1, size(μ2)), cov = Σ, times = t,
                    variables = ["x", "y"])
size(correlated.Σ)
```

## The CM parameter sets: CM samples

!!! tierbrief
    A CM sample is a matrix with one row per CM parameter set and one column per CM parameter,
    plus the CM parameter names. Use `GridCMSample` for a regular grid and `ScatteredCMSample`
    otherwise, or let `CMSample` choose.

!!! tierfull
    `CMData` knows the CM parameter sets only as labels. The numeric values live in a CM sample,
    which SmoreFit.jl and SmoreGSA.jl take alongside the profile results. Row `k` of the sample
    must be the CM parameter set whose output is entry `k` along the last axis of the `CMData`.

    A [`GridCMSample`](@ref) holds every combination of a set of values per CM parameter. It can
    be built from the values themselves, one vector per CM parameter, or from the full matrix,
    whose rows may be in any order. CI ends are interpolated between the CM parameter sets of a
    grid; interpolation for sets that are not on a grid is planned (see
    [CI interpolation](ci_interpolation.md)). A [`ScatteredCMSample`](@ref) holds any other set
    of points.

```@example data
from_values = GridCMSample([0.4, 0.6, 0.8], [1.0, 2.0]; names = ["cm_rate", "cm_dose"])
from_values.params
```

!!! tierdev
    `GridCMSample` stores `params`, `axes` (the sorted unique values per column) and `names`.
    The matrix constructor checks that the number of rows equals the product of the axis
    lengths and that rows are unique. Consumers locate a row on the grid by value
    (`_gridIndices`, via `searchsortedfirst`), never by position.

### Row order of a grid built from values

!!! tierbrief
    The first CM parameter varies fastest. Produce the CM output in the same order.

```@example data
from_values.params[1:4, :]
```

### Letting `CMSample` choose

!!! tierbrief
    `CMSample(matrix)` returns a `GridCMSample` if the rows form a grid and a
    `ScatteredCMSample` if not.

!!! tierfull
    When the matrix is not a grid, an `@info` message reports that a `ScatteredCMSample` was
    made. If you meant a grid, look for values that should be equal and differ in the last
    digits.

```@example data
grid      = CMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]; names = ["cm_a", "cm_b"])
scattered = ScatteredCMSample([0.13 0.7; 0.42 0.2; 0.91 0.55]; names = ["cm_a", "cm_b"])
typeof(grid), typeof(scattered)
```

### Arranging per-set values on the grid

!!! tierbrief
    `reshapeToGrid` turns a vector with one value per CM parameter set into an array shaped
    like the grid.

!!! tierfull
    Position `i` along dimension `d` of the result belongs to the `i`-th smallest value of CM
    parameter `d`, whatever the order of the rows. This is the shape needed for a heat map over
    two CM parameters.

```@example data
reshapeToGrid(grid, [11, 12, 21, 22])
```

## Conditions and the pre-processing function

!!! tierbrief
    A condition is a label. The SM is called once per condition with that label, and its
    `pre_processor` turns the fitted parameters into the parameters used under that condition.

!!! tierfull
    Conditions are the experimental settings under which each CM parameter set was run, for
    example control and treated. One set of SM parameters is fitted to all conditions of a CM
    parameter set together: the loss is summed over the conditions.

    The package attaches no numbers to a condition. For each condition the SM is evaluated with
    the condition's label, a `String`, as its `condition` argument. For a `CMData` the labels
    are those of its `conditions` keyword. What the label means is up to the SM. The usual
    place to say it is the `pre_processor`, a function `(p, condition) -> (p_new,
    condition_new)` that runs before the model: it receives the full fitted parameter vector
    and returns the vector the model itself uses.

    Below, the fitted parameters are `r`, `K` and a treatment `effect`. The logistic model
    takes only a rate and a capacity, and the pre-processor lowers the rate under `"treated"`.

    [`ConditionSpec`](@ref) is the type that holds the labels. With `CMData` you never build
    one; it is needed when you write your own data type
    ([Custom CM data types](../extend/custom_data.md)), and SmoreGSA.jl takes one as an
    argument.

```@example data
function applyTreatment(p, condition)
    rate = condition == "treated" ? p[1] * (1 - p[3]) : p[1]
    return ([rate, p[2]], condition)
end

sm = CustomSurrogateModel(fn = logistic, pre_processor = applyTreatment)

# CM output under two conditions: [n_times × n_conditions].
μc = hcat(vec(logistic(t, [0.6, 4.0], "control")), vec(logistic(t, [0.3, 4.0], "treated")))
two_conditions = CMData(mean = μc, sd = fill(0.05, size(μc)), times = t,
                        conditions = ["control", "treated"])

prior = ParameterPrior([0.01, 0.5, 0.0], [2.0, 10.0, 1.0]; names = ["r", "K", "effect"])
fit   = fitSurrogate(SMFitProblem(sm, two_conditions, prior))
fit.parameters
```

!!! tierdev
    The loop over conditions is in `_buildObjective` (`src/fitting/objective.jl`): for
    condition `k` it calls `_evaluate(sm, times, p, conditions[k])` and adds
    `_computeLoss(loss, prediction, slice, k)`. The conditions come from
    `SmoreBase._conditions(data)`.
