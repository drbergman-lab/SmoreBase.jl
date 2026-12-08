# Custom CM data types

When complex model (CM) output does not fit a `CMData`, define your own subtype of `AbstractCMData` and a few methods, and every fitting and profiling function accepts it.

!!! tierbrief
    A custom data type needs two methods: one that returns the data of a single CM parameter
    set, and one that returns the number of CM parameter sets. The rest have defaults.

!!! tierfull
    [`CMData`](@ref) stores a mean and a standard deviation in a 4-D array. Reasons to want
    something else include extra information that the loss needs (weights, replicate-level
    values, censoring flags) and output that is not an array of that shape. The functions to
    define are internal to SmoreBase.jl (their names start with an underscore), so methods are
    added with the `SmoreBase.` prefix.

## The methods to define

!!! tierbrief
    Required on the data type: `SmoreBase._sliceCmParamSet(data, i)` and
    `SmoreBase.n_cm_param_sets(data)`. Override `SmoreBase._times(data)` and
    `SmoreBase._conditions(data)` when the data have a time axis or several conditions.

### On the data type

!!! tierfull
    [`n_times`](@ref) and [`n_conditions`](@ref) follow from `_times` and `_conditions`; do not
    define them. [`n_variables`](@ref) is not called by fitting or profiling; define it only
    if you want it yourself.

    `_times(data)` is what [`quantifyUncertainty`](@ref) stores in its result and what
    [`sampleSMPredictions`](@ref) evaluates the surrogate model (SM) on, and it must be a
    vector for profiling to work.

    **What is not checked.** The check that [`SMFitProblem`](@ref) makes on the standard
    deviations applies to `CMData` only. The plot recipe for [`SMFitPlot`](@ref) also needs a
    `CMData`.

| Method | Required? | What it returns | Default |
|---|---|---|---|
| `SmoreBase._sliceCmParamSet(data, i::Int)` | yes | the data of CM parameter set `i`, as an [`AbstractCMDataSlice`](@ref) | none |
| `SmoreBase.n_cm_param_sets(data)` | yes | the number of CM parameter sets | none |
| `SmoreBase._times(data)` | for data with a time axis | the time grid as a `Vector`, or `nothing` | `nothing` |
| `SmoreBase._conditions(data)` | for more than one condition | a [`ConditionSpec`](@ref) with the condition labels | `ConditionSpec()`, one condition `"default"` |

### On the slice

!!! tierfull
    The slice is the object the loss receives. The simplest choice is to return a
    [`CMDataSlice`](@ref) built from views of your arrays; then nothing more is needed. If the
    loss needs extra fields, define your own subtype of `AbstractCMDataSlice`, and then the
    methods in the table below.

    With a [`CustomLoss`](@ref), the three accessors `_mean`, `_sd` and `_cov` are not needed:
    your loss function reads whatever fields it wants from the slice.

| Method | Required? | What it returns | Default |
|---|---|---|---|
| `SmoreBase._times(slice)` | for data with a time axis | the time grid; the SM is evaluated at these times during fitting | `nothing` |
| `SmoreBase._mean(slice)` | to use [`GaussianNLL`](@ref) | means, `[n_times, n_variables, n_conditions]` | none |
| `SmoreBase._sd(slice)` | to use `GaussianNLL` | standard deviations, same shape | none |
| `SmoreBase._cov(slice)` | to use `GaussianNLL` | covariance `[n_variables, n_variables, n_times, n_conditions]`, or `nothing` | none |

!!! tierdev
    The defaults are in `src/types/cm_data.jl`. Slicing happens once per CM parameter set, in
    `_fitOneCmParamSet` and in the single-index `quantifyUncertainty` method, before the
    optimization loop; the objective then sees only the slice. Return views (`@view`), not
    copies, of anything indexed by CM parameter set, and pass shared arrays such as the time
    grid as they are.

!!! tierjournal "2026-05-22 — Slice the data at the CM parameter set"
    Decided: `AbstractCMDataSlice <: AbstractCMData`, with `CMDataSlice` holding views. The
    objective and the loss receive only the slice of the CM parameter set being fitted; they
    had been handed the whole container plus an index they had no business knowing. The loss
    reads a slice through `_mean`, `_sd` and `_cov`, so a custom slice type is free to name its
    fields as it likes.
    Rejected: turning the result types into arrays of per-set structs; the matrix layout suits
    numerical work.

## A worked example

!!! tierbrief
    CM output measured by two assays of different reliability: a data type that carries a
    noise scale per condition next to an ordinary `CMData`.

!!! tierfull
    `ScaledCMData` wraps a `CMData` and a vector with one scale factor per condition. Its slice
    type carries the factors along, so the loss can use them. The two required methods forward
    to the wrapped `CMData`; `_times` and `_conditions` are overridden because the data have a
    time axis and two conditions.

    Defining `_mean`, `_sd` and `_cov` on the slice makes the default loss work: `_sd` returns
    the standard deviations multiplied by the scale of each condition.

```@example customdata
using SmoreBase

struct ScaledCMData <: AbstractCMData
    base::CMData{Float64}
    scale::Vector{Float64}          # one factor per condition
end

struct ScaledCMDataSlice{S<:CMDataSlice} <: AbstractCMDataSlice
    base_slice::S
    scale::Vector{Float64}
end

# Required on the data type.
SmoreBase._sliceCmParamSet(data::ScaledCMData, i::Int) =
    ScaledCMDataSlice(SmoreBase._sliceCmParamSet(data.base, i), data.scale)
SmoreBase.n_cm_param_sets(data::ScaledCMData) = n_cm_param_sets(data.base)

# Time axis and conditions.
SmoreBase._times(data::ScaledCMData)      = data.base.times
SmoreBase._conditions(data::ScaledCMData) = ConditionSpec(data.base.condition_labels)

# On the slice: the time grid, and the accessors that GaussianNLL reads.
SmoreBase._times(slice::ScaledCMDataSlice) = slice.base_slice.times
SmoreBase._mean(slice::ScaledCMDataSlice)  = slice.base_slice.μ
SmoreBase._sd(slice::ScaledCMDataSlice)    = slice.base_slice.σ .* reshape(slice.scale, 1, 1, :)
SmoreBase._cov(slice::ScaledCMDataSlice)   = nothing
nothing # hide
```

## Using it

!!! tierbrief
    The custom type goes wherever a `CMData` goes: `SMFitProblem`, `fitSurrogate`,
    `quantifyUncertainty`, `sampleSMPredictions`.

!!! tierfull
    In the example, assay B reads 0.3 too high and is given five times the noise of assay A.
    With the scale, the fit stays close to the growth rate 0.6 and capacity 4 that assay A
    shows; fitting the plain `CMData`, where both assays count equally, is pulled further
    towards assay B.

```@example customdata
logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t  = collect(0.0:5.0:50.0)
μ  = hcat(vec(logistic(t, [0.6, 4.0], "assay A")), vec(logistic(t, [0.6, 4.0], "assay B")) .+ 0.3)

base = CMData(mean = μ, sd = fill(0.2, size(μ)), times = t, conditions = ["assay A", "assay B"])
data = ScaledCMData(base, [1.0, 5.0])

sm    = CustomSurrogateModel(fn = logistic)
prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])

scaled_fit = fitSurrogate(SMFitProblem(sm, data, prior))
plain_fit  = fitSurrogate(SMFitProblem(sm, base, prior))

round.(scaled_fit.parameters; digits = 2), round.(plain_fit.parameters; digits = 2)
```

```@example customdata
problem = SMFitProblem(sm, data, prior)
uq      = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, scaled_fit, 1)

n_times(data), n_conditions(data), round(uq.profiles[1].ci_lower; digits = 2), round(uq.profiles[1].ci_upper; digits = 2)
```

## With a custom loss instead of the accessors

!!! tierbrief
    A `CustomLoss` function receives your slice type and can read its fields directly, so
    `_mean`, `_sd` and `_cov` are not needed.

!!! tierfull
    The loss below is the same scaled Gaussian negative log-likelihood, written out. It gives
    the same fit as the accessor route above. See [Custom losses](custom_loss.md) for what a
    loss function must do.

```@example customdata
function scaledNLL(prediction, slice::ScaledCMDataSlice, condition_idx)
    μ = @view slice.base_slice.μ[:, :, condition_idx]
    σ = slice.scale[condition_idx] .* @view slice.base_slice.σ[:, :, condition_idx]
    return 0.5 * sum(((prediction .- μ) ./ σ) .^ 2) + 0.5 * sum(log.(2π .* σ .^ 2))
end

loss_fit = fitSurrogate(SMFitProblem(sm, data, prior; loss = CustomLoss(scaledNLL)))
loss_fit.parameters ≈ scaled_fit.parameters
```

## Returning a `CMDataSlice` from your own arrays

!!! tierbrief
    If your type stores its own arrays and the default loss is enough, build a `CMDataSlice`
    from views and define nothing on the slice.

!!! tierfull
    The positional constructor takes the mean and standard deviation of one CM parameter set
    as 3-D arrays `[n_times, n_variables, n_conditions]`, the covariance or `nothing`, the time
    grid or `nothing`, and three labels (the variable labels, the condition labels and the
    label of this CM parameter set), each of which may be `nothing`. All seven arguments are
    required.

```@example customdata
struct ArrayCMData <: AbstractCMData
    means::Array{Float64,4}     # [n_times, n_variables, n_conditions, n_cm_param_sets]
    sds::Array{Float64,4}
    times::Vector{Float64}
end

SmoreBase.n_cm_param_sets(data::ArrayCMData) = size(data.means, 4)
SmoreBase._times(data::ArrayCMData)          = data.times
SmoreBase._sliceCmParamSet(data::ArrayCMData, i::Int) = CMDataSlice(
    @view(data.means[:, :, :, i]),
    @view(data.sds[:, :, :, i]),
    nothing,          # no covariance
    data.times,
    nothing,          # variable labels
    nothing,          # condition labels
    nothing,          # label of this CM parameter set
)

array_data = ArrayCMData(reshape(μ[:, 1], :, 1, 1, 1), fill(0.2, length(t), 1, 1, 1), t)
round.(fitSurrogate(SMFitProblem(sm, array_data, prior)).parameters; digits = 2)
```
