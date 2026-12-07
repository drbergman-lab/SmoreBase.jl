# Custom surrogate model types

A new surrogate model (SM) type is a subtype of `AbstractSurrogateModel` with one method that turns times, SM parameters and a condition into a prediction matrix.

## When a new type is needed

!!! tierbrief
    Usually it is not: `CustomSurrogateModel(fn = ...)` wraps any function. Define a type when
    you want to dispatch on it.

!!! tierfull
    [`CustomSurrogateModel`](@ref) already accepts any function of `(t, p, condition)`, with
    whatever it needs captured in a closure. A type of your own is worth it when the model has
    settings you want to keep as named fields, when other code needs to recognize the model by
    its type, or when the evaluation should live in a package extension, as it does for
    [`ODESurrogateModel`](@ref).

## The method to define

!!! tierbrief
    `SmoreBase._evaluate(sm, t, p, condition)` returns a matrix with one row per time in `t`
    and one column per output variable.

!!! tierfull
    - `t` is the time grid of the data (`nothing` for data without a time axis).
    - `p` is the SM parameter vector. During fitting it holds `ForwardDiff.Dual` numbers, so
      the method must be generic in the element type.
    - `condition` is the label of the condition being evaluated, a `String`.
    - The columns of the result must match the variables of the data, and the rows its times.

    The function is internal to SmoreBase.jl, so the method is added with the `SmoreBase.`
    prefix. Nothing else is required: fitting, profiling and prediction sampling all go through
    this one method. A type without it fails at the first evaluation with
    `No _evaluate method defined for <type>`.

    Pre- and post-processors are not applied for you. If your type should support them, give
    it `pre_processor` and `post_processor` fields and call
    `SmoreBase._applyPreprocessor(sm, p, condition)` and
    `SmoreBase._applyPostprocessor(sm, result)` in your method, as the built-in types do.

```@example custommodel
using SmoreBase

# Exponential decay from a known initial value, with one SM parameter: the decay rate.
struct ExponentialDecay <: AbstractSurrogateModel
    initial_value::Float64
end

SmoreBase._evaluate(sm::ExponentialDecay, t, p, condition) =
    reshape(sm.initial_value .* exp.(-p[1] .* t), :, 1)
nothing # hide
```

!!! tierdev
    `_evaluate` is called from `_buildObjective` (`src/fitting/objective.jl`), from
    `sampleSMPredictions` (`src/sampling.jl`) and from the `SMFitPlot` recipe. The fallback
    method in `src/types/surrogate_model.jl` throws the "No `_evaluate` method" error; the
    methods for the built-in types are in the same file and in
    `ext/SmoreBaseOrdinaryDiffEqExt.jl`.

## Using it

!!! tierbrief
    The new type goes wherever an SM goes.

```@example custommodel
t    = collect(0.0:0.5:5.0)
data = CMData(mean = 2.0 .* exp.(-0.3 .* t), sd = fill(0.05, length(t)), times = t)

problem = SMFitProblem(ExponentialDecay(2.0), data, ParameterPrior([0.0], [2.0]; names = ["decay"]))
fit     = fitSurrogate(problem)
method  = ProfileLikelihood(n_points = 41, bounds = ParameterPrior([0.2], [0.4]))
curve   = quantifyUncertainty(method, problem, fit, 1).profiles[1]

round(fit.parameters[1, 1]; digits = 3), round(curve.ci_lower; digits = 3), round(curve.ci_upper; digits = 3)
```
