# SmoreBase.jl

SmoreBase.jl fits a surrogate model (SM) to the output of a complex model (CM) and quantifies the uncertainty of the fitted SM parameters.

!!! tierbrief
    You supply CM output as means and standard deviations, an SM, and a prior range for the SM
    parameters. `fitSurrogate` fits the SM once per CM parameter set, and `quantifyUncertainty`
    gives a confidence interval (CI) for each SM parameter.

!!! tierfull
    A CM is any simulator that is too slow to run many times, typically an agent-based model.
    An SM is a fast model with a few parameters, for example a small system of ordinary
    differential equations, that reproduces the CM output of interest. Fitting the SM at many
    CM parameter sets turns the CM's behaviour into a map from CM parameters to SM parameters
    with uncertainty, and that map is what the rest of the Smore.jl packages work with.

## Where it sits in the pipeline

**CM output and data → fit the SM (SmoreBase.jl) → profile the SM parameters (SmoreBase.jl) → posterior on CM parameters (SmoreFit.jl) or sensitivity (SmoreGSA.jl)**

!!! tierfull
    SmoreBase.jl covers the second and third steps and defines the types the other packages
    share: the container for CM output ([`CMData`](@ref)), the CM parameter sets the CM was run
    at ([`CMSample`](@ref)), the SM types, and the profile results. SmoreFit.jl compares the
    profiles of the CM output with the profile of real data to find the CM parameter sets that
    agree with the data. SmoreGSA.jl uses the profiles for global sensitivity analysis of the
    CM parameters. Smore.jl loads all three.

## Installation

SmoreBase.jl requires Julia 1.10 or later. It is registered in the [BergmanLabRegistry](https://github.com/drbergman-lab/BergmanLabRegistry), which you add once per Julia installation. In the Julia REPL, press `]` to reach the `pkg>` prompt, then run the lines below. The first line is needed only on a new Julia installation, which does not yet have Julia's General registry.

```
pkg> registry add General
pkg> registry add https://github.com/drbergman-lab/BergmanLabRegistry
pkg> add SmoreBase
```

`add Smore` instead installs [Smore.jl](https://github.com/drbergman-lab/Smore.jl), which brings SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together (`using Smore` loads all three); SmoreBase.jl can also be installed on its own, as above. Optional packages, added the same way:

- `OrdinaryDiffEq` — needed for `ODESurrogateModel`; see [OrdinaryDiffEq.jl](ext/ode.md).
- `PhysiCellModelManager` — needed to read PhysiCell output directly; see [PhysiCellModelManager.jl](ext/pcmm.md).
- `Plots` — activates the plot recipes for SmoreBase.jl results; see [Plotting](ext/plotting.md).

## A first example

!!! tierbrief
    Fit logistic growth, with SM parameters `r` and `K`, to CM output at one CM parameter set,
    and get a CI for each SM parameter. The SM here is the closed-form solution of
    `du = r·u·(1 − u/K)`, so the example needs no other package.
    [Getting started](man/getting_started.md) walks through the same steps with an ODE model
    and several CM parameter sets.

```@example home
using SmoreBase

logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
sm = CustomSurrogateModel(fn = logistic)

t    = collect(0.0:5.0:50.0)
data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.2, length(t)), times = t)

prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(sm, data, prior)

fit = fitSurrogate(problem)
uq  = quantifyUncertainty(ProfileLikelihood(), problem, fit, 1)

# One profile per SM parameter. Show each parameter's name and the two ends of its 95% CI.
[(curve.parameter_name, curve.ci_lower, curve.ci_upper) for curve in uq.profiles]
```

## Where next

| To do this | Read |
|---|---|
| Run the whole SmoreBase.jl workflow once | [Getting started](man/getting_started.md) |
| Put CM output and CM parameter sets into the right containers | [CM data and CM samples](man/data.md) |
| Define the SM, its prior range and the loss | [Surrogate models, priors and losses](man/models.md) |
| Fit, choose starting values, run fits in parallel | [Fitting the SM](man/fitting.md) |
| Profile the SM parameters and read the CIs | [Profile likelihood and CIs](man/uncertainty.md) |
| Draw SM parameters and predictions from the profiles | [Sampling SM parameters and predictions](man/sampling.md) |
| Interpolate CI ends between CM parameter sets | [CI interpolation across CM parameter sets](man/ci_interpolation.md) |
| Use an ODE model, PhysiCell output, or plots | [OrdinaryDiffEq.jl](ext/ode.md), [PhysiCellModelManager.jl](ext/pcmm.md), [Plotting](ext/plotting.md) |
| Add your own data type, loss, SM type, UQ method or CI interpolator | [Custom CM data types](extend/custom_data.md), [Custom losses](extend/custom_loss.md), [Custom surrogate model types](extend/custom_model.md), [Custom UQ methods](extend/custom_uq.md), [Custom CI interpolators](extend/custom_interp.md) |
| Look up a function or type | [API reference](api.md) |

## Related packages

| Package | What it does |
|---|---|
| [Smore.jl](https://drbergman-lab.github.io/Smore.jl/stable/) | Loads SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together; its docs show the [pipeline from CM output to accepted CM parameters](https://drbergman-lab.github.io/Smore.jl/stable/man/pipeline/) |
| [SmoreFit.jl](https://drbergman-lab.github.io/SmoreFit.jl/stable/) | Posterior on the CM parameters, from the profiles made here and real data |
| [SmoreGSA.jl](https://drbergman-lab.github.io/SmoreGSA.jl/stable/) | Global sensitivity analysis of SM outputs with respect to the CM parameters |
| [SmoreExamples.jl](https://drbergman-lab.github.io/SmoreExamples.jl/stable/) | Runnable notebooks that use the packages together |
