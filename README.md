# SmoreBase.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://drbergman-lab.github.io/SmoreBase.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://drbergman-lab.github.io/SmoreBase.jl/dev/)
[![Build Status](https://github.com/drbergman-lab/SmoreBase.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/drbergman-lab/SmoreBase.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/drbergman-lab/SmoreBase.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/drbergman-lab/SmoreBase.jl)

SmoreBase.jl fits a surrogate model (SM) to the output of a complex model (CM), such as an agent-based model, and quantifies the uncertainty of the fitted SM parameters with profile likelihoods. It is the core library of the [Smore.jl](https://github.com/drbergman-lab/Smore.jl) packages, a Julia port and generalization of the MATLAB framework [SMoReParS](https://github.com/drbergman/SMoReParS), and defines the types that the other packages share.

Where it sits in the pipeline: **CM output and data → fit the SM (SmoreBase.jl) → profile the SM parameters (SmoreBase.jl) → posterior on CM parameters (SmoreFit.jl) or sensitivity (SmoreGSA.jl)**.

## Installation

SmoreBase.jl requires Julia 1.10 or later. It is registered in the [BergmanLabRegistry](https://github.com/drbergman-lab/BergmanLabRegistry), which you add once per Julia installation. In the Julia REPL, press `]` to reach the `pkg>` prompt, then run the lines below. The first line is needed only on a new Julia installation, which does not yet have Julia's General registry.

```
pkg> registry add General
pkg> registry add https://github.com/drbergman-lab/BergmanLabRegistry
pkg> add SmoreBase
```

`add Smore` instead installs [Smore.jl](https://github.com/drbergman-lab/Smore.jl), which brings SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together (`using Smore` loads all three); SmoreBase.jl can also be installed on its own, as above. Optional packages, added the same way:

- `OrdinaryDiffEq` — needed for `ODESurrogateModel`, as in the Quick Start below.
- `PhysiCellModelManager` — needed to read PhysiCell output directly.
- `Plots` — activates the plot recipes for SmoreBase.jl results.

## Quick Start

```julia
using SmoreBase
using OrdinaryDiffEq   # needed to solve an ODESurrogateModel

# Surrogate model: logistic growth, du = r·u·(1 − u/K), with SM parameters p = [r, K]
sm = ODESurrogateModel(
    ode_fn = (du, u, p, t) -> (du[1] = p[1] * u[1] * (1 - u[1] / p[2])),
    y0     = [0.01],
    solver = Tsit5(),
)

# CM output: a mean and a standard deviation at each time, one column per CM parameter set.
# Two made-up CM parameter sets here; in practice these come from replicate CM runs.
t    = collect(0.0:5.0:50.0)
μ    = hcat([4.0 / (1 + 399 * exp(-0.4 * τ)) for τ in t],
            [4.0 / (1 + 399 * exp(-0.6 * τ)) for τ in t])
data = CMData(mean = μ, sd = fill(0.2, size(μ)), times = t, cm_param_sets = 2)

# Prior range and name of each SM parameter; bundle everything into one problem
prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(sm, data, prior)   # the loss defaults to GaussianNLL()

# Fit: one fit per CM parameter set
fit = fitSurrogate(problem)
fit.parameters                            # [n_cm_param_sets × n_sm_params]

# Profile likelihood: one result per CM parameter set, one profile and CI per SM parameter
uq    = quantifyUncertainty(ProfileLikelihood(), problem, fit)
curve = uq[1].profiles[1]                 # r at the first CM parameter set
curve.ci_lower, curve.ci_upper            # `nothing` marks an open CI side

# SM predictions with uncertainty, for the first CM parameter set
samples = sampleSMPredictions(problem, uq[1])
size(samples.predictions)                 # [n_times × n_variables × nSamples]
```

## Documentation

The [documentation](https://drbergman-lab.github.io/SmoreBase.jl/stable/) has a guide for each task (CM data and CM samples, surrogate models and priors, fitting, profile likelihood and CIs, sampling, CI interpolation), pages for the OrdinaryDiffEq.jl, PhysiCellModelManager.jl and plotting extensions, pages on extending the package with your own data type, loss, SM type or UQ method, and the API reference. A selector in the sidebar sets how much explanation each page shows.

## Related packages

- [Smore.jl](https://github.com/drbergman-lab/Smore.jl) — loads SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together
- [SmoreFit.jl](https://github.com/drbergman-lab/SmoreFit.jl) — posterior on the CM parameters, from the profiles made here and real data
- [SmoreGSA.jl](https://github.com/drbergman-lab/SmoreGSA.jl) — global sensitivity analysis with respect to the CM parameters
- [SmoreExamples.jl](https://github.com/drbergman-lab/SmoreExamples.jl) — runnable notebooks that use the packages together

## Roadmap

- [ ] `ODESurrogateModel.y0` — extend to `Dict{String,Vector{Float64}}` for condition-specific initial conditions; relatedly, allow `pre_processor` to alter `y0` itself (not just `p`/`condition`) for conditions that change an initial compartment value (e.g. immunotherapy). Scoped to `ODESurrogateModel` only — `CustomSurrogateModel` closures own their own initial condition — see PRD.md
- [ ] Individual-runs CM data — fit to each replicate rather than mean ± SD (replicate-axis `AbstractCMData` subtype + matching loss); the PCMM extension would then gain a kwarg to choose summary stats vs individual runs — see PRD.md
- [ ] Pipeline persistence — HDF5 serialization/deserialization of `CMData`, `SMFitResult`, `ProfileLikelihoodResult`, `SampledPredictions`
