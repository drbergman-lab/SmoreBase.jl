# Fitting the SM

`fitSurrogate` fits the surrogate model (SM) to the complex model (CM) output, once per CM parameter set.

```@example fitting
using SmoreBase

logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t = collect(0.0:5.0:50.0)

# CM output at three CM parameter sets (here: three growth rates).
μ    = hcat([vec(logistic(t, [rate, 4.0], "c1")) for rate in (0.4, 0.6, 0.8)]...)
data = CMData(mean = μ, sd = fill(0.05, size(μ)), times = t, cm_param_sets = 3)

prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior)
nothing # hide
```

## The fit and its result

!!! tierbrief
    `fitSurrogate(problem)` returns an `SMFitResult`. Row `i` of `parameters` is the fitted SM
    parameter vector of CM parameter set `i`, with columns in the order of the prior's names.

!!! tierfull
    Each CM parameter set is an independent optimization problem: find the SM parameters,
    within the prior range, that minimize the loss summed over the conditions. With the default
    loss this is the maximum-likelihood estimate. The optimizer is a box-constrained L-BFGS
    (`Fminbox(LBFGS())` from Optim.jl) with gradients from automatic differentiation.

    Besides `parameters`, the result holds `errors` (the objective value at the fit; with the
    default loss, the log-likelihood is its negative), `initial_parameters` (the starting
    values used), `prior`, `converged` and `optim_results`.

    `converged[i]` is `true` when the final objective value is finite. It does not say that
    the optimizer met its tolerances; for that, read the optimizer's own return code,
    `optim_results[i].retcode`. A local optimizer can also stop at a local minimum: if a fit
    looks wrong, try other starting values.

```@example fitting
fit = fitSurrogate(problem)

round.(fit.parameters; digits = 3), fit.converged, [string(r.retcode) for r in fit.optim_results]
```

!!! tierdev
    `_fitOneCmParamSet` in `src/fitting/parallel.jl` slices the data, builds the objective
    with `_buildObjective`, and calls `solve(problem, Fminbox(LBFGS()); optimOptions...)` with
    `Optimization.AutoForwardDiff()`. It returns `(parameters, objective, converged,
    solution)`; `_fitAllCmParamSets` maps it over the CM parameter sets with the executor and
    assembles the matrices.

## Starting values

!!! tierbrief
    Pass no starting values, one vector for all CM parameter sets, or a matrix with one row per
    CM parameter set.

!!! tierfull
    - **None.** Every fit starts from the median of each parameter's prior distribution. For a
      prior given as a range, that is the middle of the range.
    - **A vector** of length `n_sm_params`. Every fit starts there.
    - **A matrix** `[n_cm_param_sets × n_sm_params]`. Fit `i` starts from row `i`. Use this to
      start each fit near the answer you expect for that CM parameter set, or to restart only
      the fits that went wrong. A matrix of the wrong size throws an `ArgumentError`.

    The starting values that were used are stored in `fit.initial_parameters`.

```@example fitting
from_medians = fitSurrogate(problem)
from_vector  = fitSurrogate(problem, [0.5, 5.0])
from_matrix  = fitSurrogate(problem, [0.3 4.5; 0.5 4.5; 0.9 4.5])

from_medians.initial_parameters[1, :], from_vector.initial_parameters[1, :], from_matrix.initial_parameters[1, :]
```

!!! tierjournal "2026-07-02 — Default starting values are the prior medians"
    Decided: `fitSurrogate(problem)` starts from `median.(problem.prior.distributions)`. The
    median is a sensible central value for any univariate distribution, not only a uniform one.
    The vector form existed already; the no-argument form calls it.

## Running the fits in parallel: `executor`

!!! tierbrief
    `executor` chooses how the fits of the CM parameter sets are run: `:serial` (default),
    `:threads`, `:distributed`, or any function that behaves like `map`.

!!! tierfull
    The fits are independent, so they can run side by side.

    - `:serial` runs them one after another with `map`.
    - `:threads` uses `ThreadsX.map`. Load ThreadsX.jl first (`using ThreadsX`) and start
      Julia with several threads, for example `julia --threads=8`.
    - `:distributed` uses `Distributed.pmap`. Load Distributed first, add worker processes with
      `addprocs`, and make SmoreBase.jl and the code of your SM available on them with
      `@everywhere`. With no workers, `pmap` runs on the main process.
    - A function is called as `executor(f, 1:n_cm_param_sets)` and must return the results of
      `f` in order. This is how to use another scheduler, add a progress bar, or submit to a
      cluster.

    Any other symbol throws an `ArgumentError`, and so do `:threads` and `:distributed` when
    the package they need is not loaded. All executors give the same result up to
    floating-point details. [`quantifyUncertainty`](@ref) takes the same keyword.

```@example fitting
using ThreadsX, Distributed

serial      = fitSurrogate(problem; executor = :serial)
threaded    = fitSurrogate(problem; executor = :threads)
distributed = fitSurrogate(problem; executor = :distributed)

# Any map-like function: here, one that reports each fit as it starts.
function reportingMap(f, indices)
    return map(indices) do i
        println("fitting CM parameter set ", i)
        f(i)
    end
end
custom = fitSurrogate(problem; executor = reportingMap)

threaded.parameters ≈ serial.parameters, distributed.parameters ≈ serial.parameters,
custom.parameters ≈ serial.parameters
```

!!! tierdev
    `_resolveExecutor` in `src/fitting/parallel.jl` maps a symbol to a function and passes any
    other value through unchanged. For `:threads` and `:distributed` it searches
    `Base.loaded_modules` for the module by name at call time, which is why neither package is
    a dependency of SmoreBase.jl, and why the error for a missing package is raised only when
    the executor is used.

!!! tierjournal "2026-07-02 — One executor keyword for fitting and profiling"
    Decided: `quantifyUncertainty` reuses `_resolveExecutor`, and when it runs the fit itself
    the same executor serves both stages. Rejected: separate keywords for the two stages; a
    caller who wants threads for profiling wants them for the much cheaper fit too.

## Optimizer options

!!! tierbrief
    `optimOptions` is a `NamedTuple` of keyword arguments passed to Optimization.jl's `solve`.

!!! tierfull
    Use it for the options `solve` understands, such as `maxiters`. The default, `(;)`, passes
    nothing.

```@example fitting
limited = fitSurrogate(problem; optimOptions = (; maxiters = 200))
round.(limited.parameters; digits = 3)
```
