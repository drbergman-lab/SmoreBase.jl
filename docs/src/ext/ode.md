# OrdinaryDiffEq.jl

Loading OrdinaryDiffEq.jl lets an `ODESurrogateModel` be solved, so that a surrogate model (SM) can be written as a system of ordinary differential equations.

## Loading the extension

!!! tierbrief
    Install OrdinaryDiffEq.jl with `pkg> add OrdinaryDiffEq`, then load it next to SmoreBase.jl.

!!! tierfull
    SmoreBase.jl does not depend on OrdinaryDiffEq.jl. An [`ODESurrogateModel`](@ref) can be
    constructed without it, but evaluating one, and therefore fitting one, needs the package
    extension `SmoreBaseOrdinaryDiffEqExt`, which Julia loads as soon as both packages are
    loaded. Without it, the first evaluation throws an error that tells you to run
    `using OrdinaryDiffEq`.

    The extension is tied to the OrdinaryDiffEq package itself. Loading only a solver
    sub-package, such as OrdinaryDiffEqTsit5, does not activate it.

```@example ode
using SmoreBase, OrdinaryDiffEq
nothing # hide
```

!!! tierdev
    The extension is `ext/SmoreBaseOrdinaryDiffEqExt.jl`, declared under `[weakdeps]` and
    `[extensions]` in `Project.toml`. It adds one method,
    `SmoreBase._evaluate(::ODESurrogateModel, t, p, condition)`. The fallback `_evaluate` in
    `src/types/surrogate_model.jl` produces the "Load OrdinaryDiffEq first" error.

!!! tierjournal "2026-05-19 — OrdinaryDiffEq.jl as a weak dependency"
    Decided: the ODE solve lives in a package extension. OrdinaryDiffEq.jl is a large
    dependency, and users whose SM is a plain function should not pay for it.

## An ODE surrogate model

!!! tierbrief
    Give the right-hand side `ode_fn(du, u, p, t)`, the initial state `y0` and a solver. The SM
    parameters are the vector `p`.

!!! tierfull
    The example is logistic growth, `du = r·u·(1 − u/K)`, with `p = [r, K]`. The model is
    solved from `y0` at time `t0` (default 0) to the last time of the data, and the solution is
    read off at the data's times; these become the rows of the prediction, and the state
    variables its columns.

    `solver` is any OrdinaryDiffEq.jl algorithm. Fitting differentiates through the solve with
    ForwardDiff.jl, so `ode_fn` must not assume `Float64` values.

```@example ode
sm = ODESurrogateModel(
    ode_fn = (du, u, p, t) -> (du[1] = p[1] * u[1] * (1 - u[1] / p[2])),
    y0     = [0.01],
    solver = Tsit5(),
)

# CM output: here the exact logistic curve for r = 0.6, K = 4.
t     = collect(0.0:5.0:50.0)
exact = [4.0 / (1 + (4.0 / 0.01 - 1) * exp(-0.6 * τ)) for τ in t]
data  = CMData(mean = exact, sd = fill(0.2, length(t)), times = t)

prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(sm, data, prior)
fit     = fitSurrogate(problem)

round.(fit.parameters; digits = 3)
```

!!! tierdev
    The extension applies the pre-processor, builds
    `ODEProblem(sm.ode_fn, sm.y0, (sm.t0, t[end]), p)`, and calls
    `solve(problem, sm.solver; abstol, reltol, saveat = t)`. The saved states are stacked into
    `[n_times × n_states]`, the columns in `output_variables` are kept, and the post-processor
    is applied.

## Options

!!! tierbrief
    `output_variables` selects which state variables are observed, `t0` sets the time at which
    `y0` holds, `abstol` and `reltol` set the solver tolerances, and `pre_processor` and
    `post_processor` transform the inputs and the output.

!!! tierfull
    - `output_variables` (default `nothing`: all states). A vector of state indices; the
      prediction has one column per index, in that order, and they must match the variables of
      the data.
    - `t0` (default `0.0`). `y0` is the state at `t0`, whatever the first time of the data is.
      Data that start later than `t0` are compared with the solution at their own times.
    - `abstol`, `reltol` (defaults `1e-6` and `1e-3`). Passed to the solver.
    - `pre_processor`, `post_processor` (default `nothing`). As for every SM; see
      [Surrogate models, priors and losses](../man/models.md).

    Below, a second state counts the cells that have died, but only the living cells are
    observed, and the observations start at `t = 10`.

```@example ode
function growthAndDeath(du, u, p, t)
    du[1] = p[1] * u[1] * (1 - u[1] / p[2]) - 0.05 * u[1]   # living cells
    du[2] = 0.05 * u[1]                                     # dead cells
end

sm2 = ODESurrogateModel(
    ode_fn           = growthAndDeath,
    y0               = [0.01, 0.0],
    solver           = Tsit5(),
    output_variables = [1],
    t0               = 0.0,
    abstol           = 1e-8,
    reltol           = 1e-6,
)

late  = collect(10.0:5.0:50.0)
data2 = CMData(mean = exact[3:end], sd = fill(0.2, length(late)), times = late)
fit2  = fitSurrogate(SMFitProblem(sm2, data2, prior))

round.(fit2.parameters; digits = 2)
```

!!! tierjournal "2026-06-15 — The pre-processor applies to ODE models too"
    Problem: the extension never called the pre-processor, so a `pre_processor` on an
    `ODESurrogateModel` was silently ignored. Decided: apply it first, before the solve, as for
    function-defined SMs. A test checks that doubling the rate in a pre-processor gives faster
    growth.

!!! tierjournal "2026-07-02 — t0 is a field of the model"
    Problem: the solve started at the first requested time, so `y0` was silently anchored at
    the first observation whenever that was not time 0. Decided: a `t0` field, default 0, set
    in the constructor. It could not be an argument of the evaluation call, whose signature is
    fixed across the extension boundary.
