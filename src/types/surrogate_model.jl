"""
    AbstractSurrogateModel

Abstract supertype of surrogate models (SMs): fast models with a few parameters that are fitted
to complex model (CM) output. SmoreBase.jl provides [`ODESurrogateModel`](@ref) (an ODE system,
solved with OrdinaryDiffEq.jl) and [`CustomSurrogateModel`](@ref) (any function).

An SM maps a time grid, an SM parameter vector and a condition label to a prediction matrix
`[n_times × n_variables]`.

# Example
```jldoctest
julia> CustomSurrogateModel(fn = (t, p, condition) -> reshape(p[1] .* t, :, 1)) isa AbstractSurrogateModel
true
```

# Extended help

## Developer notes

A subtype needs one method, `SmoreBase._evaluate(sm, t, p, condition) -> Matrix`, with rows
for the times in `t` and columns for the output variables. Without it, fitting throws
`No _evaluate method defined for <type>`. See the "Custom surrogate model types" page of the
manual.
"""
abstract type AbstractSurrogateModel end

"""
    ODESurrogateModel(; ode_fn, y0, solver, output_variables = nothing, pre_processor = nothing,
                        post_processor = nothing, t0 = 0.0, abstol = 1e-6, reltol = 1e-3)

Surrogate model (SM) defined by an ODE system, written in the SciML in-place form
`ode_fn(du, u, p, t)`, where `p` is the SM parameter vector.

The model can be constructed with SmoreBase.jl alone, but solving it needs OrdinaryDiffEq.jl:
run `using OrdinaryDiffEq` before fitting. Without it, the first evaluation throws an error that
says so.

The prediction at the requested times is the ODE solution started from `y0` at time `t0` and
saved at those times, restricted to the columns in `output_variables`. Its shape is
`[n_times × n_variables]`.

# Fields (each is a keyword argument of the constructor)
- `ode_fn` — in-place ODE RHS: `f!(du, u, p, t)`
- `t0` — start of the ODE solve `tspan`; the state at `t0` is `y0`. Observations are returned at
  the requested `t` via `saveat`, independent of `t0` (default `0.0`)
- `y0` — initial conditions (`Vector{Float64}`)
- `solver` — ODE algorithm (e.g., `Tsit5()`)
- `output_variables` — indices of state variables that correspond to observables (`nothing` → all)
- `pre_processor` — `nothing` (default) or a function `(p, condition) -> (p_new, condition_new)`,
  applied before solving. `condition` is the condition label (a `String`); the ODE is solved with
  `p_new`. Use it to turn the fitted parameters into the ODE's parameters, for example to apply a
  treatment effect under one condition
- `post_processor` — `nothing` (default) or a function `A -> A_new` applied to the prediction
  matrix after solving
- `abstol`, `reltol` — ODE solver tolerances (defaults `1e-6` and `1e-3`)

# Example
Logistic growth, `du = r·u·(1 − u/K)`, with SM parameters `p = [r, K]`:

```julia
using SmoreBase, OrdinaryDiffEq
sm = ODESurrogateModel(
    ode_fn = (du, u, p, t) -> (du[1] = p[1] * u[1] * (1 - u[1] / p[2])),
    y0     = [0.01],
    solver = Tsit5(),
)
```

The "OrdinaryDiffEq" page of the manual fits this model to data.
"""
struct ODESurrogateModel{F,Pre,Post} <: AbstractSurrogateModel
    ode_fn::F
    t0::Float64
    y0::Vector{Float64}
    solver::Any
    output_variables::Union{Nothing,Vector{Int}}
    pre_processor::Pre
    post_processor::Post
    abstol::Float64
    reltol::Float64
end

function ODESurrogateModel(;
    ode_fn,
    y0,
    solver,
    output_variables = nothing,
    pre_processor    = nothing,
    post_processor   = nothing,
    t0::Real         = 0.0,
    abstol::Real     = 1e-6,
    reltol::Real     = 1e-3,
)
    return ODESurrogateModel(
        ode_fn, Float64(t0), y0, solver,
        output_variables,
        pre_processor, post_processor,
        Float64(abstol), Float64(reltol),
    )
end

"""
    CustomSurrogateModel(; fn, pre_processor = nothing, post_processor = nothing)

Surrogate model (SM) defined by a function you supply.

`fn` may be a closed-form solution, a numerical solve (e.g. a PDE method-of-lines integration),
a lookup table, or any other mapping. Anything the function needs beyond `(t, p, condition)` —
such as an initial condition, a spatial mesh, or solver settings — is captured in its closure.

`fn` is called as `fn(t, p, condition)` and must return a matrix with one row per time in `t`
and one column per output variable. `t` is the data's time grid (`nothing` when the data have no
time axis), `p` the SM parameter vector and `condition` the condition label (a `String`), both
after the `pre_processor`. During fitting `p` holds `ForwardDiff.Dual` numbers, so `fn` must
accept any `Real` element type: do not convert `p` to `Float64` or write into a `Float64` array.

# Fields (each is a keyword argument of the constructor)
- `fn` — the SM function
- `pre_processor` — `nothing` (default) or a function `(p, condition) -> (p_new, condition_new)`,
  applied before `fn`
- `post_processor` — `nothing` (default) or a function `A -> A_new` applied to the prediction
  matrix that `fn` returns

# Examples
The closed-form solution of logistic growth, with SM parameters `p = [r, K]` and initial value
0.01:

```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> sm = CustomSurrogateModel(fn = logistic);

julia> round.(sm.fn([0.0, 50.0], [0.6, 4.0], "c1"); digits = 2)
2×1 Matrix{Float64}:
 0.01
 4.0
```

A pre-processor that halves the growth rate under the condition `"treated"`:

```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> halve(p, condition) = (condition == "treated" ? [p[1] / 2, p[2]] : p, condition);

julia> sm = CustomSurrogateModel(fn = logistic, pre_processor = halve);

julia> sm.pre_processor([0.6, 4.0], "treated")
([0.3, 4.0], "treated")
```
"""
struct CustomSurrogateModel{F,Pre,Post} <: AbstractSurrogateModel
    fn::F
    pre_processor::Pre
    post_processor::Post
end

function CustomSurrogateModel(;
    fn,
    pre_processor   = nothing,
    post_processor  = nothing,
)
    return CustomSurrogateModel(fn, pre_processor, post_processor)
end

# ── internal evaluation helpers ───────────────────────────────────────────────

"""
    _applyPreprocessor(sm, p, condition) -> (p_new, condition_new)

Apply the `pre_processor` field of `sm` to the SM parameters `p` and the condition label. If
the field is `nothing`, return `(p, condition)` unchanged. Common uses: a log-space to linear
parameter transform, condition-dependent parameter adjustments.

`sm` only needs a `pre_processor` field. A custom surrogate model type with such a field can
call this from its `_evaluate` method.
"""
function _applyPreprocessor(sm, p, condition)
    isnothing(sm.pre_processor) && return (p, condition)
    return sm.pre_processor(p, condition)
end

"""
    _applyPostprocessor(sm, result) -> Matrix

Apply the `post_processor` field of `sm` to the prediction matrix `result`
(`[n_times × n_outputs]`). If the field is `nothing`, return `result` unchanged.

`sm` only needs a `post_processor` field. A custom surrogate model type with such a field can
call this from its `_evaluate` method.
"""
function _applyPostprocessor(sm, result)
    isnothing(sm.post_processor) && return result
    return sm.post_processor(result)
end

"""
    _evaluate(sm, t, p, condition) -> Matrix{Float64}

Internal evaluation entry point. Returns a `[n_times × n_outputs]` matrix of SM predictions.

For both built-in surrogate model types (`CustomSurrogateModel` and `ODESurrogateModel`), this
applies the `pre_processor` to `(p, condition)`, evaluates the model, then applies the
`post_processor` to the resulting prediction matrix.
"""
function _evaluate(sm::CustomSurrogateModel, t, p, condition)
    p_eff, c_eff = _applyPreprocessor(sm, p, condition)
    result = sm.fn(t, p_eff, c_eff)
    return _applyPostprocessor(sm, result)
end

# Generic fallback: catches any AbstractSurrogateModel subtype that has no _evaluate method.
# The ODE extension overrides this for ODESurrogateModel specifically.
function _evaluate(sm::AbstractSurrogateModel, args...)
    msg = "No `_evaluate` method defined for $(typeof(sm))."
    if sm isa ODESurrogateModel
        msg *= " Load OrdinaryDiffEq first (`using OrdinaryDiffEq`) to activate the ODE extension."
    end
    error(msg)
end
