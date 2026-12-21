using SmoreBase
using Distributions
using ForwardDiff
using JLD2
using OrdinaryDiffEq
using RecipesBase
using Random
using Test

# ── helpers ────────────────────────────────────────────────────────────────────

# Logistic growth: K / (1 + (K/y0 - 1) * exp(-r*t))
# Parameters: p = [r, K];  y0 (initial condition) = 0.01
_logistic(t, p, _cond) = reshape(
    p[2] ./ (1.0 .+ (p[2] / 0.01 - 1.0) .* exp.(-p[1] .* t)),
    :, 1,
)

# ── ConditionSpec ──────────────────────────────────────────────────────────────

@testset "ConditionSpec" begin
    cs = ConditionSpec(["ctrl", "treated"])
    @test length(cs) == 2
    @test cs[1] == "ctrl"
    @test cs[2] == "treated"

    @test length(ConditionSpec()) == 1
    @test ConditionSpec()[1] == "default"
    @test ConditionSpec("mono")[1] == "mono"
end

# ── ParameterPrior ─────────────────────────────────────────────────────────────

@testset "ParameterPrior" begin
    prior = ParameterPrior([0.0, 0.0], [2.0, 10.0]; names=["r", "K"])
    @test length(prior) == 2
    @test prior.names == ["r", "K"]
    @test SmoreBase._lowerBounds(prior) ≈ [0.0, 0.0]
    @test SmoreBase._upperBounds(prior) ≈ [2.0, 10.0]
    @test prior.distributions[1] isa Uniform
    @test prior.distributions[2] isa Uniform

    # Custom distribution
    prior2 = ParameterPrior(
        [truncated(Normal(1.0, 0.5), 0.0, 2.0), Uniform(1.0, 20.0)],
        ["r", "K"],
    )
    @test SmoreBase._lowerBounds(prior2) ≈ [0.0, 1.0]
    @test SmoreBase._upperBounds(prior2) ≈ [2.0, 20.0]

    # Validation
    @test_throws ArgumentError ParameterPrior([0.0], [2.0, 10.0])
    @test_throws ArgumentError ParameterPrior([2.0, 5.0], [1.0, 10.0])  # lower ≥ upper
end

# ── CMData ─────────────────────────────────────────────────────────────────────

@testset "CMData" begin
    t = collect(0.0:1.0:5.0)   # 6 time points

    # 1-D: times only present → shape (6,)
    data_u = CMData(μ = rand(6), σ = 0.1 .* ones(6), times = t)
    @test data_u isa CMData
    @test n_times(data_u) == 6
    @test n_variables(data_u) == 1
    @test n_conditions(data_u) == 1
    @test n_cm_param_sets(data_u) == 1
    @test data_u.condition_labels == ["c1"]
    @test data_u.variable_labels  == ["y1"]

    # ASCII constructor
    data_a = CMData(mean = rand(6), sd = 0.1 .* ones(6), times = t)
    @test data_a isa CMData

    # Duplicate alias → error
    @test_throws ArgumentError CMData(μ = rand(6), mean = rand(6), σ = ones(6), times = t)
    @test_throws ArgumentError CMData(μ = rand(6), σ = ones(6), sd = ones(6), times = t)

    # Shape mismatch between μ and σ → error
    @test_throws ArgumentError CMData(μ = rand(6), σ = ones(7), times = t)

    # 4-D: all four axis kwargs required for a 4-D array
    data_4d = CMData(
        μ = rand(6, 1, 3, 2), σ = 0.1 .* ones(6, 1, 3, 2), times = t,
        variables  = 1,
        conditions = ["ctrl", "low", "high"],
        cm_param_sets = ["θ₁", "θ₂"],
    )
    @test n_times(data_4d) == 6
    @test n_conditions(data_4d) == 3
    @test n_cm_param_sets(data_4d) == 2

    # 2-D [n_times × n_variables]: variables kwarg present
    data_2d = CMData(μ = rand(6, 2), σ = 0.1 .* ones(6, 2), times = t,
                     variables = ["tumor", "immune"])
    @test n_variables(data_2d) == 2
    @test n_conditions(data_2d) == 1
    @test n_cm_param_sets(data_2d) == 1

    # size mismatch: cm_param_sets says n=1 but array dim has size 3 → error
    @test_throws ArgumentError CMData(
        μ = rand(6, 3), σ = ones(6, 3), times = t,
        cm_param_sets = ["only_one"],
    )
end

@testset "CMData shape promotion" begin
    t = collect(0.0:1.0:5.0)   # n_t = 6

    # 1-D (6,): only times present
    d = CMData(μ = rand(6), σ = ones(6), times = t)
    @test n_times(d) == 6 && n_variables(d) == 1 && n_conditions(d) == 1 && n_cm_param_sets(d) == 1

    # 2-D (6, 2): times + variables — auto-matched by distinct sizes
    d = CMData(μ = rand(6, 2), σ = ones(6, 2), times = t, variables = 2)
    @test n_times(d) == 6 && n_variables(d) == 2 && n_conditions(d) == 1 && n_cm_param_sets(d) == 1

    # 2-D (6, 3): times + conditions
    d = CMData(μ = rand(6, 3), σ = ones(6, 3), times = t,
               conditions = ["ctrl", "low", "high"])
    @test n_times(d) == 6 && n_variables(d) == 1 && n_conditions(d) == 3 && n_cm_param_sets(d) == 1

    # 2-D (6, 4): times + cm_param_sets
    d = CMData(μ = rand(6, 4), σ = ones(6, 4), times = t, cm_param_sets = 4)
    @test n_times(d) == 6 && n_variables(d) == 1 && n_conditions(d) == 1 && n_cm_param_sets(d) == 4

    # 3-D (6, 2, 3): times + variables + conditions — auto-matched
    d = CMData(μ = rand(6, 2, 3), σ = ones(6, 2, 3), times = t,
               variables = ["A", "B"], conditions = ["ctrl", "low", "high"])
    @test n_times(d) == 6 && n_variables(d) == 2 && n_conditions(d) == 3 && n_cm_param_sets(d) == 1

    # 3-D (6, 2, 2): repeated sizes → dim_order required
    d = CMData(μ = rand(6, 2, 2), σ = ones(6, 2, 2), times = t,
               conditions = ["ctrl", "trt"], cm_param_sets = 2,
               dim_order = [:times, :conditions, :cm_param_sets])
    @test n_times(d) == 6 && n_conditions(d) == 2 && n_cm_param_sets(d) == 2

    # Non-canonical input order: [conditions × times] → dim_order resolves + permutes
    d = CMData(μ = rand(3, 6), σ = ones(3, 6), times = t,
               conditions = ["ctrl", "low", "high"],
               dim_order = [:conditions, :times])
    @test n_times(d) == 6 && n_conditions(d) == 3

    # Repeated sizes without dim_order → error
    @test_throws ArgumentError CMData(μ = rand(6, 6), σ = ones(6, 6),
                                      times = collect(1.0:6.0), conditions = 6)

    # Wrong length → error
    @test_throws ArgumentError CMData(μ = rand(5), σ = ones(5), times = t)
    # variables kwarg says 2 but array has 3 in that slot → error
    @test_throws ArgumentError CMData(μ = rand(6, 3), σ = ones(6, 3), times = t, variables = 2)
    # wrong number of non-nothing kwargs for array dimensionality → error
    @test_throws ArgumentError CMData(μ = rand(6, 2), σ = ones(6, 2), times = t)

    # times=nothing: time axis absent, first dim is variables
    d = CMData(μ = rand(3), σ = ones(3), variables = 3)
    @test n_times(d) == 1 && n_variables(d) == 3 && n_conditions(d) == 1 && n_cm_param_sets(d) == 1
    @test d.times === nothing

    # times=nothing: 2-D [variables × conditions]
    d = CMData(μ = rand(2, 4), σ = ones(2, 4), variables = 2, conditions = 4)
    @test n_times(d) == 1 && n_variables(d) == 2 && n_conditions(d) == 4

    # times=nothing: 1-D with cm_param_sets only
    d = CMData(μ = rand(5), σ = ones(5), cm_param_sets = 5)
    @test n_times(d) == 1 && n_variables(d) == 1 && n_conditions(d) == 1 && n_cm_param_sets(d) == 5
end

# ── CustomSurrogateModel / _evaluate ──────────────────────────────────────────

@testset "CustomSurrogateModel" begin
    sm = CustomSurrogateModel(fn = _logistic)
    t  = collect(0.0:1.0:5.0)
    p  = [0.5, 5.0]

    A = SmoreBase._evaluate(sm, t, p, "default")
    @test A isa Matrix
    @test size(A) == (6, 1)
    @test all(A .> 0)

    # pre_processor transforms parameters before fn is called
    sm_pre = CustomSurrogateModel(
        fn            = (t, p, c) -> reshape(fill(p[1], length(t)), :, 1),
        pre_processor = (p, c) -> ([p[1] * 2], c),
    )
    A_pre = SmoreBase._evaluate(sm_pre, t, [3.0], "x")
    @test all(A_pre .≈ 6.0)

    # post_processor: multiply by 2
    sm_post = CustomSurrogateModel(
        fn             = (t, p, c) -> ones(length(t), 1),
        post_processor = A -> A .* 2,
    )
    A_post = SmoreBase._evaluate(sm_post, t, p, "x")
    @test all(A_post .≈ 2.0)

    # A numerical-solve surrogate closes over its initial condition (no y0 field).
    y0 = [0.01]
    sm_solve = CustomSurrogateModel(fn = (t, p, _c) -> reshape(y0[1] .+ p[1] .* t, :, 1))
    A_solve  = SmoreBase._evaluate(sm_solve, t, [2.0], "default")
    @test vec(A_solve) ≈ 0.01 .+ 2.0 .* t
end

# OrdinaryDiffEq is loaded in the test target, so the ODE extension is active and the
# "extension not loaded" stub for ODESurrogateModel is unreachable here. Instead exercise
# the generic fallback that errors for any AbstractSurrogateModel without an _evaluate method.
struct _UnimplementedSM <: SmoreBase.AbstractSurrogateModel end

@testset "_evaluate fallback for unimplemented model" begin
    @test_throws ErrorException SmoreBase._evaluate(_UnimplementedSM(), [0.0, 1.0], [0.5], "default")
end

@testset "ODESurrogateModel with extension" begin
    # Logistic growth ODE: du/dt = r*u*(1 - u/K), p = [r, K], y0 = 0.01
    ode_fn = (du, u, p, t) -> (du[1] = p[1] * u[1] * (1 - u[1] / p[2]))
    t = [0.0, 0.5, 1.0, 2.0]
    p = [0.5, 5.0]

    sm = ODESurrogateModel(ode_fn = ode_fn, y0 = [0.01], solver = Tsit5())
    A = SmoreBase._evaluate(sm, t, p, "default")
    @test A isa AbstractMatrix
    @test size(A) == (4, 1)
    @test all(A .> 0)

    # Regression for Issue 1: pre_processor must be applied for ODE models too.
    # Doubling the growth rate r must yield strictly faster growth than the raw fit.
    sm_pre = ODESurrogateModel(
        ode_fn        = ode_fn,
        y0            = [0.01],
        solver        = Tsit5(),
        pre_processor = (p, c) -> ([p[1] * 2, p[2]], c),
    )
    A_pre = SmoreBase._evaluate(sm_pre, t, p, "default")
    @test all(A_pre[2:end] .> A[2:end])  # later times grow faster with doubled rate

    # t0: default is 0.0, so y0 is the state at time 0 regardless of the first requested t.
    sm_t0 = ODESurrogateModel(ode_fn = ode_fn, y0 = [0.01], solver = Tsit5())
    @test sm_t0.t0 == 0.0
    A_from_t1  = SmoreBase._evaluate(sm_t0, [1.0, 2.0], p, "default")
    A_from_0   = SmoreBase._evaluate(sm_t0, [0.0, 1.0, 2.0], p, "default")
    @test A_from_t1 ≈ A_from_0[2:end, :]   # same trajectory, y0 always anchored at t=0

    # Custom t0: shifting t0 shifts which time y0 corresponds to. With a pure exponential
    # decay du/dt = -k*u, the analytic solution is u(t) = y0 * exp(-k*(t - t0)).
    decay_fn = (du, u, p, t) -> (du[1] = -p[1] * u[1])
    sm_shifted = ODESurrogateModel(ode_fn = decay_fn, y0 = [2.0], solver = Tsit5(), t0 = 2.0,
                                    abstol = 1e-10, reltol = 1e-10)
    t_shifted = [2.0, 3.0, 4.0]
    A_shifted = SmoreBase._evaluate(sm_shifted, t_shifted, [0.3], "default")
    @test vec(A_shifted) ≈ 2.0 .* exp.(-0.3 .* (t_shifted .- 2.0)) atol = 1e-6

    # t0/abstol/reltol accept any Real (e.g. Int literals), not just Float64, and store Float64.
    sm_int_kwargs = ODESurrogateModel(ode_fn = ode_fn, y0 = [0.01], solver = Tsit5(),
                                       t0 = 0, abstol = 1, reltol = 1)
    @test sm_int_kwargs.t0 === 0.0
    @test sm_int_kwargs.abstol === 1.0
    @test sm_int_kwargs.reltol === 1.0
end

@testset "ODESurrogateModel: a solve that stops early gives Inf predictions" begin
    # du/dt = p*u^2 with u(0) = 1 blows up at t = 1/p, so the solver stops early for large p.
    blowup = (du, u, p, t) -> (du[1] = p[1] * u[1]^2)
    sm = ODESurrogateModel(ode_fn = blowup, y0 = [1.0], solver = Tsit5())
    t  = [0.5, 1.0, 2.0, 4.0]

    A_ok = SmoreBase._evaluate(sm, t, [0.1], "default")   # blow-up at t = 10, after t[end]
    @test size(A_ok) == (4, 1)
    @test all(isfinite, A_ok)

    A_bad = SmoreBase._evaluate(sm, t, [1.0], "default")  # blow-up at t = 1
    @test size(A_bad) == (4, 1)
    @test all(isinf, A_bad)

    # The loss is Inf rather than a DimensionMismatch, also with dual numbers (as in fitting).
    data  = CMData(μ = vec(A_ok), σ = fill(0.1, 4), times = t)
    obj   = SmoreBase._buildObjective(sm, SmoreBase._sliceCmParamSet(data, 1), ConditionSpec(), GaussianNLL())
    @test isfinite(obj([0.1], nothing))
    @test obj([1.0], nothing) == Inf
    @test ForwardDiff.gradient(p -> obj(p, nothing), [1.0]) isa Vector
end

@testset "ODESurrogateModel: errors in the solve" begin
    t = [0.5, 1.0, 2.0]

    # An ODE function evaluated outside its domain throws a DomainError; that gives Inf
    # predictions, as a failed solve does, including with dual numbers.
    domain_fn = (du, u, p, t) -> (du[1] = -log(p[1]) * u[1])
    sm_domain = ODESurrogateModel(ode_fn = domain_fn, y0 = [1.0], solver = Tsit5())
    @test all(isfinite, SmoreBase._evaluate(sm_domain, t, [2.0], "default"))
    A_domain = SmoreBase._evaluate(sm_domain, t, [-1.0], "default")
    @test size(A_domain) == (3, 1)
    @test all(isinf, A_domain)
    data = CMData(μ = ones(3), σ = fill(0.1, 3), times = t)
    obj  = SmoreBase._buildObjective(sm_domain, SmoreBase._sliceCmParamSet(data, 1), ConditionSpec(), GaussianNLL())
    @test obj([-1.0], nothing) == Inf
    @test ForwardDiff.gradient(p -> obj(p, nothing), [-1.0]) isa Vector

    # Any other error in the ODE function is a bug and reaches the caller.
    buggy_fn = (du, u, p, t) -> error("bug in the ODE function")
    sm_buggy = ODESurrogateModel(ode_fn = buggy_fn, y0 = [1.0], solver = Tsit5())
    @test_throws ErrorException SmoreBase._evaluate(sm_buggy, t, [1.0], "default")

    # A requested time before t0 would be dropped by the solver, so it is an error.
    decay_fn = (du, u, p, t) -> (du[1] = -p[1] * u[1])
    sm_t0 = ODESurrogateModel(ode_fn = decay_fn, y0 = [1.0], solver = Tsit5(), t0 = 1.0)
    @test_throws ArgumentError SmoreBase._evaluate(sm_t0, [0.5, 1.0, 2.0], [0.3], "default")
    @test all(isfinite, SmoreBase._evaluate(sm_t0, [1.0, 2.0], [0.3], "default"))
end

# ── Loss functions ─────────────────────────────────────────────────────────────

@testset "GaussianNLL" begin
    t    = collect(0.0:1.0:5.0)
    μ_true = _logistic(t, [0.5, 5.0], nothing)  # [6 × 1] matrix (SM output format)
    data = CMData(μ = vec(μ_true), σ = 0.1 .* ones(6), times = t)
    slice = SmoreBase._sliceCmParamSet(data, 1)

    # Exact prediction → loss = 0.5 * sum(log(2π σ²))
    L_exact = SmoreBase._computeLoss(GaussianNLL(), μ_true, slice, 1)
    @test L_exact isa Float64
    @test L_exact ≈ 0.5 * sum(log.(2π .* (0.1)^2 .* ones(6, 1)))

    # Perturbed prediction → higher loss
    L_perturbed = SmoreBase._computeLoss(GaussianNLL(), μ_true .+ 1.0, slice, 1)
    @test L_perturbed > L_exact

    # Same value as the broadcast formula, on a multi-variable, multi-condition slice
    Random.seed!(3)
    μ3 = rand(4, 2, 3, 2); σ3 = 0.1 .+ rand(4, 2, 3, 2)
    data3 = CMData(μ = μ3, σ = σ3, times = [1.0, 2.0, 3.0, 4.0], variables = 2, conditions = 3,
                   cm_param_sets = 2, dim_order = [:times, :variables, :conditions, :cm_param_sets])
    slice3 = SmoreBase._sliceCmParamSet(data3, 2)
    A3 = rand(4, 2)
    for ki in 1:3
        μk, σk = μ3[:, :, ki, 2], σ3[:, :, ki, 2]
        @test SmoreBase._computeLoss(GaussianNLL(), A3, slice3, ki) ≈
              0.5 * sum((A3 .- μk) .^ 2 ./ σk .^ 2) + 0.5 * sum(log.(2π .* σk .^ 2))
    end

    # Type-stable on a CMDataSlice, and ForwardDiff Duals pass through (gradient (A - μ) / σ²)
    @test (@inferred SmoreBase._computeLoss(GaussianNLL(), A3, slice3, 1)) isa Float64
    g = ForwardDiff.gradient(a -> SmoreBase._computeLoss(GaussianNLL(), reshape(a, 4, 2), slice3, 1), vec(A3))
    @test g ≈ vec((A3 .- μ3[:, :, 1, 2]) ./ σ3[:, :, 1, 2] .^ 2)

    # Allocation-free once compiled; measured inside a function so only the call itself counts
    lossBytes(A, s, ki) = (SmoreBase._computeLoss(GaussianNLL(), A, s, ki);
                           @allocated SmoreBase._computeLoss(GaussianNLL(), A, s, ki))
    @test lossBytes(μ_true, slice, 1) == 0
    @test lossBytes(A3, slice3, 3) == 0

    # A prediction whose shape differs from the data's is an error
    @test_throws DimensionMismatch SmoreBase._computeLoss(GaussianNLL(), A3[:, 1:1], slice3, 1)
    @test_throws BoundsError SmoreBase._computeLoss(GaussianNLL(), A3, slice3, 4)
end

@testset "CMDataSlice" begin
    data  = CMData(μ = rand(3, 4), σ = ones(3, 4), times = [1.0, 2.0, 3.0], cm_param_sets = 4)
    slice = SmoreBase._sliceCmParamSet(data, 2)
    # Concrete field types: the array types are type parameters
    @test isconcretetype(typeof(slice))
    @test slice isa CMDataSlice{Float64}
    @test slice.μ isa SubArray{Float64,3}
    @test slice.Σ === nothing

    # Positional constructor infers the parameters; CMDataSlice{T} converts element types
    s2 = CMDataSlice(slice.μ, slice.σ, nothing, slice.times, nothing, nothing, "x")
    @test typeof(s2) == typeof(slice)
    s3 = CMDataSlice{Float64}(ones(Int, 3, 1, 1), ones(Int, 3, 1, 1), nothing, [1.0, 2.0, 3.0],
                              nothing, nothing, nothing)
    @test s3 isa CMDataSlice{Float64}
    @test eltype(s3.μ) == Float64
end

@testset "CustomLoss" begin
    t    = collect(0.0:1.0:5.0)
    data = CMData(μ = rand(6), σ = ones(6), times = t)
    slice = SmoreBase._sliceCmParamSet(data, 1)
    custom = CustomLoss((A, d, ki) -> 42.0)
    @test SmoreBase._computeLoss(custom, zeros(6, 1), slice, 1) == 42.0
end

# ── SMFitProblem ──────────────────────────────────────────────────────────────

@testset "SMFitProblem" begin
    sm    = CustomSurrogateModel(fn = _logistic)
    t     = collect(0.0:1.0:5.0)
    data  = CMData(μ = rand(6), σ = 0.1 .* ones(6), times = t)
    prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])

    # Default loss is GaussianNLL
    prob = SMFitProblem(sm, data, prior)
    @test prob.sm   === sm
    @test prob.data === data
    @test prob.prior === prior
    @test prob.loss isa GaussianNLL

    # Custom loss stored correctly
    custom = CustomLoss((A, d, ki) -> 0.0)
    prob2  = SMFitProblem(sm, data, prior; loss = custom)
    @test prob2.loss === custom

    # _conditions derives ConditionSpec from CMData
    cs = SmoreBase._conditions(data)
    @test cs isa ConditionSpec
    @test length(cs) == 1
    @test cs[1] == "c1"

    # multi-condition data (dim_order needed because variables=1 and cm_param_sets=1 have same size)
    data3 = CMData(μ = rand(6, 1, 3, 1), σ = 0.1 .* ones(6, 1, 3, 1), times = t,
                   variables = 1, conditions = ["ctrl", "low", "high"], cm_param_sets = 1,
                   dim_order = [:times, :variables, :conditions, :cm_param_sets])
    cs3 = SmoreBase._conditions(data3)
    @test length(cs3) == 3
    @test cs3[2] == "low"
end

# ── fitSurrogate ───────────────────────────────────────────────────────────────

@testset "fitSurrogate" begin
    t = collect(0.0:0.5:5.0)   # 11 time points
    p_true = [0.6, 4.0]
    μ_true = _logistic(t, p_true, nothing)
    data   = CMData(μ = vec(μ_true), σ = 0.05 .* ones(length(μ_true)), times = t)

    sm    = CustomSurrogateModel(fn = _logistic)
    prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob  = SMFitProblem(sm, data, prior)
    P0    = [0.5 5.0]

    result = fitSurrogate(prob, P0)

    @test result isa SMFitResult
    @test size(result.parameters) == (1, 2)
    @test all(result.parameters .>= SmoreBase._lowerBounds(result.prior)')
    @test all(result.parameters .<= SmoreBase._upperBounds(result.prior)')
    @test result.prior.names == ["r", "K"]

    # Fitted parameters should be close to true values
    @test result.parameters[1, 1] ≈ p_true[1] atol = 0.05
    @test result.parameters[1, 2] ≈ p_true[2] atol = 0.1

    # callable executor (map) should give identical result
    result_exec = fitSurrogate(prob, P0; executor = map)
    @test result_exec.parameters ≈ result.parameters atol = 1e-4

    # symbol :serial should give identical result
    result_serial = fitSurrogate(prob, P0; executor = :serial)
    @test result_serial.parameters ≈ result.parameters atol = 1e-4

    # Dimension validation
    @test_throws ArgumentError fitSurrogate(prob, [0.5 5.0 1.0])

    # Vector P0 broadcasts to every cm_param_set's row — matches the equivalent matrix call.
    data_multi = CMData(μ = repeat(vec(μ_true), 1, 3), σ = 0.05 .* ones(length(μ_true), 3), times = t,
                          cm_param_sets = 3)
    prob_multi = SMFitProblem(sm, data_multi, prior)
    result_vec  = fitSurrogate(prob_multi, [0.5, 5.0])
    result_mat  = fitSurrogate(prob_multi, repeat([0.5 5.0], 3, 1))
    @test result_vec.parameters ≈ result_mat.parameters
    @test size(result_vec.parameters) == (3, 2)

    # No-P0 form defaults to the median of each parameter's prior.
    P0_median = median.(prior.distributions)
    result_default  = fitSurrogate(prob)
    result_explicit = fitSurrogate(prob, P0_median)
    @test result_default.initial_parameters ≈ reshape(P0_median, 1, :)
    @test result_default.parameters ≈ result_explicit.parameters atol = 1e-4
end

# ── Profile likelihood ────────────────────────────────────────────────────────

@testset "ProfileLikelihood" begin
    # t range extends to 50 so the curve saturates at K — both r and K are well-identified
    t = collect(0.0:5.0:50.0)
    p_true = [0.6, 4.0]
    μ_true = _logistic(t, p_true, nothing)
    data   = CMData(μ = vec(μ_true), σ = 0.05 .* ones(length(μ_true)), times = t)

    sm     = CustomSurrogateModel(fn = _logistic)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(sm, data, prior)
    P0     = [0.5 5.0]
    result = fitSurrogate(prob, P0)

    method = ProfileLikelihood(n_points = 20, confidence_level = 0.95)
    uq     = quantifyUncertainty(method, prob, result, 1)

    @test uq isa ProfileLikelihoodResult
    @test length(uq.profiles) == 2
    # The settings that produced the profiles are recorded
    @test uq.method === method
    # The result carries the fit of its own CM parameter set
    @test uq.cm_param_set_index == 1
    @test uq.parameters == result.parameters[1, :]
    @test uq.initial_parameters == result.initial_parameters[1, :]
    @test uq.log_likelihood == -result.errors[1]
    @test uq.converged == result.converged[1]
    @test uq.prior === prior
    @test all(pc -> pc.reference_ll == uq.log_likelihood, uq.profiles)
    @test_throws ArgumentError quantifyUncertainty(method, prob, result, 2)
    @test_throws ArgumentError quantifyUncertainty(method, prob, 0)
    @test occursin("CM parameter set 1", sprint(show, uq))

    for pc in uq.profiles
        # MLE value is always a grid point; its profile LL should match reference_ll to optimizer tolerance
        mle_val    = result.parameters[1, pc.parameter_index]
        mle_idx    = findfirst(≈(mle_val; atol = 1e-10), pc.profile_values)
        @test mle_idx !== nothing
        @test pc.reference_ll - pc.log_likelihoods[mle_idx] < 1e-4

        # Profile LL at any grid point cannot exceed the MLE LL
        @test maximum(pc.log_likelihoods) <= pc.reference_ll + 1e-6

        # Well-identified parameters must have finite CI bounds that bracket the MLE
        fitted_val = result.parameters[1, pc.parameter_index]
        @test pc.ci_lower !== nothing
        @test pc.ci_upper !== nothing
        @test pc.ci_lower < fitted_val < pc.ci_upper
    end

    # CustomLoss path: profile LL at MLE grid point still matches reference_ll
    @testset "CustomLoss consistency" begin
        custom_loss = CustomLoss((A, d, ki) -> SmoreBase._computeLoss(GaussianNLL(), A, d, ki))
        prob_c  = SMFitProblem(sm, data, prior; loss = custom_loss)
        result_c = fitSurrogate(prob_c, P0)
        uq_c     = quantifyUncertainty(ProfileLikelihood(n_points = 20), prob_c, result_c, 1)
        for pc in uq_c.profiles
            mle_val = result_c.parameters[1, pc.parameter_index]
            mle_idx = findfirst(≈(mle_val; atol = 1e-10), pc.profile_values)
            @test mle_idx !== nothing
            @test pc.reference_ll - pc.log_likelihoods[mle_idx] < 1e-4
        end
    end

    # Unbounded prior → warning + ArgumentError
    prior_unbounded = ParameterPrior(
        [truncated(Normal(0.6, 1.0), 0.0, Inf), Uniform(0.5, 10.0)],
        ["r", "K"],
    )
    prob_ub   = SMFitProblem(sm, data, prior_unbounded)
    result_ub = fitSurrogate(prob_ub, P0)
    @test_warn r"unbounded" @test_throws ArgumentError quantifyUncertainty(ProfileLikelihood(n_points = 5), prob_ub, result_ub, 1)

    # Single-parameter SM: covers the isempty(free_idx) branch in _profileLL,
    # where fixing the only parameter leaves nothing to re-optimize.
    @testset "single SM parameter" begin
        _exp_decay = (t, p, _) -> reshape(exp.(-p[1] .* t), :, 1)
        t1      = collect(0.0:1.0:10.0)
        p1_true = [0.5]
        μ1      = _exp_decay(t1, p1_true, nothing)
        data1   = CMData(μ = vec(μ1), σ = 0.01 .* ones(length(t1)), times = t1)
        sm1     = CustomSurrogateModel(fn = _exp_decay)
        prior1  = ParameterPrior([0.01], [2.0]; names = ["r"])
        prob1   = SMFitProblem(sm1, data1, prior1)
        result1 = fitSurrogate(prob1, reshape([0.4], 1, 1))

        uq1 = quantifyUncertainty(ProfileLikelihood(n_points = 10), prob1, result1, 1)
        @test uq1 isa ProfileLikelihoodResult
        @test length(uq1.profiles) == 1
        pc1 = uq1.profiles[1]
        @test pc1.ci_lower !== nothing
        @test pc1.ci_upper !== nothing
        @test pc1.ci_lower < result1.parameters[1, 1] < pc1.ci_upper
    end
end

@testset "quantifyUncertainty batched over cm_param_sets" begin
    # 3 cm_param_sets: same shape/true params at every cm_param_set, different SM fits per column.
    t = collect(0.0:5.0:50.0)
    p_true = [0.6, 4.0]
    μ_true = vec(_logistic(t, p_true, nothing))
    n_ps   = 3
    data   = CMData(μ = repeat(μ_true, 1, n_ps), σ = 0.05 .* ones(length(μ_true), n_ps), times = t,
                     cm_param_sets = n_ps)

    sm     = CustomSurrogateModel(fn = _logistic)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(sm, data, prior)
    result = fitSurrogate(prob, [0.5, 5.0])   # vector P0, broadcasts to all 3 cm_param_sets
    method = ProfileLikelihood(n_points = 15, confidence_level = 0.95)

    # No index -> Vector, one per cm_param_set, in order.
    uq_all = quantifyUncertainty(method, prob, result)
    @test uq_all isa Vector{ProfileLikelihoodResult{Float64}}
    @test uq_all isa ProfileLikelihoodCollection
    @test length(uq_all) == n_ps
    @test all(u -> u.method === method, uq_all)
    @test cmParamSetIndices(uq_all) == 1:n_ps
    @test fittedParameters(uq_all) == result.parameters
    @test cmParamSetIndices(uq_all[[3, 1]]) == [3, 1]
    @test cmParamSetIndices(view(uq_all, 2:3)) == [2, 3]   # any AbstractVector of results

    # Explicit single index -> bare ProfileLikelihoodResult, matching the corresponding entry above.
    uq_2 = quantifyUncertainty(method, prob, result, 2)
    @test uq_2 isa ProfileLikelihoodResult
    @test uq_2.profiles[1].profile_values == uq_all[2].profiles[1].profile_values
    @test uq_2.profiles[1].log_likelihoods == uq_all[2].profiles[1].log_likelihoods

    # Explicit subset/order -> Vector, respecting the requested order.
    uq_subset = quantifyUncertainty(method, prob, result, [3, 1])
    @test uq_subset isa ProfileLikelihoodCollection
    @test length(uq_subset) == 2
    @test cmParamSetIndices(uq_subset) == [3, 1]
    @test uq_subset[1].profiles[1].profile_values == uq_all[3].profiles[1].profile_values
    @test uq_subset[2].profiles[1].profile_values == uq_all[1].profiles[1].profile_values

    # Custom callable executor gives the same result as the default :serial path.
    uq_all_map = quantifyUncertainty(method, prob, result; executor = map)
    for i in 1:n_ps
        @test uq_all_map[i].profiles[1].log_likelihoods == uq_all[i].profiles[1].log_likelihoods
    end
end

@testset "quantifyUncertainty without fitResult" begin
    t = collect(0.0:5.0:50.0)
    p_true = [0.6, 4.0]
    μ_true = vec(_logistic(t, p_true, nothing))
    n_ps   = 3
    data   = CMData(μ = repeat(μ_true, 1, n_ps), σ = 0.05 .* ones(length(μ_true), n_ps), times = t,
                     cm_param_sets = n_ps)

    sm     = CustomSurrogateModel(fn = _logistic)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(sm, data, prior)
    method = ProfileLikelihood(n_points = 15, confidence_level = 0.95)

    fitResult = fitSurrogate(prob)   # default P0 = median.(prior.distributions)

    # No index -> equivalent to fitting internally, then calling the fitResult-taking method.
    uq_all      = quantifyUncertainty(method, prob)
    uq_all_ref  = quantifyUncertainty(method, prob, fitResult)
    @test uq_all isa ProfileLikelihoodCollection
    @test length(uq_all) == n_ps
    for i in 1:n_ps
        @test uq_all[i].profiles[1].profile_values ≈ uq_all_ref[i].profiles[1].profile_values
        @test uq_all[i].profiles[1].log_likelihoods ≈ uq_all_ref[i].profiles[1].log_likelihoods
    end
    @test fittedParameters(uq_all) ≈ fitResult.parameters
    @test [u.log_likelihood for u in uq_all] ≈ -fitResult.errors

    # Explicit single index -> bare ProfileLikelihoodResult, matching the no-fitResult all-cm_param_sets call.
    uq_2 = quantifyUncertainty(method, prob, 2)
    @test uq_2 isa ProfileLikelihoodResult
    @test uq_2.profiles[1].profile_values ≈ uq_all[2].profiles[1].profile_values
    @test uq_2.cm_param_set_index == 2
    @test uq_2.parameters ≈ fitResult.parameters[2, :]
    @test uq_2.initial_parameters == fitResult.initial_parameters[2, :]

    # Explicit subset/order -> Vector, respecting the requested order.
    uq_subset = quantifyUncertainty(method, prob, [3, 1])
    @test cmParamSetIndices(uq_subset) == [3, 1]
    @test length(uq_subset) == 2
    @test uq_subset[1].profiles[1].profile_values ≈ uq_all[3].profiles[1].profile_values
    @test uq_subset[2].profiles[1].profile_values ≈ uq_all[1].profiles[1].profile_values
end

@testset "ProfileLikelihood on data with no time axis" begin
    # Endpoint data: two variables, one value each, no times.
    _endpoint = (t, p, _cond) -> reshape([p[1], p[1] * p[2]], 1, 2)
    data  = CMData(μ = [0.6, 2.4], σ = [0.05, 0.05], variables = ["a", "b"])
    @test data.times === nothing
    prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob  = SMFitProblem(CustomSurrogateModel(fn = _endpoint), data, prior)

    uq = quantifyUncertainty(ProfileLikelihood(n_points = 11), prob, 1)
    @test uq isa ProfileLikelihoodResult
    @test uq.times === nothing
    @test length(uq.profiles) == 2

    samples = sampleSMPredictions(prob, uq; nSamples = 5)
    @test size(samples.predictions) == (1, 2, 5)
    @test samples.times === nothing
end

@testset "ProfileLikelihood rejects invalid settings" begin
    @test_throws ArgumentError ProfileLikelihood(n_points = 1)
    @test_throws ArgumentError ProfileLikelihood(confidence_level = 0.0)
    @test_throws ArgumentError ProfileLikelihood(confidence_level = 1.0)
    @test_throws ArgumentError ProfileLikelihood(confidence_level = 1.5)
    @test ProfileLikelihood(n_points = 2).n_points == 2

    t     = collect(0.0:5.0:50.0)
    data  = CMData(μ = vec(_logistic(t, [0.6, 4.0], nothing)), σ = 0.05 .* ones(length(t)), times = t)
    prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob  = SMFitProblem(CustomSurrogateModel(fn = _logistic), data, prior)
    fit   = fitSurrogate(prob, [0.5 5.0])

    # A fitted value strictly inside its range needs at least 3 points.
    @test_throws ArgumentError quantifyUncertainty(ProfileLikelihood(n_points = 2), prob, fit, 1)

    # The profile range must contain the fitted values (K ≈ 4 lies above 3).
    narrow = ParameterPrior([0.01, 0.5], [2.0, 3.0]; names = ["r", "K"])
    @test_throws ArgumentError quantifyUncertainty(ProfileLikelihood(n_points = 11, bounds = narrow), prob, fit, 1)
end

# ── sampleSMPredictions ───────────────────────────────────────────────────────

@testset "sampleSMPredictions" begin
    t = collect(0.0:0.5:5.0)
    p_true = [0.6, 4.0]
    μ_true = _logistic(t, p_true, nothing)
    data   = CMData(μ = vec(μ_true), σ = 0.05 .* ones(length(μ_true)), times = t)

    sm     = CustomSurrogateModel(fn = _logistic)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(sm, data, prior)
    P0     = [0.5 5.0]
    result = fitSurrogate(prob, P0)
    uq     = quantifyUncertainty(ProfileLikelihood(n_points = 20), prob, result, 1)

    samples = sampleSMPredictions(prob, uq; nSamples = 50)

    @test samples isa SampledPredictions
    @test size(samples.parameters)  == (2, 50)
    @test size(samples.predictions) == (length(t), 1, 50)
    @test samples.times == t

    # Parameters are drawn from the profile grid, so they lie within the prior bounds
    lb = SmoreBase._lowerBounds(result.prior)
    ub = SmoreBase._upperBounds(result.prior)
    for i in 1:2
        @test all(lb[i] .<= samples.parameters[i, :] .<= ub[i])
    end
end

@testset "ciBox" begin
    t      = collect(0.0:5.0:50.0)
    data   = CMData(μ = vec(_logistic(t, [0.6, 4.0], nothing)), σ = fill(0.05, length(t)), times = t)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(CustomSurrogateModel(fn = _logistic), data, prior)
    uq     = quantifyUncertainty(ProfileLikelihood(n_points = 20), prob, fitSurrogate(prob, [0.5 5.0]), 1)

    lower, upper = ciBox(uq)
    @test lower isa Vector{Float64} && upper isa Vector{Float64}
    @test length(lower) == length(upper) == 2
    for (i, pc) in enumerate(uq.profiles)
        # A bounded side is the CI end; an open side is the end of the profiled range.
        @test lower[i] == something(pc.ci_lower, first(pc.profile_values))
        @test upper[i] == something(pc.ci_upper, last(pc.profile_values))
        @test first(pc.profile_values) <= lower[i] <= upper[i] <= last(pc.profile_values)
    end
end

# ── UQ extension seam ────────────────────────────────────────────────────────────
# A custom UQ result type only needs a `sampleSMParameters` method (and a `times`
# field, or a `_predictionTimes` override) to flow through `sampleSMPredictions`.
struct _ToyUQResult <: SMUQResult
    n_params::Int
    times::Vector{Float64}
end

function SmoreBase.sampleSMParameters(
    r::_ToyUQResult;
    nSamples::Int = 100,
    rng           = Random.default_rng(),
)
    return rand(rng, r.n_params, nSamples)
end

@testset "UQ extension seam — custom SMUQResult" begin
    t     = collect(0.0:0.5:5.0)
    sm    = CustomSurrogateModel(fn = _logistic)
    prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    data  = CMData(μ = vec(_logistic(t, [0.6, 4.0], nothing)), σ = 0.05 .* ones(length(t)), times = t)
    prob  = SMFitProblem(sm, data, prior)

    toy = _ToyUQResult(2, t)

    # The public hook is callable directly...
    P = sampleSMParameters(toy; nSamples = 7)
    @test size(P) == (2, 7)

    # ...and the custom result flows through sampleSMPredictions unchanged.
    samples = sampleSMPredictions(prob, toy; nSamples = 15)
    @test samples isa SampledPredictions
    @test size(samples.parameters)  == (2, 15)
    @test size(samples.predictions) == (length(t), 1, 15)
    @test samples.times == t
end

@testset "flat profile == uniform box sampling" begin
    lb_i, ub_i = 0.5, 1.5

    # The inverse-CDF draw on a flat 2-point profile is exactly the affine uniform map.
    # This is the identity that justifies `sampleSMParametersInBounds`' closed form.
    us = [0.0, 0.1, 0.37, 0.5, 0.999]
    @test SmoreBase._applyProfileInverseCDF([lb_i, ub_i], [0.0, 0.0], us) ≈ lb_i .+ us .* (ub_i - lb_i)

    # The public box sampler applies that affine map over the shared Sobol points.
    lb, ub = [0.5, 2.0], [1.5, 8.0]
    U   = SmoreBase._sobolUnit(length(lb), 30, MersenneTwister(1))
    pub = sampleSMParametersInBounds(lb, ub; nSamples = 30, rng = MersenneTwister(1))
    @test pub == lb .+ U .* (ub .- lb)
    @test size(pub) == (2, 30)
    @test all(lb[1] .<= pub[1, :] .<= ub[1]) && all(lb[2] .<= pub[2, :] .<= ub[2])

    # Equivalence to the general profile sampler: a flat profile through `_sampleFromProfiles`
    # must reproduce the closed-form box draw bit-for-bit.
    flat = [ProfileCurve{Float64}(i, "p$i", Float64[lb[i], ub[i]], Float64[0.0, 0.0],
                                  zeros(2, length(lb)), lb[i], ub[i], 0.0, 0.0)
            for i in eachindex(lb)]
    @test SmoreBase._sampleFromProfiles(flat, 30, MersenneTwister(1)) == pub

    # Input validation, mirroring sampleSMPredictions / ParameterPrior.
    @test_throws ArgumentError sampleSMParametersInBounds(lb, ub; nSamples = 0)
    @test_throws ArgumentError sampleSMParametersInBounds([0.0, 1.0], [1.0])   # length mismatch
    @test_throws ArgumentError sampleSMParametersInBounds([1.0], [0.0])        # lb > ub (crossed box)
end

# ── Plotting recipes ───────────────────────────────────────────────────────────

@testset "Plots — SMFitResult" begin
    t      = collect(0.0:0.5:5.0)
    p_true = [0.6, 4.0]
    μ_true = _logistic(t, p_true, nothing)
    data   = CMData(μ = vec(μ_true), σ = 0.05 .* ones(length(μ_true)), times = t)
    sm     = CustomSurrogateModel(fn = _logistic)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(sm, data, prior)
    result = fitSurrogate(prob, [0.5 5.0])

    # SMFitResult: one subplot per parameter × one series per convergence state
    rds = RecipesBase.apply_recipe(Dict{Symbol,Any}(), result)
    @test !isempty(rds)
    # 1 cm_param_set all converged → 2 parameters × 1 converged series = 2 RecipeData
    @test length(rds) == 2

    # SMFitPlot: one series per output variable (fit line + data scatter = 2 series for 1 variable)
    rds2 = RecipesBase.apply_recipe(Dict{Symbol,Any}(), SMFitPlot(sm, data, result))
    @test !isempty(rds2)
    @test length(rds2) == 2   # 1 variable × (fit + data) = 2 series
end

@testset "Plots — ProfileLikelihoodResult / ProfileCurve" begin
    t      = collect(0.0:5.0:50.0)
    p_true = [0.6, 4.0]
    μ_true = _logistic(t, p_true, nothing)
    data   = CMData(μ = vec(μ_true), σ = 0.05 .* ones(length(μ_true)), times = t)
    sm     = CustomSurrogateModel(fn = _logistic)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(sm, data, prior)
    result = fitSurrogate(prob, [0.5 5.0])
    uq     = quantifyUncertainty(ProfileLikelihood(n_points = 20), prob, result, 1)

    # ProfileLikelihoodResult: delegates to ProfileCurve recipe → 2 RecipeData (one per parameter)
    rds = RecipesBase.apply_recipe(Dict{Symbol,Any}(), uq)
    @test length(rds) == 2

    # ProfileCurve with both CI bounds: profile + hline + 2 vlines (MLE + lower + upper) = 5 series
    pc  = uq.profiles[1]
    rds_pc = RecipesBase.apply_recipe(Dict{Symbol,Any}(), pc)
    # At minimum: profile LL + threshold hline + MLE vline = 3; CI adds 1–2 more
    @test length(rds_pc) >= 3
    # Both CI bounds present → 5 series total
    if !isnothing(pc.ci_lower) && !isnothing(pc.ci_upper)
        @test length(rds_pc) == 5
    end
end

@testset "Plots — SampledPredictions" begin
    t      = collect(0.0:0.5:5.0)
    p_true = [0.6, 4.0]
    μ_true = _logistic(t, p_true, nothing)
    data   = CMData(μ = vec(μ_true), σ = 0.05 .* ones(length(μ_true)), times = t)
    sm     = CustomSurrogateModel(fn = _logistic)
    prior  = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    prob   = SMFitProblem(sm, data, prior)
    result = fitSurrogate(prob, [0.5 5.0])
    uq     = quantifyUncertainty(ProfileLikelihood(n_points = 20), prob, result, 1)
    samples = sampleSMPredictions(prob, uq; nSamples = 30)

    # 1 output variable → 1 ribbon series
    rds = RecipesBase.apply_recipe(Dict{Symbol,Any}(), samples)
    @test length(rds) == 1

    # Missing times → error
    sp_notimes = SampledPredictions(samples.parameters, samples.predictions, nothing)
    @test_throws ErrorException RecipesBase.apply_recipe(Dict{Symbol,Any}(), sp_notimes)
end

# The recipes set attributes with `-->`, so a value passed to `plot` (here: put in the
# attribute dictionary handed to `apply_recipe`) replaces the recipe's. Each test set checks the
# defaults first, then that the caller's title, label, line width, color and fill opacity win.
@testset "Plots — attributes passed to plot take precedence" begin
    t     = collect(0.0:5.0:50.0)
    sm    = CustomSurrogateModel(fn = _logistic)
    prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
    data  = CMData(μ = vec(_logistic(t, [0.6, 4.0], nothing)), σ = fill(0.05, length(t)), times = t)
    fit1  = SMFitResult([0.6 4.0], [1.0], [0.5 5.0], prior, BitVector([true]), Any[])
    fit3  = SMFitResult([0.5 3.9; 0.6 4.0; 0.7 4.1], [1.0, 1.0, 1.0], repeat([0.5 5.0], 3),
                        prior, BitVector([true, false, true]), Any[])
    pv       = collect(range(0.4, 0.8; length = 9))
    curve(i, name, lo, hi) =
        ProfileCurve(i, name, pv, -(pv .- 0.6) .^ 2, zeros(9, 2), lo, hi, -0.02, 0.0)
    pc_both  = curve(1, "r", 0.45, 0.75)       # 5 series
    pc_upper = curve(2, "K", nothing, 0.75)    # 4 series: the lower CI side is open
    uq       = ProfileLikelihoodResult(1, [0.6, 4.0], [0.5, 5.0], 0.0, true, prior, [pc_both, pc_upper], t, ProfileLikelihood())
    samples  = SampledPredictions(rand(MersenneTwister(2), 2, 20),
                                  rand(MersenneTwister(1), length(t), 2, 20), t)

    apply(obj; kw...) = RecipesBase.apply_recipe(Dict{Symbol,Any}(kw), obj)
    attrs(obj; kw...) = [rd.plotattributes for rd in apply(obj; kw...)]
    # A ProfileLikelihoodResult hands each panel to the ProfileCurve recipe.
    nested(obj; kw...) = [rd2.plotattributes for rd in apply(obj; kw...)
                          for rd2 in RecipesBase.apply_recipe(rd.plotattributes, rd.args...)]

    user = (title = "T", linewidth = 5, seriescolor = :purple, fillalpha = 0.05)

    @testset "SMFitPlot" begin
        fp = SMFitPlot(sm, data, fit1)
        d  = attrs(fp)
        @test [a[:label] for a in d] == ["SM fit", "CM data"]
        @test [a[:seriestype] for a in d] == [:path, :scatter]
        @test d[1][:linewidth] == 2
        @test all(a[:title] == data.variable_labels[1] for a in d)
        @test all(a[:layout] == (1, 1) for a in d)
        @test d[2][:yerror] == data.σ[:, 1, 1, 1]

        lbl = ["model" "simulation"]
        u   = attrs(fp; user..., label = lbl, layout = (2, 1), seriestype = :path)
        @test all(a[:title] == "T" && a[:linewidth] == 5 for a in u)
        @test all(a[:seriescolor] == :purple && a[:fillalpha] == 0.05 for a in u)
        @test all(a[:label] == lbl && a[:layout] == (2, 1) && a[:seriestype] == :path for a in u)
        @test u[2][:yerror] == data.σ[:, 1, 1, 1]    # the error bars are data
    end

    @testset "SMFitResult" begin
        d = attrs(fit3)
        # per panel: converged, then not converged
        @test [a[:subplot] for a in d] == [1, 1, 2, 2]
        @test [a[:label] for a in d] == ["Converged", "Not converged", "", ""]
        @test [a[:seriescolor] for a in d] == ["#0072B2", "#D55E00", "#0072B2", "#D55E00"]
        @test all(a[:markerstrokecolor] == :auto for a in d)
        @test [a[:title] for a in d] == ["r", "r", "K", "K"]
        @test all(a[:seriestype] == :scatter && a[:layout] == (1, 2) for a in d)

        u = attrs(fit3; user..., label = ["a" "b"], markerstrokecolor = :black)
        @test all(a[:title] == "T" && a[:linewidth] == 5 for a in u)
        @test all(a[:seriescolor] == :purple && a[:fillalpha] == 0.05 for a in u)
        @test all(a[:markerstrokecolor] == :black for a in u)
        # a two-entry label reaches panel 1; panel 2 stays out of the legend
        @test [a[:label] for a in u] == [["a" "b"], ["a" "b"], "", ""]
        lbl4 = ["a" "b" "c" "d"]
        @test all(a[:label] == lbl4 for a in attrs(fit3; label = lbl4))
        @test [a[:label] for a in attrs(fit3; label = "x")] == ["x", "x", "", ""]
    end

    @testset "ProfileCurve and ProfileLikelihoodResult" begin
        d = attrs(pc_both)
        @test [a[:label] for a in d] == ["Profile LL", "CI threshold", "MLE", "CI", ""]
        @test [a[:seriestype] for a in d] == [:path, :hline, :vline, :vline, :vline]
        @test [get(a, :seriescolor, nothing) for a in d] == [nothing, :gray, :black, :red, :red]
        @test [get(a, :linestyle, nothing) for a in d] == [nothing, :dash, :solid, :dot, :dot]
        @test [a[:linewidth] for a in d] == [2, 1.5, 1.5, 1.5, 1.5]
        @test all(a[:title] == "r" && a[:xlabel] == "r" for a in d)
        @test [a[:label] for a in attrs(pc_upper)] == ["Profile LL", "CI threshold", "MLE", ""]

        lbl4 = ["a" "b" "c" "d"]
        u = attrs(pc_both; user..., label = lbl4, seriestype = :scatter, linestyle = :dashdot)
        @test all(a[:title] == "T" && a[:linewidth] == 5 for a in u)
        @test all(a[:seriescolor] == :purple && a[:fillalpha] == 0.05 for a in u)
        @test all(a[:linestyle] == :dashdot for a in u)
        # the vertical and horizontal lines keep their series type: their data are one value
        @test [a[:seriestype] for a in u] == [:scatter, :hline, :vline, :vline, :vline]
        # the upper CI end takes the caller's label only when the matrix has an entry for it
        @test [a[:label] for a in u] == [lbl4, lbl4, lbl4, lbl4, ""]
        lbl5 = ["a" "b" "c" "d" "e"]
        @test all(a[:label] == lbl5 for a in attrs(pc_both; label = lbl5))

        # ProfileLikelihoodResult: panel 1's five series, then panel 2's four
        @test all(a[:layout] == (1, 2) for a in attrs(uq))
        @test all(a[:layout] == (2, 1) for a in attrs(uq; layout = (2, 1)))
        n = nested(uq)
        @test [a[:subplot] for a in n] == [1, 1, 1, 1, 1, 2, 2, 2, 2]
        @test [a[:title] for a in n] == [fill("r", 5); fill("K", 4)]
        @test !any(haskey(a, :_profile_series_offset) for a in n)
        @test [a[:label] for a in n][[5, 9]] == ["", ""]
        un = nested(uq; user..., label = lbl5)
        @test all(a[:title] == "T" && a[:linewidth] == 5 for a in un)
        @test all(a[:seriescolor] == :purple && a[:fillalpha] == 0.05 for a in un)
        @test un[5][:label] == lbl5 && un[9][:label] == ""   # series 9 has no entry
        lbl9 = reshape(string.(1:9), 1, 9)
        @test nested(uq; label = lbl9)[9][:label] == lbl9
    end

    @testset "SampledPredictions" begin
        d = attrs(samples)
        @test [a[:subplot] for a in d] == [1, 2]
        @test all(a[:fillalpha] == 0.3 && a[:linewidth] == 2 for a in d)
        @test all(a[:label] == "90% band" && a[:seriestype] == :path for a in d)
        @test all(haskey(a, :ribbon) && a[:layout] == (1, 2) for a in d)
        @test all(a[:label] == "80% band" for a in attrs(samples; band_quantile = 0.8))

        u = attrs(samples; user..., label = ["a" "b"], xlabel = "Days")
        @test all(a[:title] == "T" && a[:linewidth] == 5 for a in u)
        @test all(a[:seriescolor] == :purple && a[:fillalpha] == 0.05 for a in u)
        @test all(a[:label] == ["a" "b"] && a[:xlabel] == "Days" for a in u)
    end

    # Every attribute a recipe sets, other than the data, the subplot and the series type of
    # the :hline and :vline series, gives way to the caller's value. `label` follows the rule
    # tested above.
    @testset "every default gives way: $name" for (name, draw) in (
            "SMFitPlot"               => kw -> attrs(SMFitPlot(sm, data, fit1); kw...),
            "SMFitResult"             => kw -> attrs(fit3; kw...),
            "ProfileCurve"            => kw -> attrs(pc_both; kw...),
            "ProfileLikelihoodResult" => kw -> nested(uq; kw...),
            "SampledPredictions"      => kw -> attrs(samples; kw...))
        d   = draw(Dict{Symbol,Any}())
        set = setdiff(union(keys.(d)...), (:subplot, :yerror, :ribbon, :label))
        @test !isempty(set)
        for k in set
            u = draw(Dict{Symbol,Any}(k => :caller))
            for (a0, a) in zip(d, u)
                straight = k == :seriestype && get(a0, k, nothing) in (:hline, :vline)
                @test a[k] == (straight ? a0[k] : :caller)
            end
        end
        # the data and the subplot stay the recipe's
        for k in intersect(union(keys.(d)...), (:subplot, :yerror, :ribbon))
            u = draw(Dict{Symbol,Any}(k => :caller))
            @test all(a[k] == a0[k] for (a0, a) in zip(d, u) if haskey(a0, k))
        end
    end
end

# ── CM parameter sample layout ─────────────────────────────────────────────────

@testset "validateCMPrior" begin
    grid = GridCMSample([1.0, 2.0], [0.1, 0.2])
    @test validateCMPrior(grid, ParameterPrior([1.0, 0.1], [2.0, 0.2])) === nothing
    # One distribution per CM parameter
    @test_throws ArgumentError validateCMPrior(grid, ParameterPrior([1.0], [2.0]))
    # The prior's support must lie within the grid, on either side
    @test_throws ArgumentError validateCMPrior(grid, ParameterPrior([0.5, 0.1], [2.0, 0.2]))
    @test_throws ArgumentError validateCMPrior(grid, ParameterPrior([1.0, 0.1], [2.0, 0.3]))
    @test_throws ArgumentError validateCMPrior(grid, ParameterPrior([Normal(1.5, 0.1), Uniform(0.1, 0.2)], ["a", "b"]))
    # A scattered sample has no grid range to check, only the count
    scattered = ScatteredCMSample([1.0 0.1; 3.0 0.4; 2.0 0.2])
    @test validateCMPrior(scattered, ParameterPrior([0.0, 0.0], [9.0, 9.0])) === nothing
    @test_throws ArgumentError validateCMPrior(scattered, ParameterPrior([0.0], [9.0]))
end

@testset "CMSample" begin
    # GridCMSample: valid 2×2 Cartesian product
    g = GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2])
    @test g isa GridCMSample
    @test g.axes[1] == [1.0, 2.0]
    @test g.axes[2] == [0.1, 0.2]
    @test g.names == ["cm_1", "cm_2"]   # auto-generated default

    # Custom names
    g_named = GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]; names = ["cm_r", "cm_K"])
    @test g_named.names == ["cm_r", "cm_K"]
    @test_throws ArgumentError GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]; names = ["only_one"])

    # 1-D grid
    g1 = GridCMSample([1.0; 2.0; 3.0;;])
    @test g1.axes == [[1.0, 2.0, 3.0]]
    @test g1.names == ["cm_1"]

    # Non-grid rows → ArgumentError
    @test_throws ArgumentError GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1])  # missing (2.0,0.2)
    @test_throws ArgumentError GridCMSample([1.0 0.1; 1.0 0.1; 2.0 0.2; 2.0 0.2])  # dup row

    # GridCMSample(axes...): vector-sequence constructor
    g_axes = GridCMSample([1.0, 2.0], [0.1, 0.2])
    @test g_axes isa GridCMSample
    @test g_axes.axes[1] == [1.0, 2.0]
    @test g_axes.axes[2] == [0.1, 0.2]
    @test g_axes.names == ["cm_1", "cm_2"]
    # Row order isn't part of the contract (GridCMSample only guarantees a value-based
    # lookup via `_gridIndices`, not a specific row order), so compare as sets of rows —
    # via `Tuple.(eachrow(...))` rather than sorting the row views directly, since
    # `isless` isn't defined for `SubArray` rows.
    @test sort(Tuple.(eachrow(g_axes.params))) == sort(Tuple.(eachrow(g.params)))

    # No axis vectors at all → ArgumentError, not a degenerate 1×0 sample
    @test_throws ArgumentError GridCMSample()

    # Unsorted input vectors are sorted internally
    g_axes_unsorted = GridCMSample([2.0, 1.0], [0.2, 0.1])
    @test g_axes_unsorted.axes[1] == [1.0, 2.0]
    @test g_axes_unsorted.axes[2] == [0.1, 0.2]

    # Custom names
    g_axes_named = GridCMSample([1.0, 2.0], [0.1, 0.2]; names = ["cm_r", "cm_K"])
    @test g_axes_named.names == ["cm_r", "cm_K"]
    @test_throws ArgumentError GridCMSample([1.0, 2.0], [0.1, 0.2]; names = ["only_one"])

    # 1-D grid via a single vector
    g_axes_1d = GridCMSample([1.0, 2.0, 3.0])
    @test g_axes_1d.axes == [[1.0, 2.0, 3.0]]
    @test g_axes_1d.names == ["cm_1"]

    # Repeated value within an axis → ArgumentError
    @test_throws ArgumentError GridCMSample([1.0, 1.0, 2.0], [0.1, 0.2, 0.3])

    # ScatteredCMSample
    s = ScatteredCMSample([0.13 0.7; 0.42 0.2; 0.91 0.55])
    @test s isa ScatteredCMSample
    @test size(s.params) == (3, 2)
    @test s.names == ["cm_1", "cm_2"]
    s_named = ScatteredCMSample([0.13 0.7; 0.42 0.2; 0.91 0.55]; names = ["cm_a", "cm_b"])
    @test s_named.names == ["cm_a", "cm_b"]
    @test_throws ArgumentError ScatteredCMSample([0.13 0.7; 0.42 0.2]; names = ["only_one"])

    # CMSample factory: grid path
    @test CMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]) isa GridCMSample
    @test CMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]; names = ["cm_r", "cm_K"]).names == ["cm_r", "cm_K"]
    # CMSample factory: scattered fallback (suppress the @info)
    sc = @test_logs (:info,) match_mode=:any CMSample([0.13 0.7; 0.42 0.2; 0.91 0.55])
    @test sc isa ScatteredCMSample
    @test sc.names == ["cm_1", "cm_2"]

    # A bad `names` length must throw cleanly, with no misleading "not a regular grid" @info
    # (regression: the try/catch inside CMSample used to catch this ArgumentError too and
    # log the grid-fallback message before ScatteredCMSample re-threw the same error).
    @test_logs @test_throws ArgumentError CMSample(
        [1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2]; names = ["only_one"],
    )

    # reshapeToGrid round-trip: v[k] lands at the grid cell of row k
    # rows are (1,0.1),(1,0.2),(2,0.1),(2,0.2); axes [1,2]×[0.1,0.2]
    out = reshapeToGrid(g, [11, 12, 21, 22])
    @test size(out) == (2, 2)
    @test out[1, 1] == 11   # (1.0, 0.1)
    @test out[1, 2] == 12   # (1.0, 0.2)
    @test out[2, 1] == 21   # (2.0, 0.1)
    @test out[2, 2] == 22   # (2.0, 0.2)

    # length mismatch → ArgumentError
    @test_throws ArgumentError reshapeToGrid(g, [1, 2, 3])
    # scattered has no grid → error
    @test_throws ErrorException reshapeToGrid(s, [1.0, 2.0, 3.0])
end

# ── CI-bound interpolation across CM parameter space ───────────────────────────

@testset "CI bound interpolation" begin
    # 1-D grid: 3 cm_param_sets, 1 SM parameter
    g1 = GridCMSample([1.0; 2.0; 3.0;;])
    lb1 = reshape([0.10, 0.20, 0.30], 3, 1)
    ub1 = reshape([0.50, 0.55, 0.60], 3, 1)
    f1 = SmoreBase._buildBoundsInterpolant(g1, lb1, ub1, LinearCIInterp())

    # Exact reproduction at cm_param_set nodes
    @test f1([1.0]) == ([0.10], [0.50])
    @test f1([2.0]) == ([0.20], [0.55])
    @test f1([3.0]) == ([0.30], [0.60])
    # Linear between
    lb_q, ub_q = f1([1.5])
    @test lb_q[1] ≈ 0.15
    @test ub_q[1] ≈ 0.525

    # 2-D grid: 2 SM parameters, 4 cm_param_sets (2×2 grid in CM space)
    g2 = GridCMSample([1.0 0.1; 1.0 0.2; 2.0 0.1; 2.0 0.2])
    lb2 = [0.1 1.0;
           0.2 1.5;
           0.3 2.0;
           0.4 2.5]
    ub2 = [0.5 5.0;
           0.6 5.5;
           0.7 6.0;
           0.8 6.5]
    f2 = SmoreBase._buildBoundsInterpolant(g2, lb2, ub2, LinearCIInterp())

    # Exact at a node: (1.0, 0.1) is row 1
    lb_n, ub_n = f2([1.0, 0.1])
    @test lb_n ≈ [0.1, 1.0]
    @test ub_n ≈ [0.5, 5.0]

    # Bilinear interior: center (1.5, 0.15) = mean of all four nodes
    lb_c, ub_c = f2([1.5, 0.15])
    @test lb_c ≈ [0.25, 1.75]
    @test ub_c ≈ [0.65, 5.75]

    # A named callable (stable type name when saved) and a Function; output is Float64 vectors
    @test f2 isa SmoreBase.CIBoundsInterpolant
    @test f2 isa Function
    @test f2([1.5, 0.15]) isa Tuple{Vector{Float64},Vector{Float64}}
    @test sprint(show, f2) == "CIBoundsInterpolant(2 SM parameters)"

    # Saves with JLD2 without warnings and loads back as the same type, reproducing the bounds
    mktempdir() do dir
        path = joinpath(dir, "bounds.jld2")
        @test_logs jldsave(path; f1, f2)
        h1, h2 = load(path, "f1", "f2")
        @test h1 isa SmoreBase.CIBoundsInterpolant
        @test h2 isa SmoreBase.CIBoundsInterpolant
        @test h1([2.0]) == f1([2.0])              # grid node
        @test h1([1.5]) == f1([1.5])              # interior
        @test h2([1.0, 0.1]) == f2([1.0, 0.1])    # grid node
        @test h2([1.5, 0.15]) == f2([1.5, 0.15])  # interior
    end

    # Unimplemented combination → ErrorException
    s = ScatteredCMSample([0.13 0.7; 0.42 0.2])
    @test_throws ErrorException SmoreBase._buildBoundsInterpolant(
        s, zeros(2, 1), ones(2, 1), LinearCIInterp(),
    )
    @test_throws ErrorException SmoreBase._buildBoundsInterpolant(
        g1, lb1, ub1, RBFCIInterp(),
    )
end

@testset "zero-width CI warning" begin
    # Zero-width sweep: all grid values equal → both crossings interpolate to 1.0
    @test_logs (:warn, r"`k`.*zero width.*degenerate profile") SmoreBase._computeCI(
        [1.0, 1.0, 1.0], [-5.0, 0.0, -5.0], -1.92; parameter_name = "k",
    )
    lo, hi = @test_logs (:warn, r"`\?`") SmoreBase._computeCI([1.0, 1.0, 1.0], [-5.0, 0.0, -5.0], -1.92)
    @test lo == hi == 1.0
    # Normal profile: no warning
    @test_logs SmoreBase._computeCI([0.0, 1.0, 2.0], [-5.0, 0.0, -5.0], -1.92; parameter_name = "k")
    # One-sided CI (upper bound missing): no warning
    @test_logs SmoreBase._computeCI([0.0, 1.0, 2.0], [-5.0, 0.0, 0.0], -1.92; parameter_name = "k")
    # -Inf next to the MLE → Inf/Inf interpolation → NaN bound
    @test_logs (:warn, r"`k`.*NaN bound") SmoreBase._computeCI(
        [0.0, 1.0, 2.0], [-Inf, 0.0, -5.0], -1.92; parameter_name = "k",
    )
    # Global silencing, and setter returns the previous value
    @test setDegenerateCIWarnings(false) === true
    @test_logs SmoreBase._computeCI([1.0, 1.0, 1.0], [-5.0, 0.0, -5.0], -1.92)
    @test_logs SmoreBase._computeCI([0.0, 1.0, 2.0], [-Inf, 0.0, -5.0], -1.92)
    @test setDegenerateCIWarnings(true) === false
end

@testset "SMFitProblem rejects σ ≤ 0 or NaN under GaussianNLL" begin
    sm    = CustomSurrogateModel(fn = _logistic)
    prior = ParameterPrior([0.0, 0.0], [2.0, 10.0]; names = ["r", "K"])
    t     = collect(0.0:1.0:3.0)
    for bad in (0.0, NaN, -1.0, Inf)
        σ = fill(0.1, 4); σ[1] = bad
        data = CMData(μ = rand(4), σ = σ, times = t)
        err = try SMFitProblem(sm, data, prior) catch e; e end
        @test err isa ArgumentError && occursin("σ > 0", err.msg)
        @test SMFitProblem(sm, data, prior; loss = CustomLoss((A, d, k) -> 0.0)) isa SMFitProblem
    end
    Σ = zeros(1, 1, 4, 1, 1); Σ[1, 1, :, 1, 1] .= 0.01
    data = CMData(μ = rand(4), σ = zeros(4), Σ = Σ, times = t)
    @test SMFitProblem(sm, data, prior) isa SMFitProblem   # σ unused with full covariance
end
