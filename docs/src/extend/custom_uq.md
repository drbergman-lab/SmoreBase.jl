# Custom UQ methods

A new way of quantifying the uncertainty of the surrogate model (SM) parameters is a method type, a result type, and methods of `quantifyUncertainty` and `sampleSMParameters` for them.

## The pieces

!!! tierbrief
    Define `MyMethod <: AbstractUQMethod`, `MyResult <: SMUQResult`, a `quantifyUncertainty`
    method that returns a `MyResult`, and a `sampleSMParameters` method that draws from it.

!!! tierfull
    | Piece | What it is for |
    |---|---|
    | `struct MyMethod <: AbstractUQMethod` | holds the settings; it is the first argument of `quantifyUncertainty` |
    | `struct MyResult <: SMUQResult` | holds the result for one CM parameter set |
    | `SmoreBase.quantifyUncertainty(::MyMethod, problem, fit, i::Integer)` | computes the result for CM parameter set `i` |
    | `SmoreBase.sampleSMParameters(r::MyResult; nSamples, rng)` | returns draws as `[n_sm_params × nSamples]`; needed for [`sampleSMPredictions`](@ref) |

    Only the forms of `quantifyUncertainty` that you define exist for your method. The
    built-in [`ProfileLikelihood`](@ref) has a form for one index, one for a vector of indices,
    one for all CM parameter sets, and the three forms without a fit result; none of them is
    inherited. Define at least the single-index form, and the all-sets form if the results are
    to be used like those of `ProfileLikelihood`.

    For [`sampleSMPredictions`](@ref), the result also needs the time grid to evaluate the SM
    on: give it a field named `times`, or define `SmoreBase._predictionTimes(r::MyResult)`.
    Without a `sampleSMParameters` method, sampling throws an `ArgumentError` that names the
    missing method.

    SmoreFit.jl and SmoreGSA.jl read the fields of a [`ProfileLikelihoodResult`](@ref) (its
    profiles and CI ends), so a result of another type works with the functions on this page
    but not, as it stands, with those packages.

## A worked example: a Laplace approximation

!!! tierbrief
    The method below approximates the uncertainty by a normal distribution centred on the
    fitted values, with the inverse Hessian of the objective as covariance.

!!! tierfull
    For a loss that is a negative log-likelihood, the Hessian of the objective at the fitted
    parameters is the observed information, and its inverse approximates the covariance of
    the estimate. This is cheaper than profiling, one Hessian per CM parameter set, but it
    assumes a likelihood that is close to quadratic and cannot show an open side.

    The example reaches into SmoreBase.jl for two internal functions: `_sliceCmParamSet` to
    get the data of one CM parameter set, and `_buildObjective` to get the function that the
    fit minimized, called as `objective(p, nothing)`.

```@example customuq
using SmoreBase, LinearAlgebra, Random

struct LaplaceApproximation <: AbstractUQMethod end

struct LaplaceResult <: SMUQResult
    mean::Vector{Float64}
    covariance::Matrix{Float64}
    times::Vector{Float64}          # read by sampleSMPredictions
end

function SmoreBase.quantifyUncertainty(::LaplaceApproximation, problem::SMFitProblem,
                                       fit::SMFitResult, i::Integer)
    slice     = SmoreBase._sliceCmParamSet(problem.data, i)
    objective = SmoreBase._buildObjective(problem.sm, slice, SmoreBase._conditions(problem.data),
                                          problem.loss)
    fitted    = fit.parameters[i, :]
    hessian   = SmoreBase.ForwardDiff.hessian(p -> objective(p, nothing), fitted)
    return LaplaceResult(fitted, inv(Symmetric(hessian)), SmoreBase._times(problem.data))
end

# All CM parameter sets: a vector of results, like ProfileLikelihood.
SmoreBase.quantifyUncertainty(method::LaplaceApproximation, problem::SMFitProblem, fit::SMFitResult) =
    [quantifyUncertainty(method, problem, fit, i) for i in 1:n_cm_param_sets(problem.data)]

function SmoreBase.sampleSMParameters(r::LaplaceResult; nSamples::Int = 100,
                                      rng = Random.default_rng())
    return r.mean .+ cholesky(Symmetric(r.covariance)).L * randn(rng, length(r.mean), nSamples)
end
nothing # hide
```

!!! tierdev
    `sampleSMPredictions` calls `sampleSMParameters(uq; nSamples, rng)` and then
    `_predictionTimes(uq)`, whose fallback reads the `times` property. The fallback
    `sampleSMParameters(::SMUQResult)` in `src/sampling.jl` throws. There is no abstract
    interface for a result beyond these two functions.

## Using it

!!! tierbrief
    Call `quantifyUncertainty` with the new method, and pass the result to
    `sampleSMPredictions`.

!!! tierfull
    For this well-identified example the normal approximation and the profile likelihood
    agree: the 95% interval `mean ± 1.96 sd` for `r` is close to the profile CI.

```@example customuq
logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
t = collect(0.0:5.0:50.0)

data    = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.2, length(t)), times = t)
prior   = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"])
problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior)
fit     = fitSurrogate(problem)

laplace = quantifyUncertainty(LaplaceApproximation(), problem, fit, 1)
sd_r    = sqrt(laplace.covariance[1, 1])

profile = quantifyUncertainty(ProfileLikelihood(n_points = 41, bounds = ParameterPrior([0.5, 3.5], [0.7, 4.5])),
                              problem, fit, 1).profiles[1]

(laplace = round.((laplace.mean[1] - 1.96 * sd_r, laplace.mean[1] + 1.96 * sd_r); digits = 3),
 profile = round.((profile.ci_lower, profile.ci_upper); digits = 3))
```

```@example customuq
samples = sampleSMPredictions(problem, laplace; nSamples = 300, rng = MersenneTwister(3))
size(samples.parameters), size(samples.predictions)
```
