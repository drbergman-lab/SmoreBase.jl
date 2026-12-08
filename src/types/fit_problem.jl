"""
    SMFitProblem(sm, data, prior; loss = GaussianNLL())
    SMFitProblem(sm, data, prior, loss)

The four parts of a surrogate model (SM) fitting problem in one object: the SM, the complex
model (CM) data, the prior on the SM parameters, and the loss.

Pass one `SMFitProblem` to [`fitSurrogate`](@ref), [`quantifyUncertainty`](@ref) and
[`sampleSMPredictions`](@ref). The experimental conditions are read from the data.

# Fields
- `sm` — the SM to fit, an [`AbstractSurrogateModel`](@ref)
- `data` — the CM output, an [`AbstractCMData`](@ref)
- `prior` — the [`ParameterPrior`](@ref) on the SM parameters (prior range and names)
- `loss` — the loss, an [`AbstractLoss`](@ref) (default `GaussianNLL()`)

With [`GaussianNLL`](@ref) and no covariance, every `σ` in a [`CMData`](@ref) must be positive
and finite; otherwise the constructor throws an `ArgumentError` (the likelihood would be infinite
or `NaN`). Zero or undefined standard deviations arise, for example, at t = 0, where all
replicates agree, or from a single replicate. Drop those entries from the data, or use a
[`CustomLoss`](@ref) that does not divide by `σ`.

# Example
```jldoctest
julia> logistic(t, p, condition) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> t = collect(0.0:5.0:50.0);

julia> data = CMData(mean = vec(logistic(t, [0.6, 4.0], "c1")), sd = fill(0.05, length(t)), times = t);

julia> prior = ParameterPrior([0.01, 0.5], [2.0, 10.0]; names = ["r", "K"]);

julia> problem = SMFitProblem(CustomSurrogateModel(fn = logistic), data, prior);

julia> problem.loss
GaussianNLL()

julia> fit = fitSurrogate(problem);

julia> uq = quantifyUncertainty(ProfileLikelihood(n_points = 21), problem, fit, 1);

julia> samples = sampleSMPredictions(problem, uq; nSamples = 10);

julia> size(samples.predictions)
(11, 1, 10)
```
"""
struct SMFitProblem
    sm::AbstractSurrogateModel
    data::AbstractCMData
    prior::ParameterPrior
    loss::AbstractLoss

    function SMFitProblem(sm::AbstractSurrogateModel, data::AbstractCMData, prior::ParameterPrior,
                          loss::AbstractLoss)
        _validateLossData(loss, data)
        return new(sm, data, prior, loss)
    end
end

SMFitProblem(sm, data, prior; loss::AbstractLoss = GaussianNLL()) =
    SMFitProblem(sm, data, prior, loss)

"""
    _validateLossData(loss::AbstractLoss, data::AbstractCMData) -> nothing

Check that `data` can be scored by `loss`, before any fitting starts. Called by the
[`SMFitProblem`](@ref) constructor. Return `nothing` when the data are acceptable and throw
(an `ArgumentError`, by convention) when they are not.

The default accepts every combination. The one built-in check is for `GaussianNLL` with a
`CMData` that has no covariance: every `σ` must be finite and positive. A custom loss or data
type can add a method to reject data early.
"""
_validateLossData(::AbstractLoss, ::AbstractCMData) = nothing

function _validateLossData(::GaussianNLL, data::CMData)
    isnothing(data.Σ) || return nothing
    bad = findall(s -> !(isfinite(s) && s > 0), data.σ)
    isempty(bad) && return nothing
    show_entry(I) = "(time $(I[1]), $(data.variable_labels[I[2]]), $(data.condition_labels[I[3]]), " *
                    "$(data.cm_param_set_labels[I[4]]))"
    throw(ArgumentError(
        "GaussianNLL needs every σ > 0 and finite, but $(length(bad)) entr$(length(bad) == 1 ? "y is" : "ies are") " *
        "not, e.g. σ = $(data.σ[bad[1]]) at " * join(show_entry.(bad[1:min(end, 3)]), ", ") *
        ". Drop those times (or variables) from the data, or use a CustomLoss."))
end
