"""
    _buildObjective(sm, data_slice, conditions, loss) -> Function

Build the objective that [`fitSurrogate`](@ref) minimizes for one CM parameter set. Returns a
closure `(p, hyper) -> value`, in the form Optimization.jl expects; `hyper` is ignored, so call
it as `objective(p, nothing)`.

The value is the sum over the conditions in `conditions` (a [`ConditionSpec`](@ref)) of
`_computeLoss(loss, _evaluate(sm, _times(data_slice), p, conditions[k]), data_slice, k)`.
`data_slice` is the [`AbstractCMDataSlice`](@ref) of one CM parameter set. The closure is
differentiated with ForwardDiff.jl, so `p` may hold dual numbers.
"""
function _buildObjective(
    sm::AbstractSurrogateModel,
    data_slice::AbstractCMDataSlice,
    conditions::ConditionSpec,
    loss::AbstractLoss,
)
    n_cond = length(conditions)
    times  = _times(data_slice)
    return function (p, _hyper)
        total = 0.0
        for ki in 1:n_cond
            A_pred = _evaluate(sm, times, p, conditions[ki])
            total += _computeLoss(loss, A_pred, data_slice, ki)
        end
        return total
    end
end
