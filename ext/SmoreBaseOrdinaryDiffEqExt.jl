module SmoreBaseOrdinaryDiffEqExt

using SmoreBase
using OrdinaryDiffEq

# Override the stub that errors without the extension loaded.
function SmoreBase._evaluate(sm::SmoreBase.ODESurrogateModel, t, p, condition)
    p, condition = SmoreBase._applyPreprocessor(sm, p, condition)
    y0 = sm.y0

    # saveat drops any requested time before the start of the solve, which would make every
    # evaluation look like a failed solve, so a time before sm.t0 is a setup error.
    minimum(t) >= sm.t0 || throw(ArgumentError(
        "ODESurrogateModel: observation times must not precede t0 = $(sm.t0) " *
        "(earliest requested time is $(minimum(t))); set `t0` to the time at which `y0` holds"
    ))

    # tspan starts at sm.t0 (the time at which y0 holds), not t[1] — observations are
    # requested at t via saveat, independent of where the solve itself starts.
    tspan = (sm.t0, Float64(t[end]))
    prob  = ODEProblem(sm.ode_fn, y0, tspan, p)

    # A solve that fails (blow-up, stiffness or too many steps at extreme parameters) returns
    # early with a failure return code, and an ODE function evaluated outside its domain
    # (log or sqrt of a negative state) throws a DomainError. Either way the predictions are
    # Inf, so the loss is Inf and the optimizer moves away instead of the whole fit ending.
    # Any other error is a bug and is rethrown.
    sol = try
        solve(prob, sm.solver;
              abstol  = sm.abstol,
              reltol  = sm.reltol,
              saveat  = t)
    catch err
        err isa DomainError || rethrow()
        nothing
    end

    # Build [n_times × n_states] matrix.
    state_mat = if sol !== nothing && SciMLBase.successful_retcode(sol) && length(sol.u) == length(t)
        reduce(hcat, sol.u)'
    else
        T = promote_type(eltype(y0), eltype(p))
        fill(convert(T, Inf), length(t), length(y0))
    end

    result = if sm.output_variables !== nothing
        state_mat[:, sm.output_variables]
    else
        state_mat
    end

    return SmoreBase._applyPostprocessor(sm, result)
end

end # module
