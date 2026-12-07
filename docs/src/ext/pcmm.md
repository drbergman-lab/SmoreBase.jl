# PhysiCellModelManager

Loading PhysiCellModelManager.jl (PCMM) adds `CMData` and `CMSample` methods that read a set of PhysiCell simulations directly: the complex model (CM) output and the CM parameter sets in one call each.

!!! tierbrief
    The code on this page needs a PCMM project with finished simulations, so it is not run when
    these pages are built.

## From a set of simulations to `CMData` and `CMSample`

!!! tierbrief
    Pass a PCMM `Sampling` (or a `Trial`, the output of `run`, monads or simulations) to
    `CMData` to get the mean and standard deviation of the cell counts, and to `CMSample` to
    get the parameter values that were varied.

!!! tierfull
    PCMM groups replicate simulations of one parameter combination into a `Monad`. Each monad
    becomes one CM parameter set: `μ` is the mean over its replicates of the population count
    of each requested cell type, and `σ` the sample standard deviation. The result has shape
    `[n_times × n_cell_types × 1 × n_monads]`: one variable per cell type and a single
    condition.

    `CMSample` returns the numeric parameters that vary across the monads, one row per monad
    and one column per varied parameter, named by PCMM's short parameter names. Row `k` is the
    CM parameter set of `data.μ[:, :, :, k]`: both functions order the monads the same way. A
    regular grid of parameter values comes back as a [`GridCMSample`](@ref).

    The methods are available after `using PhysiCellModelManager`; install it with
    `pkg> add PhysiCellModelManager`.

```julia
using SmoreBase, PhysiCellModelManager
initializeModelManager("path/to/project")

sampling = Sampling(1)   # e.g. a GridVariation over two parameters, 4 replicates per point

data = CMData(sampling; cell_types = "default", time_unit = :h, obs_times = [24.0, 48.0, 72.0])
# data.μ, data.σ: [3 times × 1 cell type × 1 condition × n_monads]; data.times in hours

cm_sample = CMSample(sampling)
# cm_sample.params: [n_monads × n_varied], one row per monad, one column per varied
# parameter (named in cm_sample.names). Row k is the parameter set of data.μ[:, :, :, k].
```

!!! tierdev
    The extension is `ext/SmoreBasePhysiCellModelManagerExt.jl`; nothing PCMM-specific is in
    `src/`. Reading goes through PCMM's `SimulationPopulationTimeSeries`, and monads are
    ordered as `monadsTable` sorts them. The aggregation itself, `_cmDataFromSeries`, takes
    plain `simulation_id => series` pairs and makes no database calls, which is how the test
    suite covers it without a PhysiCell project.

!!! tierjournal "2026-11-14 — CM data straight from PCMM output"
    Decided: an opt-in extension on PhysiCellModelManager.jl 0.6 adds methods to the existing
    `CMData` and `CMSample`, with one CM parameter set per monad. All PCMM code stays in the
    extension. Deferred: fitting to individual runs instead of mean and standard deviation,
    non-population observables, and more than one condition per call.

## What `CMData` accepts

!!! tierbrief
    A `Sampling`, a `Trial`, the output of `run`, a vector of `Monad`s, one `Monad`, a vector
    of `Simulation`s from one monad, or one `Simulation`.

!!! tierfull
    | Argument | CM parameter sets in the result |
    |---|---|
    | `Sampling`, `Trial`, or the `PCMMOutput` that `run` returns | one per monad it contains |
    | vector of `Monad`s | one per monad |
    | `Monad` | one, from its replicates |
    | vector of `Simulation`s | one, from those replicates; they must belong to one monad |
    | `Simulation` | one, from that single run |

    `CMSample` accepts the first two rows of the table. It throws an `ArgumentError` for a
    single monad or simulation, and when no numeric parameter varies.

```julia
data_one  = CMData(Monad(3))                          # one CM parameter set
data_some = CMData([Monad(1), Monad(2), Monad(5)])    # three CM parameter sets
sample    = CMSample([Monad(1), Monad(2), Monad(5)])  # their varied parameters
```

## Cell types, time units and observation times

!!! tierbrief
    `cell_types` chooses the variables, `time_unit` the unit of the times, and `obs_times` the
    save times to keep.

!!! tierfull
    - `cell_types` (default `:all`). `:all` takes every cell type in the model, sorted by
      name; a name or a vector of names takes those, in the order given. An unknown name is an
      error that lists the available ones. Every simulation must have the same cell types.
    - `include_dead` (default `false`). Also count dead cells.
    - `time_unit` (default `:min`). PhysiCell saves in minutes, so by default `data.times` and
      `obs_times` are in minutes. Pass `:h` or `:d` (also `:s`, `:w`, `:mo`, `:y`, the symbols
      PCMM's own plots accept) to get both in another unit.
    - `obs_times` (default `nothing`: every save time). The times to keep, in `time_unit`. Each
      must match a save time to within `time_tol` (default `1e-6`); a time that was not saved
      is an error.

    All replicates of a monad must share their save times, and so must all CM parameter sets
    after the selection by `obs_times`.

```julia
data = CMData(sampling;
              cell_types   = ["tumor", "immune"],   # two variables, in this order
              include_dead = false,
              time_unit    = :d,
              obs_times    = [1.0, 2.0, 3.0])       # days
```

## Zero or missing standard deviations

!!! tierbrief
    Where every replicate agrees, `σ` is 0, and with a single replicate it is `NaN`. Leave such
    times out with `obs_times`, or fit with a `CustomLoss`.

!!! tierfull
    `CMData` keeps these values as they are. [`SMFitProblem`](@ref) rejects them when the loss
    is [`GaussianNLL`](@ref), since the likelihood is undefined there. The usual case is the
    initial time, where all replicates start from the same cell count.

```julia
data    = CMData(sampling; time_unit = :h, obs_times = [24.0, 48.0, 72.0])   # leaves out t = 0
problem = SMFitProblem(sm, data, prior)
```

## Reading speed

!!! tierbrief
    The first `CMData` call on a set of simulations is slow; later calls on the same
    simulations are fast.

!!! tierfull
    PCMM computes a simulation's population counts by parsing all of its output snapshots,
    then saves the counts in that simulation's `summary/` folder. The first `CMData` call on a
    set of simulations therefore pays the parsing cost; any later call, say with different
    `obs_times` or `cell_types`, reads the saved counts and is much faster.

## Reference

```@docs
CMData(::PhysiCellModelManager.AbstractTrial)
CMSample(::PhysiCellModelManager.AbstractTrial)
```
