ENV["GKSwstype"] = "100"   # headless GR, for the figures on the plotting page

using SmoreBase
using OrdinaryDiffEq          # activates SmoreBaseOrdinaryDiffEqExt (ODESurrogateModel examples)
using PhysiCellModelManager   # activates SmoreBasePhysiCellModelManagerExt, so its docstrings render
using Plots                   # activates SmoreBasePlotsExt, so the recipe docstrings render

const PCMMExt  = Base.get_extension(SmoreBase, :SmoreBasePhysiCellModelManagerExt)
const PlotsExt = Base.get_extension(SmoreBase, :SmoreBasePlotsExt)
using Documenter
using DocumenterTiers

DocMeta.setdocmeta!(SmoreBase, :DocTestSetup, :(using SmoreBase); recursive=true)

makedocs(;
    modules=[SmoreBase, PCMMExt, PlotsExt],
    authors="Daniel Bergman <danielrbergman@gmail.com> and contributors",
    sitename="SmoreBase.jl",
    repo=Remotes.GitHub("drbergman-lab", "SmoreBase.jl"),
    format=Documenter.HTML(;
        canonical="https://drbergman-lab.github.io/SmoreBase.jl",
        edit_link="main",
        assets=tierAssets(@__DIR__),   # also checks the tier blocks of every page
        # The API reference holds every docstring with its doctested example on one page,
        # about 135 KiB, above the default 100 KiB warning size; the 200 KiB error size is kept.
        size_threshold_warn=170 * 2^10,
    ),
    pages=[
        "Home" => "index.md",
        "Manual" => [
            "Getting started" => "man/getting_started.md",
            "CM data and CM samples" => "man/data.md",
            "Surrogate models, priors and losses" => "man/models.md",
            "Fitting the SM" => "man/fitting.md",
            "Profile likelihood and CIs" => "man/uncertainty.md",
            "Sampling SM parameters and predictions" => "man/sampling.md",
            "CI interpolation across CM parameter sets" => "man/ci_interpolation.md",
        ],
        "Extensions" => [
            "OrdinaryDiffEq.jl" => "ext/ode.md",
            "PhysiCellModelManager.jl" => "ext/pcmm.md",
            "Plotting" => "ext/plotting.md",
        ],
        "Extending" => [
            "Custom CM data types" => "extend/custom_data.md",
            "Custom losses" => "extend/custom_loss.md",
            "Custom surrogate model types" => "extend/custom_model.md",
            "Custom UQ methods" => "extend/custom_uq.md",
            "Custom CI interpolators" => "extend/custom_interp.md",
        ],
        "API reference" => "api.md",
        "Developers" => [
            "Architecture" => "dev/architecture.md",
        ],
    ],
    checkdocs=:exports,
)

deploydocs(;
    repo="github.com/drbergman-lab/SmoreBase.jl",
    devbranch="main",
    push_preview=true,   # a pull request from a branch of this repository gets a preview site
)
