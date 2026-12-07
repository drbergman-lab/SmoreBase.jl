ENV["GKSwstype"] = "100"   # headless GR, for the figures on the plotting page

using SmoreBase
using OrdinaryDiffEq          # activates SmoreBaseOrdinaryDiffEqExt (ODESurrogateModel examples)
using PhysiCellModelManager   # activates SmoreBasePhysiCellModelManagerExt, so its docstrings render
using Plots                   # activates SmoreBasePlotsExt, so the recipe docstrings render

const PCMMExt  = Base.get_extension(SmoreBase, :SmoreBasePhysiCellModelManagerExt)
const PlotsExt = Base.get_extension(SmoreBase, :SmoreBasePlotsExt)
using Documenter

include("journal.jl")   # regenerates docs/src/dev/journal.md and checks tier order

DocMeta.setdocmeta!(SmoreBase, :DocTestSetup, :(using SmoreBase); recursive=true)

makedocs(;
    modules=[SmoreBase, PCMMExt, PlotsExt],
    authors="Daniel Bergman <danielrbergman@gmail.com> and contributors",
    sitename="SmoreBase.jl",
    format=Documenter.HTML(;
        canonical="https://drbergman-lab.github.io/SmoreBase.jl",
        edit_link="main",
        assets=["assets/tiers.css", "assets/tiers.js"],
        # The API reference holds every docstring with its doctested example on one page.
        size_threshold_warn=300 * 2^10,
        size_threshold=600 * 2^10,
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
            "OrdinaryDiffEq" => "ext/ode.md",
            "PhysiCellModelManager" => "ext/pcmm.md",
            "Plotting" => "ext/plotting.md",
        ],
        "Extending" => [
            "Custom CM data types" => "extend/custom_data.md",
            "Custom losses" => "extend/custom_loss.md",
            "Custom surrogate model types" => "extend/custom_model.md",
            "Custom UQ methods" => "extend/custom_uq.md",
        ],
        "API reference" => "api.md",
        "Developers" => [
            "Architecture" => "dev/architecture.md",
            "Journal" => "dev/journal.md",
        ],
    ],
    checkdocs=:exports,
)

deploydocs(;
    repo="github.com/drbergman-lab/SmoreBase.jl",
    devbranch="main",
)
