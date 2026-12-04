```@meta
CurrentModule = SmoreBase
```

# SmoreBase

Documentation for [SmoreBase](https://github.com/drbergman-lab/SmoreBase.jl).

## Installation

SmoreBase requires Julia 1.10 or later. It is registered in the [BergmanLabRegistry](https://github.com/drbergman-lab/BergmanLabRegistry), which you add once per Julia installation together with Julia's General registry (Julia adds General by itself only when no other registry is installed). In the Julia REPL, press `]` to enter the package manager, then run:

```
pkg> registry add General
pkg> registry add https://github.com/drbergman-lab/BergmanLabRegistry
pkg> add SmoreBase
```

`add Smore` instead installs [Smore.jl](https://github.com/drbergman-lab/Smore.jl), which brings SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together (`using Smore` loads all three); SmoreBase.jl can also be installed on its own, as above. Optional packages, added the same way:

- `OrdinaryDiffEq` — needed for `ODESurrogateModel`.
- `PhysiCellModelManager` — needed to read PhysiCell output directly; see [PhysiCellModelManager](pcmm.md).
- `Plots` — activates the plot recipes for SmoreBase results; see [Plotting](plotting.md).

```@index
```

```@autodocs
Modules = [SmoreBase]
```
