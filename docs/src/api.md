```@meta
CurrentModule = SmoreBase
```

# API reference

Every exported name of SmoreBase.jl, grouped by topic, followed by the internal functions that extension authors add methods to.

```@index
Pages = ["api.md"]
```

## The module

```@docs
SmoreBase
```

## CM data

```@docs
AbstractCMData
CMData
AbstractCMDataSlice
CMDataSlice
n_times
n_variables
n_conditions
n_cm_param_sets
ConditionSpec
```

## CM samples

```@docs
AbstractCMSample
GridCMSample
GridCMSample(::Vararg{AbstractVector{<:Real}})
ScatteredCMSample
CMSample(::AbstractMatrix)
reshapeToGrid
validateCMPrior
```

## Surrogate models

```@docs
AbstractSurrogateModel
ODESurrogateModel
CustomSurrogateModel
```

## Prior and losses

```@docs
ParameterPrior
AbstractLoss
GaussianNLL
CustomLoss
```

## Fitting

```@docs
SMFitProblem
fitSurrogate
SMFitResult
```

## Uncertainty quantification

```@docs
AbstractUQMethod
ProfileLikelihood
quantifyUncertainty
SMUQResult
ProfileLikelihoodResult
ProfileLikelihoodCollection
cmParamSetIndices
fittedParameters
ProfileCurve
ciBox
setDegenerateCIWarnings
```

## Sampling

```@docs
sampleSMParameters
sampleSMParametersInBounds
sampleSMPredictions
SampledPredictions
```

## CI interpolation

```@docs
AbstractCIInterpolator
LinearCIInterp
RBFCIInterp
```

## Plotting

!!! tierbrief
    The plot recipes are documented on the [Plotting](ext/plotting.md) page, and the `CMData`
    and `CMSample` methods for PhysiCellModelManager.jl on the
    [PhysiCellModelManager.jl](ext/pcmm.md) page.

```@docs
SMFitPlot
```

## Internal functions for extension authors

!!! tierbrief
    These functions are not exported and their names start with an underscore. You add methods
    to them, or call them, with the `SmoreBase.` prefix, when you define your own data type,
    surrogate model type, loss, uncertainty quantification method or CI interpolator; see the
    pages under "Extending".

```@docs
_sliceCmParamSet
_times
_conditions
_variableLabels
_conditionLabels
_cmParamSetLabels
_mean
_sd
_cov
_evaluate
_applyPreprocessor
_applyPostprocessor
_computeLoss
_validateLossData
_buildObjective
_predictionTimes
_buildBoundsInterpolant
CIBoundsInterpolant
_gridIndices
```
