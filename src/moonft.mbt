///|
pub using @spec {
  from_rows,
  stage,
  to_rows,
  type FeaturePipeline,
  type Refused,
  type Stage,
  trait FrameTransformer,
  trait Transformer,
}

///|
pub using @impute {
  type ImputeStrategy,
  type IterativeImputer,
  type KnnImputer,
  type KnnWeights,
  type MissingIndicator,
  type SimpleImputer,
}

///|
pub using @encode {
  type CatBoostEncoder,
  type HashingEncoder,
  type OneHotEncoder,
  type OrdinalEncoder,
  type TargetEncoder,
  type WoeEncoder,
}

///|
pub using @scale {
  type BinStrategy,
  type KBinsDiscretizer,
  type MinMaxScaler,
  type PowerMethod,
  type PowerTransformer,
  type QuantileOutput,
  type QuantileTransformer,
  type RobustScaler,
  type StandardScaler,
}

///|
pub using @synth {
  type AggKind,
  type EntitySet,
  type PolynomialFeatures,
  type TransKind,
  trait SynthPrimitive,
}

///|
pub using @select {
  type CorrelationFilter,
  type L1Selector,
  type MutualInfoSelector,
  type RfeSelector,
  type VarianceThreshold,
}
