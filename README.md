# moonft

Tabular feature engineering for MoonBit: univariate, KNN, group, time-series and pluggable chained-equations (`MiceImputer`) imputation; tail outlier cappers (`Winsorizer`, `ArbitraryOutlierCapper`); one-hot, ordinal, target, cross-fold out-of-fold target, ordered (`@moonml/preprocess.OrderedTargetStats`), leave-one-out, James-Stein, m-estimate, Helmert, WOE, hashing and rare-label encoders; scaling, power, supervised monotone decision-tree and cyclical transformers; Deep Feature Synthesis over `@moondata/dataset.RelationalDataset` with `cutoff_time` temporal guards and provenance lineage; symbolic feature builders; and variance, smart-correlated, ANOVA-F, chi-square, PSI-drift, mutual-information, L1, RFE and Boruta shadow feature selectors.

Matrix stages implement `@moonml/spec.Transformer`, dataframe stages implement `@moondata/pipe.FrameTransform`, and deployable transforms implement `@moonml/spec.AotCompilable`.

## Architecture

| Package | Responsibility |
| :---: | :---: |
| `spec` | `FrameTransformer`, `FramePipeline` (`@moondata/pipe.FrameTransform`), `FeaturePipeline`, `fit_tabular`, `AotCompilable` re-export |
| `impute` | `SimpleImputer`, `KnnImputer`, `IterativeImputer`, `MiceImputer`, `GroupImputer`, `TimeSeriesImputer`, `Winsorizer`, `ArbitraryOutlierCapper`, `MissingIndicator` |
| `encode` | `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, `CrossFoldTargetEncoder`, `OrderedTargetEncoder`, `LeaveOneOutEncoder`, `JamesSteinEncoder`, `MEstimateEncoder`, `HelmertEncoder`, `WoeEncoder`, `CatBoostEncoder`, `HashingEncoder`, `RareLabelEncoder` |
| `scale` | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `QuantileTransformer`, `PowerTransformer`, `KBinsDiscretizer`, `DecisionTreeDiscretizer`, `ArbitraryDiscretizer`, `CyclicalFeatures` |
| `synth` | `PolynomialFeatures`, `EntitySet`, `DeepFeatureSynthesis` (`DfsAgg`, `FeatureLineage`, `DfsResult`, `cutoff_time`), `SymbolicFeatureBuilder` |
| `select` | `VarianceThreshold`, `CorrelationFilter`, `SmartCorrelatedSelection`, `AnovaFSelector`, `Chi2Selector`, `DropHighPsiFeatures`, `MutualInfoSelector`, `L1Selector`, `RfeSelector`, `BorutaSelector` |
| `laws` | Formally proved invariants checked with `moon prove` |

## Quick Start

```mbt
test "readme quick start" {
  let x = @moonft.from_rows([[1.0, 10.0], [2.0, 20.0], [4.0, 30.0]])
  let pipe = @moonft.FeaturePipeline::new([
    @moonft.stage(@moonft.MinMaxScaler::new()),
    @moonft.stage(@moonft.VarianceThreshold::new()),
  ])
  let fitted = @moonft.Transformer::fit(pipe, x)
  let out = @moonft.Transformer::transform(fitted, x)
  assert_eq(out.shape(), [3, 2])
}
```

## Consistency

| Transformer | Reference | Max Error |
| :---: | :---: | :---: |
| `SimpleImputer`, `KnnImputer` | `scikit-learn 1.8.0` | `< 1e-9` |
| `MinMaxScaler`, `RobustScaler`, `KBinsDiscretizer` | `scikit-learn 1.8.0` | `< 1e-9` |
| `PowerTransformer` (Yeo-Johnson) | `scikit-learn 1.8.0` | `< 1e-5` |
| `OneHotEncoder`, `PolynomialFeatures`, `VarianceThreshold` | `scikit-learn 1.8.0` | `< 1e-9` |
| `OrderedTargetEncoder` | `moonml/preprocess.OrderedTargetStats` | `< 1e-12` |
| `DropHighPsiFeatures` | `moonstat/hyp.psi` | `< 1e-12` |

## Conformance

- Feature transform, imputation, scaling, winsorization, cyclical width, temporal `cutoff_time`, and Boruta hit-bound invariants proved in `src/laws` (`moon prove src/laws`) and cross-checked against `scikit-learn` (`scripts/verify_ft_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
