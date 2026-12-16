# moonft

Tabular feature engineering for MoonBit: univariate, KNN and iterative MICE imputation; categorical, target, WOE, ordered CatBoost and hashing encoders; standard, min-max, robust, quantile, Box-Cox/Yeo-Johnson power and k-bins transformers; Deep Feature Synthesis over entity graphs (`moongraph` + `moondata`); and variance, correlation, mutual-information, L1 and RFE feature selectors. All matrix stages implement `moonml/spec.Transformer`.

## Architecture

| Package | Responsibility |
| :---: | :---: |
| `spec` | `FrameTransformer`, `FeaturePipeline` (`impl moonml/spec.Transformer`) and matrix helpers |
| `impute` | `SimpleImputer`, `KnnImputer`, `IterativeImputer`, `MissingIndicator` |
| `encode` | `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, `WoeEncoder`, `CatBoostEncoder`, `HashingEncoder` |
| `scale` | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `QuantileTransformer`, `PowerTransformer`, `KBinsDiscretizer` |
| `synth` | `PolynomialFeatures`, `EntitySet` and `DeepFeatureSynthesis` (`dfs`) |
| `select` | `VarianceThreshold`, `CorrelationFilter`, `MutualInfoSelector`, `L1Selector`, `RfeSelector` |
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

## Conformance

- Feature transform, imputation, scaling, and pipeline fit/transform invariants proved in `src/laws` (`moon prove src/laws`) and cross-checked against `scikit-learn` (`scripts/verify_ft_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
