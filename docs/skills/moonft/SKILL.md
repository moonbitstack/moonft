---
name: moonft
description: Tabular feature engineering in MoonBit (imputation, encoding, scaling, Deep Feature Synthesis, selection) compatible with moonml/spec.Transformer.
---

# moonft

Use `moonbitstack/moonft` for tabular preprocessing pipelines and relational Deep Feature Synthesis.

```mbt
test "skill power transformer" {
  let x = @moonft.from_rows([[1.0], [2.0], [4.0], [8.0]])
  let pt = @moonft.Transformer::fit(@moonft.PowerTransformer::new([1.0]), x)
  let out = @moonft.Transformer::transform(pt, x)
  assert_eq(out.shape(), [4, 1])
}
```
