///|
pub using @ml_spec {type Refused, trait Transformer}

///|
/// Open DataFrame-level feature transformer contract.
pub(open) trait FrameTransformer {
  fn fit_df(Self, @col.DataFrame, Array[String]) -> Self raise @ml_spec.Refused
  fn transform_df(Self, @col.DataFrame) -> @col.DataFrame raise @ml_spec.Refused
}

///|
/// Type-erased feature stage wrapping any `@moonml/spec.Transformer`.
pub struct Stage {
  priv fit_fn : (@moonvec.NDArray) -> Stage raise @ml_spec.Refused
  priv transform_fn : (@moonvec.NDArray) -> @moonvec.NDArray raise @ml_spec.Refused
}

///|
pub fn[T : @ml_spec.Transformer] stage(t : T) -> Stage {
  {
    fit_fn: x => stage(@ml_spec.Transformer::fit(t, x)),
    transform_fn: x => @ml_spec.Transformer::transform(t, x),
  }
}

///|
/// Composable sequence of `@moonml/spec.Transformer` stages that itself implements `Transformer`.
pub struct FeaturePipeline {
  stages : Array[Stage]
}

///|
pub fn FeaturePipeline::new(stages : Array[Stage]) -> FeaturePipeline {
  { stages, }
}

///|
pub impl @ml_spec.Transformer for FeaturePipeline with fn fit(self, x) {
  let fitted : Array[Stage] = []
  let mut cur = x
  for s in self.stages {
    let fs = (s.fit_fn)(cur)
    cur = (fs.transform_fn)(cur)
    fitted.push(fs)
  }
  { stages: fitted, }
}

///|
pub impl @ml_spec.Transformer for FeaturePipeline with fn transform(self, x) {
  let mut cur = x
  for s in self.stages {
    cur = (s.transform_fn)(cur)
  }
  cur
}

///|
pub fn to_rows(
  x : @moonvec.NDArray,
) -> (Int32, Int32, Array[Array[Double]]) raise @ml_spec.Refused {
  let (n, m, flat) = @ml_spec.to_flat_2d(x)
  let rows : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row : Array[Double] = []
    for j = 0; j < m; j = j + 1 {
      row.push(flat[i * m + j])
    }
    rows.push(row)
  }
  (n, m, rows)
}

///|
pub fn from_rows(
  rows : Array[Array[Double]],
) -> @moonvec.NDArray raise @ml_spec.Refused {
  @ml_spec.matrix_from_rows(rows)
}

///|
pub fn sorted_floats(vals : Array[Double]) -> Array[Double] {
  let out = vals.copy()
  out.sort()
  out
}

///|
pub fn median_sorted(sorted : Array[Double]) -> Double {
  let n = sorted.length()
  if n == 0 {
    return 0.0
  }
  if n % 2 == 1 {
    sorted[n / 2]
  } else {
    0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
  }
}
