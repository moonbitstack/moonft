///|
pub using @ml_spec {type Refused, trait Transformer, trait AotCompilable}

///|
pub using @pipe {trait FrameTransform}

///|
/// Open DataFrame-level feature transformer contract.
pub(open) trait FrameTransformer {
  fn fit_df(Self, @col.DataFrame, Array[String]) -> Self raise @ml_spec.Refused
  fn transform_df(Self, @col.DataFrame) -> @col.DataFrame raise @ml_spec.Refused
}

///|
/// Type-erased DataFrame stage implementing `@moondata/pipe.FrameTransform`.
pub struct FrameStage {
  priv apply_fn : (@col.DataFrame) -> @col.DataFrame raise @col.Refused
}

///|
pub fn[T : @pipe.FrameTransform] frame_stage(t : T) -> FrameStage {
  { apply_fn: df => @pipe.FrameTransform::transform_frame(t, df), }
}

///|
pub impl @pipe.FrameTransform for FrameStage with fn transform_frame(self, df) {
  (self.apply_fn)(df)
}

///|
/// Composable sequence of fitted `@moondata/pipe.FrameTransform` stages.
/// Plugs directly into `@moondata/pipe.DataPipe::map` and `DataLoader`.
pub struct FramePipeline {
  stages : Array[FrameStage]
}

///|
pub fn FramePipeline::new(stages : Array[FrameStage]) -> FramePipeline {
  { stages, }
}

///|
pub impl @pipe.FrameTransform for FramePipeline with fn transform_frame(
  self,
  df,
) {
  let mut cur = df
  for s in self.stages {
    cur = (s.apply_fn)(cur)
  }
  cur
}

///|
/// Fit a `Transformer` directly on a `@moondata/dataset.TabularDataset`'s feature matrix.
pub fn[T : @ml_spec.Transformer] fit_tabular(
  t : T,
  ds : @dataset.TabularDataset,
) -> T raise @ml_spec.Refused {
  let x = ds.feature_matrix() catch { e => raise @ml_spec.Data(e.message()) }
  @ml_spec.Transformer::fit(t, x)
}

///|
/// Build a deterministic MoonBit AOT function source string using `@moonml/spec.to_moonbit_source`.
pub fn emit_aot_fn(fn_name : String, body : String) -> String {
  @ml_spec.to_moonbit_source(fn_name, body)
}

///|
/// Deterministic float array formatting for AOT MoonBit code generation.
pub fn fmt_f64_array(vals : Array[Double]) -> String {
  let parts : Array[String] = []
  for v in vals {
    parts.push("\{v}")
  }
  "[" + parts.join(", ") + "]"
}

///|
/// Helper to build a deterministic `Double` seed-expanded `Bytes` (32 bytes) for `moonrand`.
pub fn seed_bytes(seed : UInt64) -> Bytes {
  let mut s = seed ^ 0x9E3779B97F4A7C15UL
  let out : Array[Byte] = []
  for i = 0; i < 32; i = i + 1 {
    if i % 8 == 0 {
      s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9UL
      s = (s ^ (s >> 27)) * 0x94D049BB133111EBUL
      s = s ^ (s >> 31)
    }
    let shift = i % 8 * 8
    out.push(((s >> shift) & 0xFFUL).to_byte())
  }
  Bytes::from_array(out)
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
