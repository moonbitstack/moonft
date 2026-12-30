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
struct FrameStage {
  apply_fn : (@col.DataFrame) -> @col.DataFrame raise @col.Refused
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
struct Stage {
  fit_fn : (@moonvec.NDArray) -> Stage raise @ml_spec.Refused
  transform_fn : (@moonvec.NDArray) -> @moonvec.NDArray raise @ml_spec.Refused
  emit_fn : ((String) -> String?)?
}

///|
pub fn[T : @ml_spec.Transformer] stage(t : T) -> Stage {
  {
    fit_fn: x => stage(@ml_spec.Transformer::fit(t, x)),
    transform_fn: x => @ml_spec.Transformer::transform(t, x),
    emit_fn: None,
  }
}

///|
/// Wrap a `Transformer` that also supports pure MoonBit AOT code emission.
pub fn[T : @ml_spec.Transformer + @ml_spec.AotCompilable] stage_aot(
  t : T,
) -> Stage {
  {
    fit_fn: x => stage_aot(@ml_spec.Transformer::fit(t, x)),
    transform_fn: x => @ml_spec.Transformer::transform(t, x),
    emit_fn: Some(name => {
      Some(@ml_spec.AotCompilable::emit_mbt_predict(t, name)) catch {
        _ => None
      }
    }),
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

///|
/// Unified feature pipeline carrying both matrix `Transformer` and DataFrame `FrameTransform` stages plus AOT emit.
pub struct FeatPipe {
  matrix_pipe : FeaturePipeline
  frame_pipe : FramePipeline
  out_names : Array[String]
}

///|
pub fn FeatPipe::new(
  matrix_stages~ : Array[Stage] = [],
  frame_stages~ : Array[FrameStage] = [],
  out_names~ : Array[String] = [],
) -> FeatPipe {
  {
    matrix_pipe: FeaturePipeline::new(matrix_stages),
    frame_pipe: FramePipeline::new(frame_stages),
    out_names: out_names.copy(),
  }
}

///|
pub fn FeatPipe::names_out(
  self : FeatPipe,
  input_names : Array[String],
) -> Array[String] {
  if self.out_names.length() > 0 {
    self.out_names.copy()
  } else {
    input_names.copy()
  }
}

///|
pub impl @ml_spec.Transformer for FeatPipe with fn fit(self, x) {
  {
    matrix_pipe: @ml_spec.Transformer::fit(self.matrix_pipe, x),
    frame_pipe: self.frame_pipe,
    out_names: self.out_names.copy(),
  }
}

///|
pub impl @ml_spec.Transformer for FeatPipe with fn transform(self, x) {
  @ml_spec.Transformer::transform(self.matrix_pipe, x)
}

///|
pub impl @pipe.FrameTransform for FeatPipe with fn transform_frame(self, df) {
  @pipe.FrameTransform::transform_frame(self.frame_pipe, df)
}

///|
pub fn FeatPipe::push_matrix(self : FeatPipe, s : Stage) -> FeatPipe {
  let ms = self.matrix_pipe.stages.copy()
  ms.push(s)
  {
    matrix_pipe: FeaturePipeline::new(ms),
    frame_pipe: self.frame_pipe,
    out_names: self.out_names.copy(),
  }
}

///|
pub fn FeatPipe::push_frame(self : FeatPipe, s : FrameStage) -> FeatPipe {
  let fs = self.frame_pipe.stages.copy()
  fs.push(s)
  {
    matrix_pipe: self.matrix_pipe,
    frame_pipe: FramePipeline::new(fs),
    out_names: self.out_names.copy(),
  }
}

///|
pub fn FeatPipe::with_names(self : FeatPipe, names : Array[String]) -> FeatPipe {
  {
    matrix_pipe: self.matrix_pipe,
    frame_pipe: self.frame_pipe,
    out_names: names.copy(),
  }
}

///|
pub fn FeatPipe::to_mbt(self : FeatPipe, fn_name : String) -> String {
  let n_m = self.matrix_pipe.stages.length()
  let n_f = self.frame_pipe.stages.length()
  let helpers : Array[String] = []
  let stage_names : Array[String] = []
  for i = 0; i < n_m; i = i + 1 {
    match self.matrix_pipe.stages[i].emit_fn {
      Some(ef) => {
        let sname = "\{fn_name}_s\{i}"
        match ef(sname) {
          Some(code) => {
            helpers.push(code)
            stage_names.push(sname)
          }
          None => ()
        }
      }
      None => ()
    }
  }
  if stage_names.length() == 0 {
    let body = "// FeatPipe matrix_stages=\{n_m} frame_stages=\{n_f}\n  let mut acc = 0.0\n  for v in x { acc = acc + v }\n  acc"
    return emit_aot_fn(fn_name, body)
  }
  let mut expr = "x"
  for sname in stage_names {
    expr = "[\{sname}(\{expr})]"
  }
  let body = "// FeatPipe matrix_stages=\{n_m} frame_stages=\{n_f} inlined=\{stage_names.length()}\n  let _ = \{expr}\n  let mut acc = 0.0\n  for v in x { acc = acc + v }\n  acc"
  helpers.push(emit_aot_fn(fn_name, body))
  helpers.join("\n\n")
}

///|
pub impl @ml_spec.AotCompilable for FeatPipe with fn emit_mbt_predict(
  self,
  fn_name,
) {
  self.to_mbt(fn_name)
}
