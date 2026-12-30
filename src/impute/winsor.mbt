///|
pub(all) enum CapTail {
  Left
  Right
  Both
}

///|
pub(all) enum CapMethod {
  Iqr
  Gaussian
  Quantile
}

///|
fn quantile_sorted(sorted : Array[Double], q : Double) -> Double {
  let n = sorted.length()
  if n == 0 {
    return 0.0
  }
  if n == 1 {
    return sorted[0]
  }
  let pos = q * (n - 1).to_double()
  let lo = pos.floor().to_int()
  let hi = pos.ceil().to_int()
  let frac = pos - lo.to_double()
  sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

///|
/// Tail outlier capper supporting IQR, Gaussian (mean ± fold*std), and Quantile bounds.
pub struct Winsorizer {
  capping_method : CapMethod
  tail : CapTail
  fold : Double
  add_indicators : Bool
  lower : Array[Double]
  upper : Array[Double]
  df_cols : Array[String]
  fitted : Bool
}

///|
pub fn Winsorizer::new(
  capping_method~ : CapMethod = Iqr,
  tail~ : CapTail = Both,
  fold~ : Double = 1.5,
  add_indicators~ : Bool = false,
) -> Winsorizer raise @ml_spec.Refused {
  if fold < 0.0 {
    raise @ml_spec.Param("Winsorizer fold must be non-negative")
  }
  {
    capping_method,
    tail,
    fold,
    add_indicators,
    lower: [],
    upper: [],
    df_cols: [],
    fitted: false,
  }
}

///|
pub fn Winsorizer::lower_caps(self : Winsorizer) -> Array[Double] {
  self.lower.copy()
}

///|
pub fn Winsorizer::upper_caps(self : Winsorizer) -> Array[Double] {
  self.upper.copy()
}

///|
pub fn Winsorizer::feature_names_out(
  self : Winsorizer,
  input_names : Array[String],
) -> Array[String] {
  if !self.add_indicators {
    return input_names.copy()
  }
  let out = input_names.copy()
  for name in input_names {
    out.push("\{name}_capped")
  }
  out
}

///|
fn compute_cap_bounds(
  vals : Array[Double],
  capping_method : CapMethod,
  tail : CapTail,
  fold : Double,
) -> (Double, Double) {
  let clean : Array[Double] = []
  for v in vals {
    if !v.is_nan() {
      clean.push(v)
    }
  }
  if clean.length() == 0 {
    return (-1.0e308, 1.0e308)
  }
  let (raw_lo, raw_hi) = match capping_method {
    Iqr => {
      let s = @spec.sorted_floats(clean)
      let q1 = quantile_sorted(s, 0.25)
      let q3 = quantile_sorted(s, 0.75)
      let iqr = q3 - q1
      (q1 - fold * iqr, q3 + fold * iqr)
    }
    Gaussian => {
      let mut sum = 0.0
      for v in clean {
        sum = sum + v
      }
      let mu = sum / clean.length().to_double()
      let mut ss = 0.0
      for v in clean {
        let d = v - mu
        ss = ss + d * d
      }
      let sd = Double::sqrt(ss / clean.length().to_double())
      (mu - fold * sd, mu + fold * sd)
    }
    Quantile => {
      let s = @spec.sorted_floats(clean)
      let q = if fold > 0.49 { 0.05 } else if fold < 0.0 { 0.0 } else { fold }
      (quantile_sorted(s, q), quantile_sorted(s, 1.0 - q))
    }
  }
  let lo = match tail {
    Right => -1.0e308
    _ => raw_lo
  }
  let hi = match tail {
    Left => 1.0e308
    _ => raw_hi
  }
  (lo, hi)
}

///|
fn clamp_val(v : Double, lo : Double, hi : Double) -> Double {
  if v < lo {
    lo
  } else if v > hi {
    hi
  } else {
    v
  }
}

///|
pub impl @ml_spec.Transformer for Winsorizer with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let lower : Array[Double] = []
  let upper : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = Array::makei(n, i => rows[i][j])
    let (lo, hi) = compute_cap_bounds(
      col,
      self.capping_method,
      self.tail,
      self.fold,
    )
    lower.push(lo)
    upper.push(hi)
  }
  {
    capping_method: self.capping_method,
    tail: self.tail,
    fold: self.fold,
    add_indicators: self.add_indicators,
    lower,
    upper,
    df_cols: [],
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for Winsorizer with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("Winsorizer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.lower.length() {
    raise @ml_spec.Shape("Winsorizer column count mismatch")
  }
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let width = if self.add_indicators { 2 * m } else { m }
    let row = Array::make(width, 0.0)
    for j = 0; j < m; j = j + 1 {
      let c = clamp_val(rows[i][j], self.lower[j], self.upper[j])
      row[j] = c
      if self.add_indicators {
        row[m + j] = if c != rows[i][j] { 1.0 } else { 0.0 }
      }
    }
    out.push(row)
  }
  @spec.from_rows(out)
}

///|
pub impl @spec.FrameTransformer for Winsorizer with fn fit_df(self, df, cols) {
  let lower : Array[Double] = []
  let upper : Array[Double] = []
  for cname in cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let vals : Array[Double] = []
    for r = 0; r < s.len(); r = r + 1 {
      match s.get(r).as_f64() {
        Some(v) => vals.push(v)
        None => ()
      }
    }
    let (lo, hi) = compute_cap_bounds(
      vals,
      self.capping_method,
      self.tail,
      self.fold,
    )
    lower.push(lo)
    upper.push(hi)
  }
  {
    capping_method: self.capping_method,
    tail: self.tail,
    fold: self.fold,
    add_indicators: self.add_indicators,
    lower,
    upper,
    df_cols: cols.copy(),
    fitted: true,
  }
}

///|
pub impl @spec.FrameTransformer for Winsorizer with fn transform_df(self, df) {
  if !self.fitted {
    raise @ml_spec.NotFitted("Winsorizer is not fitted")
  }
  let mut out = df
  for j = 0; j < self.df_cols.length(); j = j + 1 {
    let cname = self.df_cols[j]
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let lo = self.lower[j]
    let hi = self.upper[j]
    let vals : Array[Double] = []
    let ind : Array[Double] = []
    for r = 0; r < s.len(); r = r + 1 {
      let v = s.get(r).as_f64().unwrap_or(0.0)
      let c = clamp_val(v, lo, hi)
      vals.push(c)
      if self.add_indicators {
        ind.push(if c != v { 1.0 } else { 0.0 })
      }
    }
    out = out.with_column(@col.Series::from_f64(cname, vals)) catch {
      e => raise @ml_spec.Data(e.message())
    }
    if self.add_indicators {
      out = out.with_column(@col.Series::from_f64("\{cname}_capped", ind)) catch {
        e => raise @ml_spec.Data(e.message())
      }
    }
  }
  out
}

///|
pub impl @pipe.FrameTransform for Winsorizer with fn transform_frame(self, df) {
  @spec.FrameTransformer::transform_df(self, df) catch {
    e => raise @col.Broken(e.message())
  }
}

///|
pub impl @ml_spec.AotCompilable for Winsorizer with fn emit_mbt_predict(
  self,
  fn_name,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("Winsorizer is not fitted")
  }
  let body = "let lo : Array[Double] = " +
    @spec.fmt_f64_array(self.lower) +
    "\n  let hi : Array[Double] = " +
    @spec.fmt_f64_array(self.upper) +
    "\n  let mut acc = 0.0\n  for i = 0; i < lo.length() && i < x.length(); i = i + 1 {\n    let v = if x[i] < lo[i] { lo[i] } else if x[i] > hi[i] { hi[i] } else { x[i] }\n    acc = acc + v\n  }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}

///|
/// Arbitrary user-specified per-column outlier capper `[lower[j], upper[j]]`.
pub struct ArbitraryOutlierCapper {
  lower : Array[Double]
  upper : Array[Double]
  cols : Array[String]
}

///|
pub fn ArbitraryOutlierCapper::new(
  lower : Array[Double],
  upper : Array[Double],
  cols~ : Array[String] = [],
) -> ArbitraryOutlierCapper raise @ml_spec.Refused {
  if lower.length() != upper.length() || lower.length() == 0 {
    raise @ml_spec.Shape("ArbitraryOutlierCapper bound lengths must match")
  }
  for i = 0; i < lower.length(); i = i + 1 {
    if lower[i] > upper[i] {
      raise @ml_spec.Param("ArbitraryOutlierCapper lower bound exceeds upper")
    }
  }
  { lower: lower.copy(), upper: upper.copy(), cols: cols.copy(), }
}

///|
pub impl @ml_spec.Transformer for ArbitraryOutlierCapper with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for ArbitraryOutlierCapper with fn transform(
  self,
  x,
) {
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.lower.length() {
    raise @ml_spec.Shape("ArbitraryOutlierCapper column count mismatch")
  }
  let out = Array::makei(n, i => {
    Array::makei(m, j => clamp_val(rows[i][j], self.lower[j], self.upper[j]))
  })
  @spec.from_rows(out)
}

///|
pub impl @spec.FrameTransformer for ArbitraryOutlierCapper with fn fit_df(
  self,
  _df,
  cols,
) {
  { lower: self.lower.copy(), upper: self.upper.copy(), cols: cols.copy(), }
}

///|
pub impl @spec.FrameTransformer for ArbitraryOutlierCapper with fn transform_df(
  self,
  df,
) {
  if self.cols.length() != self.lower.length() {
    raise @ml_spec.Shape("ArbitraryOutlierCapper column list mismatch")
  }
  let mut out = df
  for j = 0; j < self.cols.length(); j = j + 1 {
    let s = df.column(self.cols[j]) catch {
      e => raise @ml_spec.Data(e.message())
    }
    let vals = Array::makei(s.len(), r => {
      clamp_val(s.get(r).as_f64().unwrap_or(0.0), self.lower[j], self.upper[j])
    })
    out = out.with_column(@col.Series::from_f64(self.cols[j], vals)) catch {
      e => raise @ml_spec.Data(e.message())
    }
  }
  out
}

///|
pub impl @pipe.FrameTransform for ArbitraryOutlierCapper with fn transform_frame(
  self,
  df,
) {
  @spec.FrameTransformer::transform_df(self, df) catch {
    e => raise @col.Broken(e.message())
  }
}

///|
pub impl @ml_spec.AotCompilable for ArbitraryOutlierCapper with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let body = "let lo : Array[Double] = " +
    @spec.fmt_f64_array(self.lower) +
    "\n  let hi : Array[Double] = " +
    @spec.fmt_f64_array(self.upper) +
    "\n  let mut acc = 0.0\n  for i = 0; i < lo.length() && i < x.length(); i = i + 1 {\n    let v = if x[i] < lo[i] { lo[i] } else if x[i] > hi[i] { hi[i] } else { x[i] }\n    acc = acc + v\n  }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}
