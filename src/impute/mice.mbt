///|
/// Pluggable chained-equations imputer cycling over missing columns using any `@moonml/spec.Regressor`.
pub struct MiceImputer[R] {
  max_iter : Int32
  tol : Double
  make_reg : () -> R
  means : Array[Double]
  fitted_regs : Array[(Int32, R)]
  fitted : Bool
}

///|
pub fn[R] MiceImputer::new(
  make_reg : () -> R,
  max_iter~ : Int32 = 10,
  tol~ : Double = 1.0e-4,
) -> MiceImputer[R] raise @ml_spec.Refused {
  if max_iter <= 0 {
    raise @ml_spec.Param("MiceImputer max_iter must be positive")
  }
  { max_iter, tol, make_reg, means: [], fitted_regs: [], fitted: false, }
}

///|
fn extract_other_cols(
  rows : Array[Array[Double]],
  row_indices : Array[Int32],
  skip_col : Int32,
  m : Int32,
) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  for r in row_indices {
    let feat : Array[Double] = []
    for j = 0; j < m; j = j + 1 {
      if j != skip_col {
        feat.push(rows[r][j])
      }
    }
    out.push(feat)
  }
  out
}

///|
fn compute_col_means(
  rows : Array[Array[Double]],
  n : Int32,
  m : Int32,
) -> Array[Double] {
  let means = Array::make(m, 0.0)
  for j = 0; j < m; j = j + 1 {
    let mut s = 0.0
    let mut c = 0
    for i = 0; i < n; i = i + 1 {
      let v = rows[i][j]
      if !v.is_nan() {
        s = s + v
        c = c + 1
      }
    }
    means[j] = if c > 0 { s / c.to_double() } else { 0.0 }
  }
  means
}

///|
pub impl[R : @ml_spec.Regressor] @ml_spec.Transformer for MiceImputer[R] with fn fit(
  self,
  x,
) {
  let (n, m, rows) = @spec.to_rows(x)
  let means = compute_col_means(rows, n, m)
  let missing : Array[Array[Bool]] = []
  let work : Array[Array[Double]] = []
  let obs_rows : Array[Array[Int32]] = []
  let mis_rows : Array[Array[Int32]] = []
  for j = 0; j < m; j = j + 1 {
    obs_rows.push([])
    mis_rows.push([])
  }
  for i = 0; i < n; i = i + 1 {
    let mrow = Array::make(m, false)
    let wrow = Array::make(m, 0.0)
    for j = 0; j < m; j = j + 1 {
      if rows[i][j].is_nan() {
        mrow[j] = true
        wrow[j] = means[j]
        mis_rows[j].push(i)
      } else {
        wrow[j] = rows[i][j]
        obs_rows[j].push(i)
      }
    }
    missing.push(mrow)
    work.push(wrow)
  }
  let mut regs : Array[(Int32, R)] = []
  if m >= 2 {
    for _iter = 0; _iter < self.max_iter; _iter = _iter + 1 {
      let mut max_delta = 0.0
      let next_regs : Array[(Int32, R)] = []
      for j = 0; j < m; j = j + 1 {
        if obs_rows[j].length() < 2 {
          continue
        }
        let x_obs = @spec.from_rows(extract_other_cols(work, obs_rows[j], j, m))
        let y_obs : Array[Double] = []
        for r in obs_rows[j] {
          y_obs.push(work[r][j])
        }
        let reg = @ml_spec.Regressor::fit((self.make_reg)(), x_obs, y_obs)
        if mis_rows[j].length() > 0 {
          let x_mis = @spec.from_rows(
            extract_other_cols(work, mis_rows[j], j, m),
          )
          let preds = @ml_spec.Regressor::predict(reg, x_mis)
          for k = 0; k < mis_rows[j].length(); k = k + 1 {
            let r = mis_rows[j][k]
            let prev = work[r][j]
            let p = preds[k]
            let delta = (p - prev).abs()
            if delta > max_delta {
              max_delta = delta
            }
            work[r][j] = p
          }
        }
        next_regs.push((j, reg))
      }
      regs = next_regs
      if max_delta < self.tol {
        break
      }
    }
  }
  {
    max_iter: self.max_iter,
    tol: self.tol,
    make_reg: self.make_reg,
    means,
    fitted_regs: regs,
    fitted: true,
  }
}

///|
pub impl[R : @ml_spec.Regressor] @ml_spec.Transformer for MiceImputer[R] with fn transform(
  self,
  x,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("MiceImputer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.means.length() {
    raise @ml_spec.Shape("MiceImputer column count mismatch")
  }
  let work : Array[Array[Double]] = []
  let mis_rows : Array[Array[Int32]] = []
  for j = 0; j < m; j = j + 1 {
    mis_rows.push([])
  }
  for i = 0; i < n; i = i + 1 {
    let wrow = Array::make(m, 0.0)
    for j = 0; j < m; j = j + 1 {
      if rows[i][j].is_nan() {
        wrow[j] = self.means[j]
        mis_rows[j].push(i)
      } else {
        wrow[j] = rows[i][j]
      }
    }
    work.push(wrow)
  }
  for pair in self.fitted_regs {
    let (j, reg) = pair
    if mis_rows[j].length() > 0 {
      let x_mis = @spec.from_rows(extract_other_cols(work, mis_rows[j], j, m))
      let preds = @ml_spec.Regressor::predict(reg, x_mis)
      for k = 0; k < mis_rows[j].length(); k = k + 1 {
        work[mis_rows[j][k]][j] = preds[k]
      }
    }
  }
  @spec.from_rows(work)
}

///|
/// Group-conditional imputer filling missing values using per-group mean or median.
pub struct GroupImputer {
  group_col : String
  strategy : ImputeStrategy
  target_cols : Array[String]
  group_stats : Map[String, Map[String, Double]]
  global_stats : Map[String, Double]
  fitted : Bool
}

///|
pub fn GroupImputer::new(
  group_col~ : String,
  strategy~ : ImputeStrategy = Mean,
) -> GroupImputer {
  {
    group_col,
    strategy,
    target_cols: [],
    group_stats: Map([]),
    global_stats: Map([]),
    fitted: false,
  }
}

///|
fn compute_stat(vals : Array[Double], strategy : ImputeStrategy) -> Double {
  if vals.length() == 0 {
    return 0.0
  }
  match strategy {
    Constant(c) => c
    Mean => {
      let mut s = 0.0
      for v in vals {
        s = s + v
      }
      s / vals.length().to_double()
    }
    Median => @spec.median_sorted(@spec.sorted_floats(vals))
    MostFrequent => most_frequent(vals)
  }
}

///|
pub impl @spec.FrameTransformer for GroupImputer with fn fit_df(self, df, cols) {
  let gcol = df.column(self.group_col) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let gstats : Map[String, Map[String, Double]] = Map([])
  let glob : Map[String, Double] = Map([])
  for cname in cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let all_vals : Array[Double] = []
    let by_grp : Map[String, Array[Double]] = Map([])
    for r = 0; r < df.height(); r = r + 1 {
      let g = gcol.get(r).to_display()
      match s.get(r).as_f64() {
        Some(v) if !v.is_nan() => {
          all_vals.push(v)
          match by_grp.get(g) {
            Some(arr) => arr.push(v)
            None => by_grp[g] = [v]
          }
        }
        _ => ()
      }
    }
    glob[cname] = compute_stat(all_vals, self.strategy)
    let per_g : Map[String, Double] = Map([])
    for kv in by_grp {
      per_g[kv.0] = compute_stat(kv.1, self.strategy)
    }
    gstats[cname] = per_g
  }
  {
    group_col: self.group_col,
    strategy: self.strategy,
    target_cols: cols.copy(),
    group_stats: gstats,
    global_stats: glob,
    fitted: true,
  }
}

///|
pub impl @spec.FrameTransformer for GroupImputer with fn transform_df(self, df) {
  if !self.fitted {
    raise @ml_spec.NotFitted("GroupImputer is not fitted")
  }
  let gcol = df.column(self.group_col) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let mut out = df
  for cname in self.target_cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let per_g = self.group_stats.get(cname).unwrap_or(Map([]))
    let gdef = self.global_stats.get(cname).unwrap_or(0.0)
    let vals : Array[Double] = []
    for r = 0; r < df.height(); r = r + 1 {
      match s.get(r).as_f64() {
        Some(v) if !v.is_nan() => vals.push(v)
        _ => {
          let g = gcol.get(r).to_display()
          vals.push(per_g.get(g).unwrap_or(gdef))
        }
      }
    }
    out = out.with_column(@col.Series::from_f64(cname, vals)) catch {
      e => raise @ml_spec.Data(e.message())
    }
  }
  out
}

///|
pub impl @pipe.FrameTransform for GroupImputer with fn transform_frame(self, df) {
  @spec.FrameTransformer::transform_df(self, df) catch {
    e => raise @col.Broken(e.message())
  }
}

///|
pub(all) enum TimeSeriesFillMode {
  ForwardFill
  BackwardFill
  LinearInterp
}

///|
/// Sequential time-series imputer (`ForwardFill`, `BackwardFill`, `LinearInterp`).
pub struct TimeSeriesImputer {
  mode : TimeSeriesFillMode
  cols : Array[String]
}

///|
pub fn TimeSeriesImputer::new(
  mode~ : TimeSeriesFillMode = ForwardFill,
  cols~ : Array[String] = [],
) -> TimeSeriesImputer {
  { mode, cols: cols.copy(), }
}

///|
fn fill_series_1d(
  vals : Array[Double],
  mode : TimeSeriesFillMode,
) -> Array[Double] {
  let n = vals.length()
  let out = vals.copy()
  match mode {
    ForwardFill => {
      let mut last = 0.0
      let mut seen = false
      for i = 0; i < n; i = i + 1 {
        if out[i].is_nan() {
          if seen {
            out[i] = last
          }
        } else {
          last = out[i]
          seen = true
        }
      }
      // Backfill leading NaNs if any
      let mut next_val = 0.0
      let mut has_next = false
      for i = n - 1; i >= 0; i = i - 1 {
        if out[i].is_nan() {
          if has_next {
            out[i] = next_val
          } else {
            out[i] = 0.0
          }
        } else {
          next_val = out[i]
          has_next = true
        }
      }
    }
    BackwardFill => {
      let mut next_val = 0.0
      let mut has_next = false
      for i = n - 1; i >= 0; i = i - 1 {
        if out[i].is_nan() {
          if has_next {
            out[i] = next_val
          }
        } else {
          next_val = out[i]
          has_next = true
        }
      }
      let mut last = 0.0
      let mut seen = false
      for i = 0; i < n; i = i + 1 {
        if out[i].is_nan() {
          out[i] = if seen { last } else { 0.0 }
        } else {
          last = out[i]
          seen = true
        }
      }
    }
    LinearInterp => {
      let mut i = 0
      while i < n {
        if !out[i].is_nan() {
          i = i + 1
          continue
        }
        let left = i - 1
        let mut right = i
        while right < n && out[right].is_nan() {
          right = right + 1
        }
        if left >= 0 && right < n {
          let span = (right - left).to_double()
          for k = i; k < right; k = k + 1 {
            let t = (k - left).to_double() / span
            out[k] = out[left] * (1.0 - t) + out[right] * t
          }
        } else if left >= 0 {
          for k = i; k < right; k = k + 1 {
            out[k] = out[left]
          }
        } else if right < n {
          for k = i; k < right; k = k + 1 {
            out[k] = out[right]
          }
        } else {
          for k = i; k < right; k = k + 1 {
            out[k] = 0.0
          }
        }
        i = right
      }
    }
  }
  out
}

///|
pub impl @ml_spec.Transformer for TimeSeriesImputer with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for TimeSeriesImputer with fn transform(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    out.push(Array::make(m, 0.0))
  }
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    let filled = fill_series_1d(col, self.mode)
    for i = 0; i < n; i = i + 1 {
      out[i][j] = filled[i]
    }
  }
  @spec.from_rows(out)
}

///|
pub impl @pipe.FrameTransform for TimeSeriesImputer with fn transform_frame(
  self,
  df,
) {
  let target_cols = if self.cols.length() > 0 {
    self.cols
  } else {
    df.column_names()
  }
  let mut out = df
  for cname in target_cols {
    let s = df.column(cname)
    let raw : Array[Double] = []
    let mut is_num = false
    for r = 0; r < s.len(); r = r + 1 {
      match s.get(r).as_f64() {
        Some(v) => {
          raw.push(v)
          is_num = true
        }
        None => raw.push(0.0 / 0.0)
      }
    }
    if is_num {
      let filled = fill_series_1d(raw, self.mode)
      out = out.with_column(@col.Series::from_f64(cname, filled))
    }
  }
  out
}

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
) -> Winsorizer raise @ml_spec.Refused {
  if fold < 0.0 {
    raise @ml_spec.Param("Winsorizer fold must be non-negative")
  }
  {
    capping_method,
    tail,
    fold,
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
  let _ = self.fitted
  input_names.copy()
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
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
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
    let row = Array::make(m, 0.0)
    for j = 0; j < m; j = j + 1 {
      row[j] = clamp_val(rows[i][j], self.lower[j], self.upper[j])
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
    for r = 0; r < s.len(); r = r + 1 {
      let v = s.get(r).as_f64().unwrap_or(0.0)
      vals.push(clamp_val(v, lo, hi))
    }
    out = out.with_column(@col.Series::from_f64(cname, vals)) catch {
      e => raise @ml_spec.Data(e.message())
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
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row = Array::make(m, 0.0)
    for j = 0; j < m; j = j + 1 {
      row[j] = clamp_val(rows[i][j], self.lower[j], self.upper[j])
    }
    out.push(row)
  }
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
    let cname = self.cols[j]
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let lo = self.lower[j]
    let hi = self.upper[j]
    let vals : Array[Double] = []
    for r = 0; r < s.len(); r = r + 1 {
      vals.push(clamp_val(s.get(r).as_f64().unwrap_or(0.0), lo, hi))
    }
    out = out.with_column(@col.Series::from_f64(cname, vals)) catch {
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
