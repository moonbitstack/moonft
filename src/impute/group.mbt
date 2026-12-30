///|
/// Group-conditional imputer filling missing values using per-group mean, median, or constant.
pub struct GroupImputer {
  group_col : String
  strategy : @ml_prep.ImputeStrategy
  target_cols : Array[String]
  group_stats : Map[String, Map[String, Double]]
  global_stats : Map[String, Double]
  fitted : Bool
}

///|
pub fn GroupImputer::new(
  group_col~ : String,
  strategy~ : @ml_prep.ImputeStrategy = Mean,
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
fn compute_stat(
  vals : Array[Double],
  strategy : @ml_prep.ImputeStrategy,
) -> Double {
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
/// Sequential time-series imputer (`ForwardFill`, `BackwardFill`, `LinearInterp`) with optional `max_gap`.
pub struct TimeSeriesImputer {
  mode : TimeSeriesFillMode
  cols : Array[String]
  max_gap : Int32?
}

///|
pub fn TimeSeriesImputer::new(
  mode~ : TimeSeriesFillMode = ForwardFill,
  cols~ : Array[String] = [],
  max_gap? : Int32,
) -> TimeSeriesImputer {
  { mode, cols: cols.copy(), max_gap, }
}

///|
fn fill_series_1d(
  vals : Array[Double],
  mode : TimeSeriesFillMode,
  max_gap : Int32?,
) -> Array[Double] {
  let n = vals.length()
  let out = vals.copy()
  match mode {
    ForwardFill => {
      let mut last = 0.0
      let mut seen = false
      let mut gap = 0
      for i = 0; i < n; i = i + 1 {
        if out[i].is_nan() {
          gap = gap + 1
          let ok = match max_gap {
            Some(mg) => gap <= mg
            None => true
          }
          if seen && ok {
            out[i] = last
          }
        } else {
          last = out[i]
          seen = true
          gap = 0
        }
      }
      if max_gap is None {
        let mut next_val = 0.0
        let mut has_next = false
        for i = n - 1; i >= 0; i = i - 1 {
          if out[i].is_nan() {
            out[i] = if has_next { next_val } else { 0.0 }
          } else {
            next_val = out[i]
            has_next = true
          }
        }
      }
    }
    BackwardFill => {
      let mut next_val = 0.0
      let mut has_next = false
      let mut gap = 0
      for i = n - 1; i >= 0; i = i - 1 {
        if out[i].is_nan() {
          gap = gap + 1
          let ok = match max_gap {
            Some(mg) => gap <= mg
            None => true
          }
          if has_next && ok {
            out[i] = next_val
          }
        } else {
          next_val = out[i]
          has_next = true
          gap = 0
        }
      }
      if max_gap is None {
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
        let gap_len = right - i
        let ok = match max_gap {
          Some(mg) => gap_len <= mg
          None => true
        }
        if ok {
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
          } else if max_gap is None {
            for k = i; k < right; k = k + 1 {
              out[k] = 0.0
            }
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
  let out : Array[Array[Double]] = Array::makei(n, _ => Array::make(m, 0.0))
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = Array::makei(n, i => rows[i][j])
    let filled = fill_series_1d(col, self.mode, self.max_gap)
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
      let filled = fill_series_1d(raw, self.mode, self.max_gap)
      out = out.with_column(@col.Series::from_f64(cname, filled))
    }
  }
  out
}
