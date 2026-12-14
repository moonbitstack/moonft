///|
/// One-hot encoder for integer-coded `NDArray` columns and string/categorical `DataFrame` columns.
pub struct OneHotEncoder {
  drop_first : Bool
  handle_unknown_ignore : Bool
  categories : Array[Array[Double]]
  df_categories : Map[String, Array[String]]
  df_cols : Array[String]
  fitted : Bool
}

///|
pub fn OneHotEncoder::new(
  drop_first~ : Bool = false,
  handle_unknown_ignore~ : Bool = true,
) -> OneHotEncoder {
  {
    drop_first,
    handle_unknown_ignore,
    categories: [],
    df_categories: Map([]),
    df_cols: [],
    fitted: false,
  }
}

///|
pub fn OneHotEncoder::categories(self : OneHotEncoder) -> Array[Array[Double]] {
  self.categories.copy()
}

///|
pub impl @ml_spec.Transformer for OneHotEncoder with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let cats : Array[Array[Double]] = []
  for j = 0; j < m; j = j + 1 {
    let seen : Map[String, Double] = Map([])
    let vals : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      let v = rows[i][j]
      if !v.is_nan() {
        let k = "\{v}"
        if !seen.contains(k) {
          seen[k] = v
          vals.push(v)
        }
      }
    }
    vals.sort()
    cats.push(vals)
  }
  {
    drop_first: self.drop_first,
    handle_unknown_ignore: self.handle_unknown_ignore,
    categories: cats,
    df_categories: Map([]),
    df_cols: [],
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for OneHotEncoder with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("OneHotEncoder is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.categories.length() {
    raise @ml_spec.Shape("OneHotEncoder column count mismatch")
  }
  let out : Array[Array[Double]] = []
  let start_idx = if self.drop_first { 1 } else { 0 }
  for i = 0; i < n; i = i + 1 {
    let row : Array[Double] = []
    for j = 0; j < m; j = j + 1 {
      let cats = self.categories[j]
      let mut found = false
      for c = start_idx; c < cats.length(); c = c + 1 {
        if (rows[i][j] - cats[c]).abs() < 1.0e-12 {
          row.push(1.0)
          found = true
        } else {
          row.push(0.0)
        }
      }
      if !found && self.drop_first && cats.length() > 0 {
        if (rows[i][j] - cats[0]).abs() < 1.0e-12 {
          found = true
        }
      }
      if !found && !self.handle_unknown_ignore {
        raise @ml_spec.Data("unknown category encountered in OneHotEncoder")
      }
    }
    out.push(row)
  }
  @spec.from_rows(out)
}

///|
pub impl @spec.FrameTransformer for OneHotEncoder with fn fit_df(self, df, cols) {
  let df_cats : Map[String, Array[String]] = Map([])
  for cname in cols {
    let s = df.column(cname) catch {
      _ => raise @ml_spec.Data("missing column \{cname}")
    }
    let seen : Map[String, Bool] = Map([])
    let vals : Array[String] = []
    for r = 0; r < s.len(); r = r + 1 {
      let key = s.get(r).to_display()
      if !seen.contains(key) {
        seen[key] = true
        vals.push(key)
      }
    }
    vals.sort()
    df_cats[cname] = vals
  }
  {
    drop_first: self.drop_first,
    handle_unknown_ignore: self.handle_unknown_ignore,
    categories: [],
    df_categories: df_cats,
    df_cols: cols.copy(),
    fitted: true,
  }
}

///|
pub impl @spec.FrameTransformer for OneHotEncoder with fn transform_df(self, df) {
  if !self.fitted {
    raise @ml_spec.NotFitted("OneHotEncoder is not fitted")
  }
  let mut out = df
  let start_idx = if self.drop_first { 1 } else { 0 }
  for cname in self.df_cols {
    let s = df.column(cname) catch {
      _ => raise @ml_spec.Data("missing column \{cname}")
    }
    let cats = self.df_categories[cname]
    for c = start_idx; c < cats.length(); c = c + 1 {
      let cat = cats[c]
      let col_vals : Array[Double] = []
      for r = 0; r < s.len(); r = r + 1 {
        col_vals.push(if s.get(r).to_display() == cat { 1.0 } else { 0.0 })
      }
      out = out.with_column(@col.Series::from_f64("\{cname}_\{cat}", col_vals)) catch {
        _ => raise @ml_spec.Data("failed to add column \{cname}_\{cat}")
      }
    }
  }
  out
}

///|
/// Ordinal integer encoder (`0, 1, ..., K-1`; `-1.0` for unknown).
pub struct OrdinalEncoder {
  categories : Array[Array[Double]]
  fitted : Bool
}

///|
pub fn OrdinalEncoder::new() -> OrdinalEncoder {
  { categories: [], fitted: false, }
}

///|
pub impl @ml_spec.Transformer for OrdinalEncoder with fn fit(_self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let cats : Array[Array[Double]] = []
  for j = 0; j < m; j = j + 1 {
    let seen : Map[String, Double] = Map([])
    let vals : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      let v = rows[i][j]
      let k = "\{v}"
      if !seen.contains(k) {
        seen[k] = v
        vals.push(v)
      }
    }
    vals.sort()
    cats.push(vals)
  }
  { categories: cats, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for OrdinalEncoder with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("OrdinalEncoder is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      let cats = self.categories[j]
      let mut idx = -1.0
      for c = 0; c < cats.length(); c = c + 1 {
        if (rows[i][j] - cats[c]).abs() < 1.0e-12 {
          idx = c.to_double()
          break
        }
      }
      rows[i][j] = idx
    }
  }
  @spec.from_rows(rows)
}

///|
/// Smoothed target encoder `(sum_y + smoothing * global_mean) / (count + smoothing)`.
pub struct TargetEncoder {
  smoothing : Double
  global_mean : Double
  mapping : Map[String, Double]
}

///|
pub fn TargetEncoder::new(smoothing~ : Double = 10.0) -> TargetEncoder {
  { smoothing, global_mean: 0.0, mapping: Map([]), }
}

///|
pub fn TargetEncoder::fit(
  self : TargetEncoder,
  cats : Array[String],
  y : Array[Double],
) -> TargetEncoder raise @ml_spec.Refused {
  if cats.length() != y.length() || cats.length() == 0 {
    raise @ml_spec.Shape("TargetEncoder input length mismatch")
  }
  let mut gsum = 0.0
  for v in y {
    gsum = gsum + v
  }
  let gmean = gsum / y.length().to_double()
  let sums : Map[String, Double] = Map([])
  let cnts : Map[String, Int32] = Map([])
  for i = 0; i < cats.length(); i = i + 1 {
    let k = cats[i]
    sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
    cnts[k] = cnts.get(k).unwrap_or(0) + 1
  }
  let mp : Map[String, Double] = Map([])
  for k, s in sums {
    let n = cnts[k].to_double()
    mp[k] = (s + self.smoothing * gmean) / (n + self.smoothing)
  }
  { smoothing: self.smoothing, global_mean: gmean, mapping: mp, }
}

///|
pub fn TargetEncoder::transform(
  self : TargetEncoder,
  cats : Array[String],
) -> Array[Double] {
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
/// Weight-of-Evidence (`ln(%non_events / %events)`) and Information Value encoder for binary targets.
pub struct WoeEncoder {
  reg : Double
  woe : Map[String, Double]
  iv : Double
}

///|
pub fn WoeEncoder::new(reg~ : Double = 0.5) -> WoeEncoder {
  { reg, woe: Map([]), iv: 0.0, }
}

///|
pub fn WoeEncoder::information_value(self : WoeEncoder) -> Double {
  self.iv
}

///|
pub fn WoeEncoder::fit(
  self : WoeEncoder,
  cats : Array[String],
  y_binary : Array[Int32],
) -> WoeEncoder raise @ml_spec.Refused {
  if cats.length() != y_binary.length() || cats.length() == 0 {
    raise @ml_spec.Shape("WoeEncoder length mismatch")
  }
  let pos : Map[String, Double] = Map([])
  let neg : Map[String, Double] = Map([])
  let mut tot_pos = 0.0
  let mut tot_neg = 0.0
  for i = 0; i < cats.length(); i = i + 1 {
    let k = cats[i]
    if y_binary[i] > 0 {
      pos[k] = pos.get(k).unwrap_or(0.0) + 1.0
      tot_pos = tot_pos + 1.0
    } else {
      neg[k] = neg.get(k).unwrap_or(0.0) + 1.0
      tot_neg = tot_neg + 1.0
    }
  }
  let woe_map : Map[String, Double] = Map([])
  let mut iv = 0.0
  let seen : Map[String, Bool] = Map([])
  for k in cats {
    if !seen.contains(k) {
      seen[k] = true
      let p_pos = (pos.get(k).unwrap_or(0.0) + self.reg) / (tot_pos + self.reg)
      let p_neg = (neg.get(k).unwrap_or(0.0) + self.reg) / (tot_neg + self.reg)
      let w = @math.ln(p_pos / p_neg)
      woe_map[k] = w
      iv = iv + (p_pos - p_neg) * w
    }
  }
  { reg: self.reg, woe: woe_map, iv, }
}

///|
pub fn WoeEncoder::transform(
  self : WoeEncoder,
  cats : Array[String],
) -> Array[Double] {
  let out : Array[Double] = []
  for c in cats {
    out.push(self.woe.get(c).unwrap_or(0.0))
  }
  out
}

///|
/// Ordered CatBoost target encoder eliminating target leakage on training rows.
pub struct CatBoostEncoder {
  prior_weight : Double
}

///|
pub fn CatBoostEncoder::new(prior_weight~ : Double = 1.0) -> CatBoostEncoder {
  { prior_weight, }
}

///|
pub fn CatBoostEncoder::fit_transform_ordered(
  self : CatBoostEncoder,
  cats : Array[String],
  y : Array[Double],
) -> Array[Double] raise @ml_spec.Refused {
  if cats.length() != y.length() || cats.length() == 0 {
    raise @ml_spec.Shape("CatBoostEncoder length mismatch")
  }
  let mut gsum = 0.0
  for v in y {
    gsum = gsum + v
  }
  let prior = gsum / y.length().to_double()
  let cum_sum : Map[String, Double] = Map([])
  let cum_cnt : Map[String, Double] = Map([])
  let out : Array[Double] = []
  for i = 0; i < cats.length(); i = i + 1 {
    let k = cats[i]
    let s = cum_sum.get(k).unwrap_or(0.0)
    let c = cum_cnt.get(k).unwrap_or(0.0)
    out.push((s + self.prior_weight * prior) / (c + self.prior_weight))
    cum_sum[k] = s + y[i]
    cum_cnt[k] = c + 1.0
  }
  out
}

///|
/// Signed feature-hashing encoder projecting arbitrary categories into `n_components` columns.
pub struct HashingEncoder {
  n_components : Int32
}

///|
pub fn HashingEncoder::new(
  n_components~ : Int32 = 8,
) -> HashingEncoder raise @ml_spec.Refused {
  if n_components <= 0 {
    raise @ml_spec.Param("n_components must be positive")
  }
  { n_components, }
}

///|
fn fnv1a_hash(s : String) -> UInt64 {
  let mut h = 14695981039346656037UL
  for ch in s {
    h = h ^ ch.to_int().to_int64().reinterpret_as_uint64()
    h = h * 1099511628211UL
  }
  h
}

///|
pub fn HashingEncoder::transform_strings(
  self : HashingEncoder,
  cats : Array[String],
) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  let nc = self.n_components.to_int64().reinterpret_as_uint64()
  for c in cats {
    let row = Array::make(self.n_components, 0.0)
    let h = fnv1a_hash(c)
    let bucket = (h % nc).to_int()
    let sign = if ((h >> 63) & 1UL) == 0UL { 1.0 } else { -1.0 }
    row[bucket] = sign
    out.push(row)
  }
  out
}

///|
pub impl @ml_spec.Transformer for HashingEncoder with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for HashingEncoder with fn transform(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let out : Array[Array[Double]] = []
  let nc = self.n_components.to_int64().reinterpret_as_uint64()
  for i = 0; i < n; i = i + 1 {
    let row = Array::make(self.n_components, 0.0)
    for j = 0; j < m; j = j + 1 {
      let h = fnv1a_hash("\{j}:\{rows[i][j]}")
      let bucket = (h % nc).to_int()
      let sign = if ((h >> 63) & 1UL) == 0UL { 1.0 } else { -1.0 }
      row[bucket] = row[bucket] + sign
    }
    out.push(row)
  }
  @spec.from_rows(out)
}
