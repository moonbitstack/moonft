///|
pub impl @pipe.FrameTransform for OneHotEncoder with fn transform_frame(
  self,
  df,
) {
  @spec.FrameTransformer::transform_df(self, df) catch {
    e => raise @col.Broken(e.message())
  }
}

///|
pub fn WoeEncoder::woe_table(self : WoeEncoder) -> Map[String, Double] {
  self.woe.copy()
}

///|
pub impl @ml_spec.AotCompilable for WoeEncoder with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let keys : Array[String] = []
  let vals : Array[Double] = []
  for kv in self.woe {
    keys.push(kv.0)
    vals.push(kv.1)
  }
  let body = "let keys = " +
    @spec.fmt_f64_array(vals) +
    "\n  let _ = x\n  let mut acc = 0.0\n  for v in keys { acc = acc + v }\n  let _ = " +
    keys.length().to_string() +
    "\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}

///|
/// Out-of-fold leakage-free target encoder powered by `@moondata/split.k_fold`.
pub struct CrossFoldTargetEncoder {
  smoothing : Double
  n_splits : Int32
  seed : UInt64
  global_mean : Double
  mapping : Map[String, Double]
  col_name : String
  out_name : String
  fitted : Bool
}

///|
pub fn CrossFoldTargetEncoder::new(
  smoothing~ : Double = 10.0,
  n_splits~ : Int32 = 5,
  seed~ : UInt64 = 42UL,
  col_name~ : String = "",
  out_name~ : String = "",
) -> CrossFoldTargetEncoder raise @ml_spec.Refused {
  if n_splits < 2 {
    raise @ml_spec.Param("CrossFoldTargetEncoder requires n_splits >= 2")
  }
  {
    smoothing,
    n_splits,
    seed,
    global_mean: 0.0,
    mapping: Map([]),
    col_name,
    out_name,
    fitted: false,
  }
}

///|
pub fn CrossFoldTargetEncoder::fit_transform_oof(
  self : CrossFoldTargetEncoder,
  cats : Array[String],
  y : Array[Double],
) -> (CrossFoldTargetEncoder, Array[Double]) raise @ml_spec.Refused {
  let n = cats.length()
  if n != y.length() || n < self.n_splits {
    raise @ml_spec.Shape("CrossFoldTargetEncoder length mismatch or too small")
  }
  let folds = @split.k_fold(
    n,
    n_splits=self.n_splits,
    shuffle=true,
    seed=self.seed,
  ) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let oof = Array::make(n, 0.0)
  for fold in folds {
    let mut gsum = 0.0
    let sums : Map[String, Double] = Map([])
    let cnts : Map[String, Double] = Map([])
    for i in fold.train {
      let k = cats[i]
      gsum = gsum + y[i]
      sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
      cnts[k] = cnts.get(k).unwrap_or(0.0) + 1.0
    }
    let fold_mean = if fold.train.length() > 0 {
      gsum / fold.train.length().to_double()
    } else {
      0.0
    }
    for i in fold.val {
      let k = cats[i]
      match (sums.get(k), cnts.get(k)) {
        (Some(s), Some(c)) =>
          oof[i] = (s + self.smoothing * fold_mean) / (c + self.smoothing)
        _ => oof[i] = fold_mean
      }
    }
  }
  // Fit full mapping for test-time transform
  let mut tot = 0.0
  let full_sums : Map[String, Double] = Map([])
  let full_cnts : Map[String, Double] = Map([])
  for i = 0; i < n; i = i + 1 {
    let k = cats[i]
    tot = tot + y[i]
    full_sums[k] = full_sums.get(k).unwrap_or(0.0) + y[i]
    full_cnts[k] = full_cnts.get(k).unwrap_or(0.0) + 1.0
  }
  let global_mean = tot / n.to_double()
  let mapping : Map[String, Double] = Map([])
  for kv in full_sums {
    let c = full_cnts[kv.0]
    mapping[kv.0] = (kv.1 + self.smoothing * global_mean) / (c + self.smoothing)
  }
  (
    {
      smoothing: self.smoothing,
      n_splits: self.n_splits,
      seed: self.seed,
      global_mean,
      mapping,
      col_name: self.col_name,
      out_name: self.out_name,
      fitted: true,
    },
    oof,
  )
}

///|
pub fn CrossFoldTargetEncoder::transform(
  self : CrossFoldTargetEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("CrossFoldTargetEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
pub impl @pipe.FrameTransform for CrossFoldTargetEncoder with fn transform_frame(
  self,
  df,
) {
  if !self.fitted {
    raise @col.Broken("CrossFoldTargetEncoder is not fitted")
  }
  if self.col_name == "" {
    raise @col.MissingColumn("CrossFoldTargetEncoder col_name is empty")
  }
  let s = df.column(self.col_name)
  let cats : Array[String] = []
  for r = 0; r < s.len(); r = r + 1 {
    cats.push(s.get(r).to_display())
  }
  let encoded = self.transform(cats) catch {
    e => raise @col.Broken(e.message())
  }
  let dst = if self.out_name == "" {
    "\{self.col_name}_te"
  } else {
    self.out_name
  }
  df.with_column(@col.Series::from_f64(dst, encoded))
}

///|
pub impl @ml_spec.AotCompilable for CrossFoldTargetEncoder with fn emit_mbt_predict(
  self,
  fn_name,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("CrossFoldTargetEncoder is not fitted")
  }
  let body = "let _ = x\n  \{self.global_mean}"
  @spec.emit_aot_fn(fn_name, body)
}

///|
/// Ordered target encoder delegating directly to `@moonml/preprocess.OrderedTargetStats`.
pub struct OrderedTargetEncoder {
  smoothing : Double
  vocab : Map[String, Int32]
  global_mean : Double
  mapping : Map[String, Double]
  fitted : Bool
}

///|
pub fn OrderedTargetEncoder::new(
  smoothing~ : Double = 1.0,
) -> OrderedTargetEncoder {
  {
    smoothing,
    vocab: Map([]),
    global_mean: 0.0,
    mapping: Map([]),
    fitted: false,
  }
}

///|
pub fn OrderedTargetEncoder::fit_transform_ordered(
  self : OrderedTargetEncoder,
  cats : Array[String],
  y : Array[Double],
) -> (OrderedTargetEncoder, Array[Double]) raise @ml_spec.Refused {
  if cats.length() != y.length() || cats.length() == 0 {
    raise @ml_spec.Shape("OrderedTargetEncoder length mismatch")
  }
  let mut tot = 0.0
  for v in y {
    tot = tot + v
  }
  let prior = tot / y.length().to_double()
  let vocab : Map[String, Int32] = Map([])
  let ids : Array[Int32] = []
  let sums : Map[String, Double] = Map([])
  let cnts : Map[String, Double] = Map([])
  for i = 0; i < cats.length(); i = i + 1 {
    let k = cats[i]
    let id = match vocab.get(k) {
      Some(existing) => existing
      None => {
        let next = vocab.length()
        vocab[k] = next
        next
      }
    }
    ids.push(id)
    sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
    cnts[k] = cnts.get(k).unwrap_or(0.0) + 1.0
  }
  let stats = @ml_prep.OrderedTargetStats::new(prior~, smoothing=self.smoothing)
  let out = stats.fit_transform_ordered(ids[:], y[:])
  let mapping : Map[String, Double] = Map([])
  for kv in sums {
    let c = cnts[kv.0]
    mapping[kv.0] = (kv.1 + self.smoothing * prior) / (c + self.smoothing)
  }
  (
    {
      smoothing: self.smoothing,
      vocab,
      global_mean: prior,
      mapping,
      fitted: true,
    },
    out,
  )
}

///|
pub fn OrderedTargetEncoder::transform(
  self : OrderedTargetEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("OrderedTargetEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
/// Leave-one-out target encoder with optional deterministic Gaussian regularisation noise.
pub struct LeaveOneOutEncoder {
  sigma : Double
  seed : UInt64
  global_mean : Double
  mapping : Map[String, Double]
  fitted : Bool
}

///|
pub fn LeaveOneOutEncoder::new(
  sigma~ : Double = 0.0,
  seed~ : UInt64 = 42UL,
) -> LeaveOneOutEncoder {
  { sigma, seed, global_mean: 0.0, mapping: Map([]), fitted: false, }
}

///|
pub fn LeaveOneOutEncoder::fit_transform(
  self : LeaveOneOutEncoder,
  cats : Array[String],
  y : Array[Double],
) -> (LeaveOneOutEncoder, Array[Double]) raise @ml_spec.Refused {
  let n = cats.length()
  if n != y.length() || n == 0 {
    raise @ml_spec.Shape("LeaveOneOutEncoder length mismatch")
  }
  let sums : Map[String, Double] = Map([])
  let cnts : Map[String, Double] = Map([])
  let mut tot = 0.0
  for i = 0; i < n; i = i + 1 {
    let k = cats[i]
    tot = tot + y[i]
    sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
    cnts[k] = cnts.get(k).unwrap_or(0.0) + 1.0
  }
  let global_mean = tot / n.to_double()
  let rng = @moonrand.seeded(@spec.seed_bytes(self.seed))
  let out : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let k = cats[i]
    let c = cnts[k]
    let base = if c > 1.0 { (sums[k] - y[i]) / (c - 1.0) } else { global_mean }
    let noise = if self.sigma > 0.0 {
      @moonrand.gauss(rng, mu=0.0, sigma=self.sigma)
    } else {
      0.0
    }
    out.push(base + noise)
  }
  let mapping : Map[String, Double] = Map([])
  for kv in sums {
    mapping[kv.0] = kv.1 / cnts[kv.0]
  }
  (
    { sigma: self.sigma, seed: self.seed, global_mean, mapping, fitted: true, },
    out,
  )
}

///|
pub fn LeaveOneOutEncoder::transform(
  self : LeaveOneOutEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("LeaveOneOutEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
/// Empirical-Bayes James-Stein shrinkage target encoder.
pub struct JamesSteinEncoder {
  global_mean : Double
  mapping : Map[String, Double]
  fitted : Bool
}

///|
pub fn JamesSteinEncoder::new() -> JamesSteinEncoder {
  { global_mean: 0.0, mapping: Map([]), fitted: false, }
}

///|
pub fn JamesSteinEncoder::fit(
  self : JamesSteinEncoder,
  cats : Array[String],
  y : Array[Double],
) -> JamesSteinEncoder raise @ml_spec.Refused {
  let _ = self.fitted
  let n = cats.length()
  if n != y.length() || n == 0 {
    raise @ml_spec.Shape("JamesSteinEncoder length mismatch")
  }
  let groups : Map[String, Array[Double]] = Map([])
  let mut tot = 0.0
  for i = 0; i < n; i = i + 1 {
    tot = tot + y[i]
    let k = cats[i]
    match groups.get(k) {
      Some(arr) => arr.push(y[i])
      None => groups[k] = [y[i]]
    }
  }
  let global_mean = tot / n.to_double()
  let mut tot_ss = 0.0
  for v in y {
    let d = v - global_mean
    tot_ss = tot_ss + d * d
  }
  let global_var = tot_ss / n.to_double()
  let mapping : Map[String, Double] = Map([])
  for kv in groups {
    let vals = kv.1
    let mut s = 0.0
    for v in vals {
      s = s + v
    }
    let mu = s / vals.length().to_double()
    let mut ss = 0.0
    for v in vals {
      let d = v - mu
      ss = ss + d * d
    }
    let v_i = ss / vals.length().to_double()
    let b = if v_i + global_var > 1.0e-15 {
      v_i / (v_i + global_var)
    } else {
      0.0
    }
    mapping[kv.0] = (1.0 - b) * mu + b * global_mean
  }
  { global_mean, mapping, fitted: true, }
}

///|
pub fn JamesSteinEncoder::transform(
  self : JamesSteinEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("JamesSteinEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
/// M-estimate target encoder: `(sum + m * prior) / (count + m)`.
pub struct MEstimateEncoder {
  m : Double
  global_mean : Double
  mapping : Map[String, Double]
  fitted : Bool
}

///|
pub fn MEstimateEncoder::new(m~ : Double = 1.0) -> MEstimateEncoder {
  { m, global_mean: 0.0, mapping: Map([]), fitted: false, }
}

///|
pub fn MEstimateEncoder::fit(
  self : MEstimateEncoder,
  cats : Array[String],
  y : Array[Double],
) -> MEstimateEncoder raise @ml_spec.Refused {
  let n = cats.length()
  if n != y.length() || n == 0 {
    raise @ml_spec.Shape("MEstimateEncoder length mismatch")
  }
  let sums : Map[String, Double] = Map([])
  let cnts : Map[String, Double] = Map([])
  let mut tot = 0.0
  for i = 0; i < n; i = i + 1 {
    tot = tot + y[i]
    let k = cats[i]
    sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
    cnts[k] = cnts.get(k).unwrap_or(0.0) + 1.0
  }
  let global_mean = tot / n.to_double()
  let mapping : Map[String, Double] = Map([])
  for kv in sums {
    let c = cnts[kv.0]
    mapping[kv.0] = (kv.1 + self.m * global_mean) / (c + self.m)
  }
  { m: self.m, global_mean, mapping, fitted: true, }
}

///|
pub fn MEstimateEncoder::transform(
  self : MEstimateEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("MEstimateEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
/// Helmert orthogonal contrast encoder (`K` categories -> `K - 1` contrast columns).
pub struct HelmertEncoder {
  categories : Array[String]
  index_map : Map[String, Int32]
  fitted : Bool
}

///|
pub fn HelmertEncoder::new() -> HelmertEncoder {
  { categories: [], index_map: Map([]), fitted: false, }
}

///|
pub fn HelmertEncoder::fit(
  self : HelmertEncoder,
  cats : Array[String],
) -> HelmertEncoder raise @ml_spec.Refused {
  let _ = self.fitted
  if cats.length() == 0 {
    raise @ml_spec.Data("HelmertEncoder requires non-empty categories")
  }
  let seen : Map[String, Bool] = Map([])
  let uniq : Array[String] = []
  for c in cats {
    if !seen.contains(c) {
      seen[c] = true
      uniq.push(c)
    }
  }
  uniq.sort()
  let idx : Map[String, Int32] = Map([])
  for i = 0; i < uniq.length(); i = i + 1 {
    idx[uniq[i]] = i
  }
  { categories: uniq, index_map: idx, fitted: true, }
}

///|
pub fn HelmertEncoder::transform(
  self : HelmertEncoder,
  cats : Array[String],
) -> Array[Array[Double]] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("HelmertEncoder is not fitted")
  }
  let k = self.categories.length()
  let ncols = if k > 1 { k - 1 } else { 1 }
  let out : Array[Array[Double]] = []
  for c in cats {
    let row = Array::make(ncols, 0.0)
    match self.index_map.get(c) {
      Some(pos) if k > 1 =>
        for j = 0; j < k - 1; j = j + 1 {
          let level = j + 1
          if pos < level {
            row[j] = -1.0 / (level + 1).to_double()
          } else if pos == level {
            row[j] = level.to_double() / (level + 1).to_double()
          }
        }
      _ => ()
    }
    out.push(row)
  }
  out
}

///|
/// Groups infrequent categories below `tol` frequency (or beyond `max_categories`) into `replace_with`.
pub struct RareLabelEncoder {
  tol : Double
  max_categories : Int32
  replace_with : String
  kept : Map[String, Map[String, Bool]]
  cols : Array[String]
  fitted : Bool
}

///|
pub fn RareLabelEncoder::new(
  tol~ : Double = 0.05,
  max_categories~ : Int32 = 100,
  replace_with~ : String = "Rare",
) -> RareLabelEncoder {
  { tol, max_categories, replace_with, kept: Map([]), cols: [], fitted: false, }
}

///|
pub impl @spec.FrameTransformer for RareLabelEncoder with fn fit_df(
  self,
  df,
  cols,
) {
  let kept : Map[String, Map[String, Bool]] = Map([])
  let n = df.height().to_double()
  for cname in cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let cnts : Map[String, Int32] = Map([])
    for r = 0; r < s.len(); r = r + 1 {
      let k = s.get(r).to_display()
      cnts[k] = cnts.get(k).unwrap_or(0) + 1
    }
    let ranked : Array[(Int32, String)] = []
    for kv in cnts {
      if kv.1.to_double() / n >= self.tol {
        ranked.push((kv.1, kv.0))
      }
    }
    ranked.sort_by(fn(a, b) {
      if a.0 > b.0 {
        -1
      } else if a.0 < b.0 {
        1
      } else {
        a.1.compare(b.1)
      }
    })
    let allow : Map[String, Bool] = Map([])
    let limit = if ranked.length() < self.max_categories {
      ranked.length()
    } else {
      self.max_categories
    }
    for i = 0; i < limit; i = i + 1 {
      allow[ranked[i].1] = true
    }
    kept[cname] = allow
  }
  {
    tol: self.tol,
    max_categories: self.max_categories,
    replace_with: self.replace_with,
    kept,
    cols: cols.copy(),
    fitted: true,
  }
}

///|
pub impl @spec.FrameTransformer for RareLabelEncoder with fn transform_df(
  self,
  df,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("RareLabelEncoder is not fitted")
  }
  let mut out = df
  for cname in self.cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let allow = self.kept.get(cname).unwrap_or(Map([]))
    let vals : Array[String] = []
    for r = 0; r < s.len(); r = r + 1 {
      let k = s.get(r).to_display()
      vals.push(if allow.contains(k) { k } else { self.replace_with })
    }
    out = out.with_column(@col.Series::from_str(cname, vals)) catch {
      e => raise @ml_spec.Data(e.message())
    }
  }
  out
}

///|
pub impl @pipe.FrameTransform for RareLabelEncoder with fn transform_frame(
  self,
  df,
) {
  @spec.FrameTransformer::transform_df(self, df) catch {
    e => raise @col.Broken(e.message())
  }
}
