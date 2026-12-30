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
  Array::makei(cats.length(), i => {
    self.mapping.get(cats[i]).unwrap_or(self.global_mean)
  })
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
  Array::makei(cats.length(), i => {
    self.mapping.get(cats[i]).unwrap_or(self.global_mean)
  })
}

///|
fn unique_sorted_cats(
  cats : Array[String],
) -> (Array[String], Map[String, Int32]) {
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
  (uniq, idx)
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
  let (categories, index_map) = unique_sorted_cats(cats)
  { categories, index_map, fitted: true, }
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
/// Sum (deviation) contrast encoder comparing each category against the grand mean.
pub struct SumEnc {
  categories : Array[String]
  index_map : Map[String, Int32]
  fitted : Bool
}

///|
pub fn SumEnc::new() -> SumEnc {
  { categories: [], index_map: Map([]), fitted: false, }
}

///|
pub fn SumEnc::fit(
  self : SumEnc,
  cats : Array[String],
) -> SumEnc raise @ml_spec.Refused {
  let _ = self.fitted
  if cats.length() == 0 {
    raise @ml_spec.Data("SumEnc requires non-empty categories")
  }
  let (categories, index_map) = unique_sorted_cats(cats)
  { categories, index_map, fitted: true, }
}

///|
pub fn SumEnc::transform(
  self : SumEnc,
  cats : Array[String],
) -> Array[Array[Double]] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("SumEnc is not fitted")
  }
  let k = self.categories.length()
  let ncols = if k > 1 { k - 1 } else { 1 }
  let out : Array[Array[Double]] = []
  for c in cats {
    let row = Array::make(ncols, 0.0)
    match self.index_map.get(c) {
      Some(pos) if k > 1 =>
        if pos == k - 1 {
          for j = 0; j < ncols; j = j + 1 {
            row[j] = -1.0
          }
        } else {
          row[pos] = 1.0
        }
      _ => ()
    }
    out.push(row)
  }
  out
}

///|
/// Backward-difference contrast encoder comparing each level against the previous level.
pub struct DiffEnc {
  categories : Array[String]
  index_map : Map[String, Int32]
  fitted : Bool
}

///|
pub fn DiffEnc::new() -> DiffEnc {
  { categories: [], index_map: Map([]), fitted: false, }
}

///|
pub fn DiffEnc::fit(
  self : DiffEnc,
  cats : Array[String],
) -> DiffEnc raise @ml_spec.Refused {
  let _ = self.fitted
  if cats.length() == 0 {
    raise @ml_spec.Data("DiffEnc requires non-empty categories")
  }
  let (categories, index_map) = unique_sorted_cats(cats)
  { categories, index_map, fitted: true, }
}

///|
pub fn DiffEnc::transform(
  self : DiffEnc,
  cats : Array[String],
) -> Array[Array[Double]] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("DiffEnc is not fitted")
  }
  let k = self.categories.length()
  let ncols = if k > 1 { k - 1 } else { 1 }
  let kf = k.to_double()
  let out : Array[Array[Double]] = []
  for c in cats {
    let row = Array::make(ncols, 0.0)
    match self.index_map.get(c) {
      Some(pos) if k > 1 =>
        for j = 0; j < ncols; j = j + 1 {
          let jf = (j + 1).to_double()
          row[j] = if pos <= j { -jf / kf } else { (kf - jf) / kf }
        }
      _ => ()
    }
    out.push(row)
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
