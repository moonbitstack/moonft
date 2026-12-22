///|
/// Zero-mean unit-variance scaler.
pub struct StandardScaler {
  with_mean : Bool
  with_std : Bool
  means : Array[Double]
  scales : Array[Double]
  fitted : Bool
}

///|
pub fn StandardScaler::new(
  with_mean~ : Bool = true,
  with_std~ : Bool = true,
) -> StandardScaler {
  { with_mean, with_std, means: [], scales: [], fitted: false, }
}

///|
pub impl @ml_spec.Transformer for StandardScaler with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let means : Array[Double] = []
  let scales : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    let mu = @moonstat.mean(col[:]) catch {
      _ => raise @ml_spec.Data("StandardScaler: empty column")
    }
    let sd = @moonstat.std(col[:], ddof=0) catch { _ => 1.0 }
    means.push(if self.with_mean { mu } else { 0.0 })
    scales.push(if self.with_std && sd > 0.0 { sd } else { 1.0 })
  }
  {
    with_mean: self.with_mean,
    with_std: self.with_std,
    means,
    scales,
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for StandardScaler with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("StandardScaler is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      rows[i][j] = (rows[i][j] - self.means[j]) / self.scales[j]
    }
  }
  @spec.from_rows(rows)
}

///|
/// Min-max scaler mapping each column linearly into `[feature_min, feature_max]`.
pub struct MinMaxScaler {
  feature_min : Double
  feature_max : Double
  data_min : Array[Double]
  data_range : Array[Double]
  fitted : Bool
}

///|
pub fn MinMaxScaler::new(
  feature_min~ : Double = 0.0,
  feature_max~ : Double = 1.0,
) -> MinMaxScaler {
  { feature_min, feature_max, data_min: [], data_range: [], fitted: false, }
}

///|
pub impl @ml_spec.Transformer for MinMaxScaler with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let mins : Array[Double] = []
  let ranges : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let mut lo = rows[0][j]
    let mut hi = rows[0][j]
    for i = 1; i < n; i = i + 1 {
      if rows[i][j] < lo {
        lo = rows[i][j]
      }
      if rows[i][j] > hi {
        hi = rows[i][j]
      }
    }
    mins.push(lo)
    let r = hi - lo
    ranges.push(if r > 0.0 { r } else { 1.0 })
  }
  {
    feature_min: self.feature_min,
    feature_max: self.feature_max,
    data_min: mins,
    data_range: ranges,
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for MinMaxScaler with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("MinMaxScaler is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  let span = self.feature_max - self.feature_min
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      let std01 = (rows[i][j] - self.data_min[j]) / self.data_range[j]
      rows[i][j] = std01 * span + self.feature_min
    }
  }
  @spec.from_rows(rows)
}

///|
/// Robust scaler using column median and interquartile range (`Q3 - Q1`).
pub struct RobustScaler {
  medians : Array[Double]
  iqrs : Array[Double]
  fitted : Bool
}

///|
pub fn RobustScaler::new() -> RobustScaler {
  { medians: [], iqrs: [], fitted: false, }
}

///|
pub impl @ml_spec.Transformer for RobustScaler with fn fit(_self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let meds : Array[Double] = []
  let iqrs : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    let med = @moonstat.median(col[:]) catch {
      _ => raise @ml_spec.Data("RobustScaler: empty column")
    }
    let iqr = @moonstat.iqr(col[:]) catch { _ => 1.0 }
    meds.push(med)
    iqrs.push(if iqr > 0.0 { iqr } else { 1.0 })
  }
  { medians: meds, iqrs, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for RobustScaler with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("RobustScaler is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      rows[i][j] = (rows[i][j] - self.medians[j]) / self.iqrs[j]
    }
  }
  @spec.from_rows(rows)
}

///|
pub(all) enum PowerMethod {
  YeoJohnson
  BoxCox
}

///|
fn yj_transform_val(x : Double, lam : Double) -> Double {
  if x >= 0.0 {
    if lam.abs() < 1.0e-9 {
      @math.ln(x + 1.0)
    } else {
      (@math.pow(x + 1.0, lam) - 1.0) / lam
    }
  } else if (2.0 - lam).abs() < 1.0e-9 {
    -@math.ln(-x + 1.0)
  } else {
    -(@math.pow(-x + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam)
  }
}

///|
fn bc_transform_val(x : Double, lam : Double) -> Double {
  if lam.abs() < 1.0e-9 {
    @math.ln(x)
  } else {
    (@math.pow(x, lam) - 1.0) / lam
  }
}

///|
fn power_nll(
  col : Array[Double],
  lam : Double,
  method_ : PowerMethod,
) -> Double {
  let t : Array[Double] = []
  let mut j_log = 0.0
  for v in col {
    match method_ {
      YeoJohnson => {
        t.push(yj_transform_val(v, lam))
        if v >= 0.0 {
          j_log = j_log + (lam - 1.0) * @math.ln(v + 1.0)
        } else {
          j_log = j_log + (1.0 - lam) * @math.ln(-v + 1.0)
        }
      }
      BoxCox => {
        t.push(bc_transform_val(v, lam))
        j_log = j_log + (lam - 1.0) * @math.ln(v)
      }
    }
  }
  let mut s = 0.0
  for v in t {
    s = s + v
  }
  let mu = s / t.length().to_double()
  let mut ss = 0.0
  for v in t {
    let d = v - mu
    ss = ss + d * d
  }
  let var_ = ss / t.length().to_double()
  let log_var = if var_ > 1.0e-15 { @math.ln(var_) } else { -35.0 }
  0.5 * t.length().to_double() * log_var - j_log
}

///|
fn fit_power_lambda(col : Array[Double], method_ : PowerMethod) -> Double {
  // Golden-section search on [-3.0, 3.0]
  let mut a = -3.0
  let mut b = 3.0
  let gr = (Double::sqrt(5.0) - 1.0) / 2.0
  let mut c = b - gr * (b - a)
  let mut d = a + gr * (b - a)
  let mut fc = power_nll(col, c, method_)
  let mut fd = power_nll(col, d, method_)
  for _iter = 0; _iter < 45; _iter = _iter + 1 {
    if fc < fd {
      b = d
      d = c
      fd = fc
      c = b - gr * (b - a)
      fc = power_nll(col, c, method_)
    } else {
      a = c
      c = d
      fc = fd
      d = a + gr * (b - a)
      fd = power_nll(col, d, method_)
    }
  }
  0.5 * (a + b)
}

///|
/// Box-Cox and Yeo-Johnson power transformer with MLE lambda estimation.
pub struct PowerTransformer {
  method_ : PowerMethod
  standardize : Bool
  lambdas : Array[Double]
  means : Array[Double]
  scales : Array[Double]
  fitted : Bool
}

///|
pub fn PowerTransformer::new(
  method_~ : PowerMethod = YeoJohnson,
  standardize~ : Bool = true,
) -> PowerTransformer {
  { method_, standardize, lambdas: [], means: [], scales: [], fitted: false, }
}

///|
pub fn PowerTransformer::lambdas(self : PowerTransformer) -> Array[Double] {
  self.lambdas.copy()
}

///|
pub impl @ml_spec.Transformer for PowerTransformer with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let lams : Array[Double] = []
  let means : Array[Double] = []
  let scales : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      if self.method_ is BoxCox && rows[i][j] <= 0.0 {
        raise @ml_spec.Data("BoxCox requires strictly positive values")
      }
      col.push(rows[i][j])
    }
    let lam = fit_power_lambda(col, self.method_)
    lams.push(lam)
    let trans : Array[Double] = []
    for v in col {
      trans.push(
        match self.method_ {
          YeoJohnson => yj_transform_val(v, lam)
          BoxCox => bc_transform_val(v, lam)
        },
      )
    }
    let mu = @moonstat.mean(trans[:]) catch { _ => 0.0 }
    let sd = @moonstat.std(trans[:], ddof=0) catch { _ => 1.0 }
    means.push(if self.standardize { mu } else { 0.0 })
    scales.push(if self.standardize && sd > 0.0 { sd } else { 1.0 })
  }
  {
    method_: self.method_,
    standardize: self.standardize,
    lambdas: lams,
    means,
    scales,
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for PowerTransformer with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("PowerTransformer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      let lam = self.lambdas[j]
      let tv = match self.method_ {
        YeoJohnson => yj_transform_val(rows[i][j], lam)
        BoxCox => bc_transform_val(rows[i][j], lam)
      }
      rows[i][j] = (tv - self.means[j]) / self.scales[j]
    }
  }
  @spec.from_rows(rows)
}

///|
pub(all) enum QuantileOutput {
  Uniform
  Normal
}

///|
fn inv_normal_cdf(p_in : Double) -> Double {
  // Acklam's rational approximation for inverse standard normal CDF
  let p = if p_in < 1.0e-7 {
    1.0e-7
  } else if p_in > 1.0 - 1.0e-7 {
    1.0 - 1.0e-7
  } else {
    p_in
  }
  let a1 = -3.969683028665376e+01
  let a2 = 2.209460984245205e+02
  let a3 = -2.759285104469687e+02
  let a4 = 1.383577518672690e+02
  let a5 = -3.066479806614716e+01
  let a6 = 2.506628277459239e+00
  let b1 = -5.447609879822406e+01
  let b2 = 1.615858368580409e+02
  let b3 = -1.556989798598866e+02
  let b4 = 6.680131188771972e+01
  let b5 = -1.328068155288572e+01
  let c1 = -7.784894002430293e-03
  let c2 = -3.223964580411365e-01
  let c3 = -2.400758277161838e+00
  let c4 = -2.549732539343734e+00
  let c5 = 4.374664141464968e+00
  let c6 = 2.938163982698783e+00
  let d1 = 7.784695709041462e-03
  let d2 = 3.224671290700398e-01
  let d3 = 2.445134137142996e+00
  let d4 = 3.754408661907416e+00
  let plow = 0.02425
  let phigh = 1.0 - plow
  if p < plow {
    let q = Double::sqrt(-2.0 * @math.ln(p))
    (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
  } else if p <= phigh {
    let q = p - 0.5
    let r = q * q
    (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) *
    q /
    (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
  } else {
    let q = Double::sqrt(-2.0 * @math.ln(1.0 - p))
    -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
  }
}

///|
/// Non-linear quantile transformer mapping features to `Uniform` or `Normal` distributions.
pub struct QuantileTransformer {
  n_quantiles : Int32
  output_distribution : QuantileOutput
  quantiles : Array[Array[Double]]
  refs : Array[Double]
  fitted : Bool
}

///|
pub fn QuantileTransformer::new(
  n_quantiles~ : Int32 = 100,
  output_distribution~ : QuantileOutput = Uniform,
) -> QuantileTransformer {
  { n_quantiles, output_distribution, quantiles: [], refs: [], fitted: false, }
}

///|
pub impl @ml_spec.Transformer for QuantileTransformer with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let nq = if self.n_quantiles < n { self.n_quantiles } else { n }
  let refs : Array[Double] = []
  for k = 0; k < nq; k = k + 1 {
    refs.push(if nq <= 1 { 0.5 } else { k.to_double() / (nq - 1).to_double() })
  }
  let qs : Array[Array[Double]] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    let col_q : Array[Double] = []
    for q in refs {
      col_q.push(@moonstat.quantile(col[:], q) catch { _ => col[0] })
    }
    qs.push(col_q)
  }
  {
    n_quantiles: nq,
    output_distribution: self.output_distribution,
    quantiles: qs,
    refs,
    fitted: true,
  }
}

///|
fn interp_quantile(
  x : Double,
  qs : Array[Double],
  refs : Array[Double],
) -> Double {
  let k = qs.length()
  if k == 0 {
    return 0.5
  }
  if x <= qs[0] {
    return refs[0]
  }
  if x >= qs[k - 1] {
    return refs[k - 1]
  }
  for i = 0; i < k - 1; i = i + 1 {
    if x >= qs[i] && x <= qs[i + 1] {
      let span = qs[i + 1] - qs[i]
      if span <= 0.0 {
        return refs[i]
      }
      let frac = (x - qs[i]) / span
      return refs[i] + frac * (refs[i + 1] - refs[i])
    }
  }
  refs[k - 1]
}

///|
pub impl @ml_spec.Transformer for QuantileTransformer with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("QuantileTransformer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      let u = interp_quantile(rows[i][j], self.quantiles[j], self.refs)
      rows[i][j] = match self.output_distribution {
        Uniform => u
        Normal => inv_normal_cdf(u)
      }
    }
  }
  @spec.from_rows(rows)
}

///|
pub(all) enum BinStrategy {
  Uniform
  Quantile
  KMeans
}

///|
/// Equal-width, quantile, or 1D k-means bin discretiser.
pub struct KBinsDiscretizer {
  n_bins : Int32
  strategy : BinStrategy
  edges : Array[Array[Double]]
  fitted : Bool
}

///|
pub fn KBinsDiscretizer::new(
  n_bins~ : Int32 = 5,
  strategy~ : BinStrategy = Quantile,
) -> KBinsDiscretizer raise @ml_spec.Refused {
  if n_bins < 2 {
    raise @ml_spec.Param("n_bins must be at least 2")
  }
  { n_bins, strategy, edges: [], fitted: false, }
}

///|
pub fn KBinsDiscretizer::bin_edges(
  self : KBinsDiscretizer,
) -> Array[Array[Double]] {
  self.edges.copy()
}

///|
pub impl @ml_spec.Transformer for KBinsDiscretizer with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let all_edges : Array[Array[Double]] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    let sorted = @spec.sorted_floats(col)
    let lo = sorted[0]
    let hi = sorted[sorted.length() - 1]
    let e : Array[Double] = []
    match self.strategy {
      Uniform =>
        for b = 0; b <= self.n_bins; b = b + 1 {
          e.push(lo + (hi - lo) * b.to_double() / self.n_bins.to_double())
        }
      Quantile =>
        for b = 0; b <= self.n_bins; b = b + 1 {
          let q = b.to_double() / self.n_bins.to_double()
          e.push(@moonstat.quantile(col[:], q) catch { _ => lo })
        }
      KMeans => {
        let centers : Array[Double] = []
        for b = 0; b < self.n_bins; b = b + 1 {
          centers.push(
            lo + (hi - lo) * (b.to_double() + 0.5) / self.n_bins.to_double(),
          )
        }
        for _it = 0; _it < 15; _it = _it + 1 {
          let sums = Array::make(self.n_bins, 0.0)
          let cnts = Array::make(self.n_bins, 0)
          for v in col {
            let mut best_b = 0
            let mut best_d = (v - centers[0]).abs()
            for b = 1; b < self.n_bins; b = b + 1 {
              let d = (v - centers[b]).abs()
              if d < best_d {
                best_d = d
                best_b = b
              }
            }
            sums[best_b] = sums[best_b] + v
            cnts[best_b] = cnts[best_b] + 1
          }
          for b = 0; b < self.n_bins; b = b + 1 {
            if cnts[b] > 0 {
              centers[b] = sums[b] / cnts[b].to_double()
            }
          }
        }
        centers.sort()
        e.push(lo)
        for b = 0; b < self.n_bins - 1; b = b + 1 {
          e.push(0.5 * (centers[b] + centers[b + 1]))
        }
        e.push(hi)
      }
    }
    all_edges.push(e)
  }
  {
    n_bins: self.n_bins,
    strategy: self.strategy,
    edges: all_edges,
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for KBinsDiscretizer with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("KBinsDiscretizer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      let v = rows[i][j]
      let e = self.edges[j]
      let mut bin = 0
      for b = 1; b < self.n_bins; b = b + 1 {
        if v >= e[b] {
          bin = b
        }
      }
      rows[i][j] = bin.to_double()
    }
  }
  @spec.from_rows(rows)
}
