///|
pub(all) enum ImputeStrategy {
  Mean
  Median
  MostFrequent
  Constant(Double)
}

///|
/// Univariate imputer replacing `NaN` values per column (`Mean`, `Median`, `MostFrequent`, `Constant`).
pub struct SimpleImputer {
  strategy : ImputeStrategy
  statistics : Array[Double]
  fitted : Bool
}

///|
pub fn SimpleImputer::new(strategy~ : ImputeStrategy = Mean) -> SimpleImputer {
  { strategy, statistics: [], fitted: false, }
}

///|
pub fn SimpleImputer::statistics(self : SimpleImputer) -> Array[Double] {
  self.statistics.copy()
}

///|
fn most_frequent(vals : Array[Double]) -> Double {
  if vals.length() == 0 {
    return 0.0
  }
  let counts : Map[String, (Double, Int32)] = Map([])
  for v in vals {
    let k = "\{v}"
    match counts.get(k) {
      Some((val, c)) => counts[k] = (val, c + 1)
      None => counts[k] = (v, 1)
    }
  }
  let mut best_v = vals[0]
  let mut best_c = -1
  for _, entry in counts {
    if entry.1 > best_c {
      best_c = entry.1
      best_v = entry.0
    }
  }
  best_v
}

///|
pub impl @ml_spec.Transformer for SimpleImputer with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let stats : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let valid : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      let v = rows[i][j]
      if !v.is_nan() {
        valid.push(v)
      }
    }
    let fill = match self.strategy {
      Mean =>
        if valid.length() == 0 {
          0.0
        } else {
          let mut s = 0.0
          for v in valid {
            s = s + v
          }
          s / valid.length().to_double()
        }
      Median => @spec.median_sorted(@spec.sorted_floats(valid))
      MostFrequent => most_frequent(valid)
      Constant(c) => c
    }
    stats.push(fill)
  }
  { strategy: self.strategy, statistics: stats, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for SimpleImputer with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("SimpleImputer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.statistics.length() {
    raise @ml_spec.Shape("SimpleImputer column count mismatch")
  }
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      if rows[i][j].is_nan() {
        rows[i][j] = self.statistics[j]
      }
    }
  }
  @spec.from_rows(rows)
}

///|
pub fn SimpleImputer::fill_df(
  self : SimpleImputer,
  df : @col.DataFrame,
  cols : Array[String],
) -> @col.DataFrame raise @ml_spec.Refused {
  let mut out = df
  for idx = 0; idx < cols.length(); idx = idx + 1 {
    let cname = cols[idx]
    let series = out.column(cname) catch {
      _ => raise @ml_spec.Data("missing column \{cname}")
    }
    let vals : Array[Double] = []
    let valid : Array[Double] = []
    for r = 0; r < series.len(); r = r + 1 {
      match series.get(r).as_f64() {
        Some(v) => {
          vals.push(v)
          if !v.is_nan() {
            valid.push(v)
          }
        }
        None => vals.push(0.0 / 0.0)
      }
    }
    let fill = match self.strategy {
      Mean =>
        if valid.length() == 0 {
          0.0
        } else {
          let mut s = 0.0
          for v in valid {
            s = s + v
          }
          s / valid.length().to_double()
        }
      Median => @spec.median_sorted(@spec.sorted_floats(valid))
      MostFrequent => most_frequent(valid)
      Constant(c) => c
    }
    let filled : Array[Double] = []
    for v in vals {
      filled.push(if v.is_nan() { fill } else { v })
    }
    out = out.with_column(@col.Series::from_f64(cname, filled)) catch {
      _ => raise @ml_spec.Data("failed to update column \{cname}")
    }
  }
  out
}

///|
pub(all) enum KnnWeights {
  Uniform
  Distance
}

///|
/// Multivariate k-nearest-neighbour imputer using nan-aware Euclidean distances.
pub struct KnnImputer {
  n_neighbors : Int32
  weights : KnnWeights
  train_rows : Array[Array[Double]]
  fitted : Bool
}

///|
pub fn KnnImputer::new(
  n_neighbors~ : Int32 = 5,
  weights~ : KnnWeights = Uniform,
) -> KnnImputer raise @ml_spec.Refused {
  if n_neighbors <= 0 {
    raise @ml_spec.Param("n_neighbors must be positive")
  }
  { n_neighbors, weights, train_rows: [], fitted: false, }
}

///|
fn nan_euclidean(a : Array[Double], b : Array[Double]) -> Double {
  let m = a.length()
  let mut present = 0
  let mut sq = 0.0
  for j = 0; j < m; j = j + 1 {
    if !a[j].is_nan() && !b[j].is_nan() {
      let d = a[j] - b[j]
      sq = sq + d * d
      present = present + 1
    }
  }
  if present == 0 {
    return 1.0e30
  }
  Double::sqrt(sq * m.to_double() / present.to_double())
}

///|
pub impl @ml_spec.Transformer for KnnImputer with fn fit(self, x) {
  let (_, _, rows) = @spec.to_rows(x)
  {
    n_neighbors: self.n_neighbors,
    weights: self.weights,
    train_rows: rows,
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for KnnImputer with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("KnnImputer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row = rows[i].copy()
    for j = 0; j < m; j = j + 1 {
      if row[j].is_nan() {
        let cands : Array[(Double, Double)] = []
        for tr in self.train_rows {
          if !tr[j].is_nan() {
            cands.push((nan_euclidean(rows[i], tr), tr[j]))
          }
        }
        cands.sort_by(fn(a, b) {
          if a.0 < b.0 {
            -1
          } else if a.0 > b.0 {
            1
          } else {
            0
          }
        })
        let k = if self.n_neighbors < cands.length() {
          self.n_neighbors
        } else {
          cands.length()
        }
        if k == 0 {
          row[j] = 0.0
        } else {
          match self.weights {
            Uniform => {
              let mut s = 0.0
              for t = 0; t < k; t = t + 1 {
                s = s + cands[t].1
              }
              row[j] = s / k.to_double()
            }
            Distance => {
              let mut wsum = 0.0
              let mut vsum = 0.0
              let mut exact_sum = 0.0
              let mut exact_cnt = 0
              for t = 0; t < k; t = t + 1 {
                if cands[t].0 == 0.0 {
                  exact_sum = exact_sum + cands[t].1
                  exact_cnt = exact_cnt + 1
                } else {
                  let w = 1.0 / cands[t].0
                  wsum = wsum + w
                  vsum = vsum + w * cands[t].1
                }
              }
              row[j] = if exact_cnt > 0 {
                exact_sum / exact_cnt.to_double()
              } else {
                vsum / wsum
              }
            }
          }
        }
      }
    }
    out.push(row)
  }
  @spec.from_rows(out)
}

///|
/// MICE-style iterative chained ridge imputer.
pub struct IterativeImputer {
  max_iter : Int32
  alpha : Double
  means : Array[Double]
  weights : Array[Array[Double]]
  fitted : Bool
}

///|
pub fn IterativeImputer::new(
  max_iter~ : Int32 = 10,
  alpha~ : Double = 1.0e-2,
) -> IterativeImputer {
  { max_iter, alpha, means: [], weights: [], fitted: false, }
}

///|
fn solve_ridge_col(
  rows : Array[Array[Double]],
  target_col : Int32,
  obs_idx : Array[Int32],
  alpha : Double,
) -> Array[Double] {
  let m = rows[0].length()
  let d = m // m - 1 features + 1 bias
  let xtx = Array::make(d * d, 0.0)
  let xty = Array::make(d, 0.0)
  for r in obs_idx {
    let feat : Array[Double] = []
    for c = 0; c < m; c = c + 1 {
      if c != target_col {
        feat.push(rows[r][c])
      }
    }
    feat.push(1.0)
    let y = rows[r][target_col]
    for a = 0; a < d; a = a + 1 {
      xty[a] = xty[a] + feat[a] * y
      for b = 0; b < d; b = b + 1 {
        xtx[a * d + b] = xtx[a * d + b] + feat[a] * feat[b]
      }
    }
  }
  for a = 0; a < d - 1; a = a + 1 {
    xtx[a * d + a] = xtx[a * d + a] + alpha
  }
  // Gaussian elimination with partial pivoting
  let aug = Array::make(d * (d + 1), 0.0)
  for a = 0; a < d; a = a + 1 {
    for b = 0; b < d; b = b + 1 {
      aug[a * (d + 1) + b] = xtx[a * d + b]
    }
    aug[a * (d + 1) + d] = xty[a]
  }
  for col = 0; col < d; col = col + 1 {
    let mut piv = col
    let mut best = aug[col * (d + 1) + col].abs()
    for row = col + 1; row < d; row = row + 1 {
      let v = aug[row * (d + 1) + col].abs()
      if v > best {
        best = v
        piv = row
      }
    }
    if piv != col {
      for b = col; b <= d; b = b + 1 {
        let tmp = aug[col * (d + 1) + b]
        aug[col * (d + 1) + b] = aug[piv * (d + 1) + b]
        aug[piv * (d + 1) + b] = tmp
      }
    }
    let diag = aug[col * (d + 1) + col]
    if diag.abs() < 1.0e-12 {
      continue
    }
    for row = col + 1; row < d; row = row + 1 {
      let factor = aug[row * (d + 1) + col] / diag
      for b = col; b <= d; b = b + 1 {
        aug[row * (d + 1) + b] = aug[row * (d + 1) + b] -
          factor * aug[col * (d + 1) + b]
      }
    }
  }
  let w = Array::make(d, 0.0)
  let mut i = d - 1
  while i >= 0 {
    let mut s = aug[i * (d + 1) + d]
    for j = i + 1; j < d; j = j + 1 {
      s = s - aug[i * (d + 1) + j] * w[j]
    }
    let diag = aug[i * (d + 1) + i]
    w[i] = if diag.abs() < 1.0e-12 { 0.0 } else { s / diag }
    i = i - 1
  }
  w
}

///|
pub impl @ml_spec.Transformer for IterativeImputer with fn fit(self, x) {
  let sim = @ml_spec.Transformer::fit(SimpleImputer::new(), x)
  let cur = @spec.to_rows(@ml_spec.Transformer::transform(sim, x)).2
  let (_, m, orig) = @spec.to_rows(x)
  let n = orig.length()
  let mut w_all : Array[Array[Double]] = []
  for _iter = 0; _iter < self.max_iter; _iter = _iter + 1 {
    w_all = []
    for c = 0; c < m; c = c + 1 {
      let obs : Array[Int32] = []
      let mis : Array[Int32] = []
      for r = 0; r < n; r = r + 1 {
        if orig[r][c].is_nan() {
          mis.push(r)
        } else {
          obs.push(r)
        }
      }
      let w = if obs.length() > 0 {
        solve_ridge_col(cur, c, obs, self.alpha)
      } else {
        Array::make(m, 0.0)
      }
      for r in mis {
        let mut pred = w[m - 1]
        let mut k = 0
        for col = 0; col < m; col = col + 1 {
          if col != c {
            pred = pred + w[k] * cur[r][col]
            k = k + 1
          }
        }
        cur[r][c] = pred
      }
      w_all.push(w)
    }
  }
  {
    max_iter: self.max_iter,
    alpha: self.alpha,
    means: sim.statistics(),
    weights: w_all,
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for IterativeImputer with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("IterativeImputer is not fitted")
  }
  let (n, m, orig) = @spec.to_rows(x)
  let cur : Array[Array[Double]] = []
  for r = 0; r < n; r = r + 1 {
    let row = orig[r].copy()
    for c = 0; c < m; c = c + 1 {
      if row[c].is_nan() {
        row[c] = self.means[c]
      }
    }
    cur.push(row)
  }
  for _iter = 0; _iter < self.max_iter; _iter = _iter + 1 {
    for c = 0; c < m; c = c + 1 {
      let w = self.weights[c]
      for r = 0; r < n; r = r + 1 {
        if orig[r][c].is_nan() {
          let mut pred = w[m - 1]
          let mut k = 0
          for col = 0; col < m; col = col + 1 {
            if col != c {
              pred = pred + w[k] * cur[r][col]
              k = k + 1
            }
          }
          cur[r][c] = pred
        }
      }
    }
  }
  @spec.from_rows(cur)
}

///|
/// Binary missingness indicator (`1.0` for `NaN`, `0.0` otherwise).
pub struct MissingIndicator {
  _unit : Unit
}

///|
pub fn MissingIndicator::new() -> MissingIndicator {
  { _unit: (), }
}

///|
pub impl @ml_spec.Transformer for MissingIndicator with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for MissingIndicator with fn transform(_self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      rows[i][j] = if rows[i][j].is_nan() { 1.0 } else { 0.0 }
    }
  }
  @spec.from_rows(rows)
}
