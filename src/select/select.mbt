///|
fn select_columns(
  rows : Array[Array[Double]],
  keep : Array[Int32],
) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  for r in rows {
    let row : Array[Double] = []
    for c in keep {
      row.push(r[c])
    }
    out.push(row)
  }
  out
}

///|
/// Removes features whose training variance is at or below `threshold`.
pub struct VarianceThreshold {
  threshold : Double
  keep : Array[Int32]
  variances : Array[Double]
  fitted : Bool
}

///|
pub fn VarianceThreshold::new(threshold~ : Double = 0.0) -> VarianceThreshold {
  { threshold, keep: [], variances: [], fitted: false, }
}

///|
pub fn VarianceThreshold::variances(self : VarianceThreshold) -> Array[Double] {
  self.variances.copy()
}

///|
pub impl @ml_spec.Transformer for VarianceThreshold with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let vars : Array[Double] = []
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    let v = @moonstat.variance(col[:], ddof=0) catch { _ => 0.0 }
    vars.push(v)
    if v > self.threshold {
      keep.push(j)
    }
  }
  { threshold: self.threshold, keep, variances: vars, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for VarianceThreshold with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("VarianceThreshold is not fitted")
  }
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}

///|
/// Drops redundant features whose pairwise Pearson correlation exceeds `threshold`.
pub struct CorrelationFilter {
  threshold : Double
  keep : Array[Int32]
  fitted : Bool
}

///|
pub fn CorrelationFilter::new(threshold~ : Double = 0.95) -> CorrelationFilter {
  { threshold, keep: [], fitted: false, }
}

///|
pub impl @ml_spec.Transformer for CorrelationFilter with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let cols : Array[Array[Double]] = []
  for j = 0; j < m; j = j + 1 {
    let c : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      c.push(rows[i][j])
    }
    cols.push(c)
  }
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    let mut redundant = false
    for prev in keep {
      let r = @moonstat.correlation(cols[j][:], cols[prev][:]) catch {
        _ => 0.0
      }
      if r.abs() > self.threshold {
        redundant = true
        break
      }
    }
    if !redundant {
      keep.push(j)
    }
  }
  { threshold: self.threshold, keep, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for CorrelationFilter with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("CorrelationFilter is not fitted")
  }
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}

///|
/// Selects top-`k` features ranked by discretised mutual information `I(X_j; Y)`.
pub struct MutualInfoSelector {
  k : Int32
  bins : Int32
  scores : Array[Double]
  keep : Array[Int32]
}

///|
pub fn MutualInfoSelector::new(
  k~ : Int32 = 5,
  bins~ : Int32 = 5,
) -> MutualInfoSelector {
  { k, bins, scores: [], keep: [], }
}

///|
pub fn MutualInfoSelector::scores(self : MutualInfoSelector) -> Array[Double] {
  self.scores.copy()
}

///|
pub fn MutualInfoSelector::selected(self : MutualInfoSelector) -> Array[Int32] {
  self.keep.copy()
}

///|
fn bin_index(v : Double, lo : Double, hi : Double, bins : Int32) -> Int32 {
  if hi <= lo {
    return 0
  }
  let b = ((v - lo) / (hi - lo) * bins.to_double()).to_int()
  if b < 0 {
    0
  } else if b >= bins {
    bins - 1
  } else {
    b
  }
}

///|
fn mutual_info_1d(
  xs : Array[Double],
  ys : Array[Double],
  bins : Int32,
) -> Double {
  let n = xs.length()
  if n == 0 {
    return 0.0
  }
  let mut xlo = xs[0]
  let mut xhi = xs[0]
  let mut ylo = ys[0]
  let mut yhi = ys[0]
  for i = 1; i < n; i = i + 1 {
    if xs[i] < xlo {
      xlo = xs[i]
    }
    if xs[i] > xhi {
      xhi = xs[i]
    }
    if ys[i] < ylo {
      ylo = ys[i]
    }
    if ys[i] > yhi {
      yhi = ys[i]
    }
  }
  let px = Array::make(bins, 0.0)
  let py = Array::make(bins, 0.0)
  let pxy = Array::make(bins * bins, 0.0)
  let inv_n = 1.0 / n.to_double()
  for i = 0; i < n; i = i + 1 {
    let bx = bin_index(xs[i], xlo, xhi, bins)
    let by = bin_index(ys[i], ylo, yhi, bins)
    px[bx] = px[bx] + inv_n
    py[by] = py[by] + inv_n
    pxy[bx * bins + by] = pxy[bx * bins + by] + inv_n
  }
  let mut mi = 0.0
  for bx = 0; bx < bins; bx = bx + 1 {
    for by = 0; by < bins; by = by + 1 {
      let j = pxy[bx * bins + by]
      if j > 0.0 && px[bx] > 0.0 && py[by] > 0.0 {
        mi = mi + j * @math.ln(j / (px[bx] * py[by]))
      }
    }
  }
  mi
}

///|
pub fn MutualInfoSelector::fit(
  self : MutualInfoSelector,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> MutualInfoSelector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  let ranked : Array[(Double, Int32)] = []
  let scores : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    let s = mutual_info_1d(col, y, self.bins)
    scores.push(s)
    ranked.push((s, j))
  }
  ranked.sort_by(fn(a, b) {
    if a.0 > b.0 {
      -1
    } else if a.0 < b.0 {
      1
    } else {
      a.1 - b.1
    }
  })
  let kk = if self.k < m { self.k } else { m }
  let keep : Array[Int32] = []
  for i = 0; i < kk; i = i + 1 {
    keep.push(ranked[i].1)
  }
  keep.sort()
  { k: self.k, bins: self.bins, scores, keep, }
}

///|
pub fn MutualInfoSelector::transform(
  self : MutualInfoSelector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}

///|
/// L1 coordinate-descent Lasso sparsity feature selector.
pub struct L1Selector {
  alpha : Double
  max_iter : Int32
  keep : Array[Int32]
}

///|
pub fn L1Selector::new(
  alpha~ : Double = 0.05,
  max_iter~ : Int32 = 200,
) -> L1Selector {
  { alpha, max_iter, keep: [], }
}

///|
pub fn L1Selector::selected(self : L1Selector) -> Array[Int32] {
  self.keep.copy()
}

///|
fn soft_threshold(z : Double, gamma : Double) -> Double {
  if z > gamma {
    z - gamma
  } else if z < -gamma {
    z + gamma
  } else {
    0.0
  }
}

///|
pub fn L1Selector::fit(
  self : L1Selector,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> L1Selector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  let w = Array::make(m, 0.0)
  let nf = n.to_double()
  for _it = 0; _it < self.max_iter; _it = _it + 1 {
    for j = 0; j < m; j = j + 1 {
      let mut rho = 0.0
      let mut denom = 0.0
      for i = 0; i < n; i = i + 1 {
        let mut pred_no_j = 0.0
        for c = 0; c < m; c = c + 1 {
          if c != j {
            pred_no_j = pred_no_j + w[c] * rows[i][c]
          }
        }
        rho = rho + rows[i][j] * (y[i] - pred_no_j)
        denom = denom + rows[i][j] * rows[i][j]
      }
      w[j] = if denom > 1.0e-12 {
        soft_threshold(rho / nf, self.alpha) / (denom / nf)
      } else {
        0.0
      }
    }
  }
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    if w[j].abs() > 1.0e-6 {
      keep.push(j)
    }
  }
  if keep.length() == 0 && m > 0 {
    keep.push(0)
  }
  { alpha: self.alpha, max_iter: self.max_iter, keep, }
}

///|
pub fn L1Selector::transform(
  self : L1Selector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}

///|
/// Recursive Feature Elimination selector using ridge-regularised linear weights.
pub struct RfeSelector {
  n_features_to_select : Int32
  keep : Array[Int32]
}

///|
pub fn RfeSelector::new(n_features_to_select~ : Int32 = 2) -> RfeSelector {
  { n_features_to_select, keep: [], }
}

///|
pub fn RfeSelector::selected(self : RfeSelector) -> Array[Int32] {
  self.keep.copy()
}

///|
pub fn RfeSelector::fit(
  self : RfeSelector,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> RfeSelector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  let active : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    active.push(j)
  }
  let target = if self.n_features_to_select < 1 {
    1
  } else {
    self.n_features_to_select
  }
  while active.length() > target {
    // Score each active feature by absolute correlation with y
    let mut worst_pos = 0
    let mut worst_score = 1.0e30
    for idx = 0; idx < active.length(); idx = idx + 1 {
      let j = active[idx]
      let col : Array[Double] = []
      for i = 0; i < n; i = i + 1 {
        col.push(rows[i][j])
      }
      let score = (@moonstat.correlation(col[:], y[:]) catch { _ => 0.0 }).abs()
      if score < worst_score {
        worst_score = score
        worst_pos = idx
      }
    }
    let _ = active.remove(worst_pos)
  }
  { n_features_to_select: self.n_features_to_select, keep: active, }
}

///|
pub fn RfeSelector::transform(
  self : RfeSelector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}
