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
  let work : Array[Array[Double]] = []
  let obs_rows : Array[Array[Int32]] = Array::makei(m, _ => [])
  let mis_rows : Array[Array[Int32]] = Array::makei(m, _ => [])
  for i = 0; i < n; i = i + 1 {
    let wrow = Array::make(m, 0.0)
    for j = 0; j < m; j = j + 1 {
      if rows[i][j].is_nan() {
        wrow[j] = means[j]
        mis_rows[j].push(i)
      } else {
        wrow[j] = rows[i][j]
        obs_rows[j].push(i)
      }
    }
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
            let delta = (preds[k] - work[r][j]).abs()
            if delta > max_delta {
              max_delta = delta
            }
            work[r][j] = preds[k]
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
  let mis_rows : Array[Array[Int32]] = Array::makei(m, _ => [])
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
  let d = m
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
  let sim = @ml_spec.Transformer::fit(@ml_prep.SimpleImputer::new(), x)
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
    means: compute_col_means(orig, n, m),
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
