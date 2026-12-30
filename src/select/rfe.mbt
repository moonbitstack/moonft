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
            pred_no_j += w[c] * rows[i][c]
          }
        }
        rho += rows[i][j] * (y[i] - pred_no_j)
        denom += rows[i][j] * rows[i][j]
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
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
}

///|
/// Recursive Feature Elimination selector ranking active features iteratively.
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
  let active = Array::makei(m, j => j)
  let target = if self.n_features_to_select < 1 {
    1
  } else {
    self.n_features_to_select
  }
  while active.length() > target {
    let mut worst_pos = 0
    let mut worst_score = 1.0e30
    for idx = 0; idx < active.length(); idx = idx + 1 {
      let col = extract_col(rows, n, active[idx])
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
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
}

///|
/// Drops drifting features whose Population Stability Index exceeds `threshold`.
pub struct DropHighPsiFeatures {
  threshold : Double
  bins : Int32
  psi_vals : Array[Double]
  keep : Array[Int32]
  keep_cols : Array[String]
  fitted : Bool
}

///|
pub fn DropHighPsiFeatures::new(
  threshold~ : Double = 0.25,
  bins~ : Int32 = 10,
) -> DropHighPsiFeatures {
  { threshold, bins, psi_vals: [], keep: [], keep_cols: [], fitted: false, }
}

///|
pub fn DropHighPsiFeatures::psi_values(
  self : DropHighPsiFeatures,
) -> Array[Double] {
  self.psi_vals.copy()
}

///|
pub fn DropHighPsiFeatures::selected(
  self : DropHighPsiFeatures,
) -> Array[Int32] {
  self.keep.copy()
}

///|
pub fn DropHighPsiFeatures::fit_compare(
  self : DropHighPsiFeatures,
  x_ref : @moonvec.NDArray,
  x_cur : @moonvec.NDArray,
) -> DropHighPsiFeatures raise @ml_spec.Refused {
  let (nr, mr, r_rows) = @spec.to_rows(x_ref)
  let (nc, mc, c_rows) = @spec.to_rows(x_cur)
  if mr != mc {
    raise @ml_spec.Shape("DropHighPsiFeatures column count mismatch")
  }
  let psi_vals : Array[Double] = []
  let keep : Array[Int32] = []
  for j = 0; j < mr; j = j + 1 {
    let p = @stat_hyp.psi(
      extract_col(r_rows, nr, j)[:],
      extract_col(c_rows, nc, j)[:],
      bins=self.bins,
    ) catch {
      e => raise @ml_spec.Data(e.message())
    }
    psi_vals.push(p)
    if p <= self.threshold {
      keep.push(j)
    }
  }
  {
    threshold: self.threshold,
    bins: self.bins,
    psi_vals,
    keep,
    keep_cols: [],
    fitted: true,
  }
}

///|
pub fn DropHighPsiFeatures::fit_compare_df(
  self : DropHighPsiFeatures,
  df_ref : @col.DataFrame,
  df_cur : @col.DataFrame,
  cols : Array[String],
) -> DropHighPsiFeatures raise @ml_spec.Refused {
  let psi_vals : Array[Double] = []
  let keep : Array[Int32] = []
  let keep_cols : Array[String] = []
  for j = 0; j < cols.length(); j = j + 1 {
    let cname = cols[j]
    let sr = df_ref.column(cname) catch {
      e => raise @ml_spec.Data(e.message())
    }
    let sc = df_cur.column(cname) catch {
      e => raise @ml_spec.Data(e.message())
    }
    let rc : Array[Double] = []
    let cc : Array[Double] = []
    for r = 0; r < sr.len(); r = r + 1 {
      match sr.get(r).as_f64() {
        Some(v) => rc.push(v)
        None => ()
      }
    }
    for r = 0; r < sc.len(); r = r + 1 {
      match sc.get(r).as_f64() {
        Some(v) => cc.push(v)
        None => ()
      }
    }
    let p = @stat_hyp.psi(rc[:], cc[:], bins=self.bins) catch {
      e => raise @ml_spec.Data(e.message())
    }
    psi_vals.push(p)
    if p <= self.threshold {
      keep.push(j)
      keep_cols.push(cname)
    }
  }
  {
    threshold: self.threshold,
    bins: self.bins,
    psi_vals,
    keep,
    keep_cols,
    fitted: true,
  }
}

///|
pub fn DropHighPsiFeatures::transform(
  self : DropHighPsiFeatures,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("DropHighPsiFeatures is not fitted")
  }
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
}

///|
pub impl @pipe.FrameTransform for DropHighPsiFeatures with fn transform_frame(
  self,
  df,
) {
  if !self.fitted {
    raise @col.Broken("DropHighPsiFeatures is not fitted")
  }
  df.select_cols(self.keep_cols)
}

///|
/// Linear-time O(p) single-feature R² coarse filter eliminating uninformative columns.
pub struct SinglePerfFilter {
  min_r2 : Double
  scores : Array[Double]
  keep : Array[Int32]
}

///|
pub fn SinglePerfFilter::new(min_r2~ : Double = 0.01) -> SinglePerfFilter {
  { min_r2, scores: [], keep: [], }
}

///|
pub fn SinglePerfFilter::fit(
  self : SinglePerfFilter,
  x : @moonvec.NDArray,
  y : ArrayView[Double],
) -> SinglePerfFilter raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  let scores : Array[Double] = []
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    let r = @moonstat.correlation(extract_col(rows, n, j)[:], y) catch {
      _ => 0.0
    }
    let r2 = r * r
    scores.push(r2)
    if r2 >= self.min_r2 {
      keep.push(j)
    }
  }
  { min_r2: self.min_r2, scores, keep, }
}

///|
pub fn SinglePerfFilter::selected(self : SinglePerfFilter) -> Array[Int32] {
  self.keep.copy()
}
