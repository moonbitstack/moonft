///|
/// Groups pairwise correlated features (via `@moonstat/hyp.pearson_r`) and retains
/// the highest-variance representative from each connected component.
pub struct SmartCorrelatedSelection {
  threshold : Double
  keep : Array[Int32]
  fitted : Bool
}

///|
pub fn SmartCorrelatedSelection::new(
  threshold~ : Double = 0.85,
) -> SmartCorrelatedSelection {
  { threshold, keep: [], fitted: false, }
}

///|
pub fn SmartCorrelatedSelection::selected(
  self : SmartCorrelatedSelection,
) -> Array[Int32] {
  self.keep.copy()
}

///|
pub impl @ml_spec.Transformer for SmartCorrelatedSelection with fn fit(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let cols : Array[Array[Double]] = []
  let vars : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col : Array[Double] = []
    for i = 0; i < n; i = i + 1 {
      col.push(rows[i][j])
    }
    cols.push(col)
    vars.push(@moonstat.variance(col[:], ddof=0) catch { _ => 0.0 })
  }
  let visited = Array::make(m, false)
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    if visited[j] {
      continue
    }
    visited[j] = true
    let group : Array[Int32] = [j]
    let mut head = 0
    while head < group.length() {
      let cur = group[head]
      head = head + 1
      for k = 0; k < m; k = k + 1 {
        if visited[k] {
          continue
        }
        let r = @stat_hyp.pearson_r(cols[cur][:], cols[k][:]) catch {
          _ => continue
        }
        if r.stat.abs() >= self.threshold {
          visited[k] = true
          group.push(k)
        }
      }
    }
    let mut best = group[0]
    let mut best_var = vars[best]
    for g in group {
      if vars[g] > best_var {
        best_var = vars[g]
        best = g
      }
    }
    keep.push(best)
  }
  keep.sort()
  { threshold: self.threshold, keep, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for SmartCorrelatedSelection with fn transform(
  self,
  x,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("SmartCorrelatedSelection is not fitted")
  }
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}

///|
fn extract_col(
  rows : Array[Array[Double]],
  n : Int32,
  j : Int32,
) -> Array[Double] {
  let out : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    out.push(rows[i][j])
  }
  out
}

///|
/// One-way ANOVA F-test feature selector backed by `@moonstat/hyp.anova_oneway`
/// and Benjamini-Hochberg FDR adjustment (`@moonstat/hyp.adjust_pvalues`).
pub struct AnovaFSelector {
  alpha : Double
  k : Int32?
  f_vals : Array[Double]
  p_vals : Array[Double]
  keep : Array[Int32]
  fitted : Bool
}

///|
pub fn AnovaFSelector::new(
  alpha~ : Double = 0.05,
  k? : Int32,
) -> AnovaFSelector {
  { alpha, k, f_vals: [], p_vals: [], keep: [], fitted: false, }
}

///|
pub fn AnovaFSelector::f_scores(self : AnovaFSelector) -> Array[Double] {
  self.f_vals.copy()
}

///|
pub fn AnovaFSelector::p_values(self : AnovaFSelector) -> Array[Double] {
  self.p_vals.copy()
}

///|
pub fn AnovaFSelector::selected(self : AnovaFSelector) -> Array[Int32] {
  self.keep.copy()
}

///|
pub fn AnovaFSelector::fit(
  self : AnovaFSelector,
  x : @moonvec.NDArray,
  y_classes : Array[Int32],
) -> AnovaFSelector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y_classes.length() || n < 3 {
    raise @ml_spec.Shape("AnovaFSelector length mismatch")
  }
  let class_ids : Map[Int32, Int32] = Map([])
  let mut nc = 0
  for c in y_classes {
    if !class_ids.contains(c) {
      class_ids[c] = nc
      nc = nc + 1
    }
  }
  if nc < 2 {
    raise @ml_spec.Data("AnovaFSelector requires at least 2 classes")
  }
  let f_vals : Array[Double] = []
  let raw_p : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let groups : Array[Array[Double]] = []
    for _c = 0; _c < nc; _c = _c + 1 {
      groups.push([])
    }
    for i = 0; i < n; i = i + 1 {
      groups[class_ids[y_classes[i]]].push(rows[i][j])
    }
    let res = @stat_hyp.anova_oneway(groups) catch {
      _ => {
        f_vals.push(0.0)
        raw_p.push(1.0)
        continue
      }
    }
    f_vals.push(res.stat)
    raw_p.push(res.p_value)
  }
  let adj_p = @stat_hyp.adjust_pvalues(raw_p[:], method_=@stat_hyp.BhFdr) catch {
    _ => raw_p.copy()
  }
  let keep : Array[Int32] = match self.k {
    Some(kk) => {
      let ranked : Array[(Double, Int32)] = []
      for j = 0; j < m; j = j + 1 {
        ranked.push((f_vals[j], j))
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
      let lim = if kk < m { kk } else { m }
      let out : Array[Int32] = []
      for i = 0; i < lim; i = i + 1 {
        out.push(ranked[i].1)
      }
      out.sort()
      out
    }
    None => {
      let out : Array[Int32] = []
      for j = 0; j < m; j = j + 1 {
        if adj_p[j] <= self.alpha {
          out.push(j)
        }
      }
      if out.length() == 0 && m > 0 {
        let mut best = 0
        for j = 1; j < m; j = j + 1 {
          if f_vals[j] > f_vals[best] {
            best = j
          }
        }
        out.push(best)
      }
      out
    }
  }
  { alpha: self.alpha, k: self.k, f_vals, p_vals: adj_p, keep, fitted: true, }
}

///|
pub fn AnovaFSelector::transform(
  self : AnovaFSelector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("AnovaFSelector is not fitted")
  }
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}

///|
/// Chi-square contingency feature selector backed by `@moonstat/hyp.chi2_contingency`.
pub struct Chi2Selector {
  bins : Int32
  alpha : Double
  k : Int32?
  scores : Array[Double]
  p_vals : Array[Double]
  keep : Array[Int32]
  fitted : Bool
}

///|
pub fn Chi2Selector::new(
  bins~ : Int32 = 4,
  alpha~ : Double = 0.05,
  k? : Int32,
) -> Chi2Selector {
  { bins, alpha, k, scores: [], p_vals: [], keep: [], fitted: false, }
}

///|
pub fn Chi2Selector::chi2_scores(self : Chi2Selector) -> Array[Double] {
  self.scores.copy()
}

///|
pub fn Chi2Selector::p_values(self : Chi2Selector) -> Array[Double] {
  self.p_vals.copy()
}

///|
pub fn Chi2Selector::selected(self : Chi2Selector) -> Array[Int32] {
  self.keep.copy()
}

///|
pub fn Chi2Selector::fit(
  self : Chi2Selector,
  x : @moonvec.NDArray,
  y_classes : Array[Int32],
) -> Chi2Selector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y_classes.length() || n < 2 {
    raise @ml_spec.Shape("Chi2Selector length mismatch")
  }
  let class_ids : Map[Int32, Int32] = Map([])
  let mut nc = 0
  for c in y_classes {
    if !class_ids.contains(c) {
      class_ids[c] = nc
      nc = nc + 1
    }
  }
  let scores : Array[Double] = []
  let p_vals : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col = extract_col(rows, n, j)
    let mut lo = col[0]
    let mut hi = col[0]
    for v in col {
      if v < lo {
        lo = v
      }
      if v > hi {
        hi = v
      }
    }
    let table : Array[Array[Double]] = []
    for _b = 0; _b < self.bins; _b = _b + 1 {
      table.push(Array::make(nc, 0.0))
    }
    for i = 0; i < n; i = i + 1 {
      let b = bin_index(col[i], lo, hi, self.bins)
      let c = class_ids[y_classes[i]]
      table[b][c] = table[b][c] + 1.0
    }
    // Filter out all-zero rows
    let non_empty : Array[Array[Double]] = []
    for row in table {
      let mut s = 0.0
      for v in row {
        s = s + v
      }
      if s > 0.0 {
        non_empty.push(row)
      }
    }
    if non_empty.length() < 2 || nc < 2 {
      scores.push(0.0)
      p_vals.push(1.0)
      continue
    }
    let res = @stat_hyp.chi2_contingency(non_empty) catch {
      _ => {
        scores.push(0.0)
        p_vals.push(1.0)
        continue
      }
    }
    scores.push(res.stat)
    p_vals.push(res.p_value)
  }
  let keep : Array[Int32] = match self.k {
    Some(kk) => {
      let ranked : Array[(Double, Int32)] = []
      for j = 0; j < m; j = j + 1 {
        ranked.push((scores[j], j))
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
      let lim = if kk < m { kk } else { m }
      let out : Array[Int32] = []
      for i = 0; i < lim; i = i + 1 {
        out.push(ranked[i].1)
      }
      out.sort()
      out
    }
    None => {
      let out : Array[Int32] = []
      for j = 0; j < m; j = j + 1 {
        if p_vals[j] <= self.alpha {
          out.push(j)
        }
      }
      if out.length() == 0 && m > 0 {
        out.push(0)
      }
      out
    }
  }
  {
    bins: self.bins,
    alpha: self.alpha,
    k: self.k,
    scores,
    p_vals,
    keep,
    fitted: true,
  }
}

///|
pub fn Chi2Selector::transform(
  self : Chi2Selector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("Chi2Selector is not fitted")
  }
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}

///|
/// Drops drifting features whose Population Stability Index (`@moonstat/hyp.psi`)
/// exceeds `threshold` between reference and current datasets.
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
    let rc = extract_col(r_rows, nr, j)
    let cc = extract_col(c_rows, nc, j)
    let p = @stat_hyp.psi(rc[:], cc[:], bins=self.bins) catch {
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
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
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
#derive(Eq, @debug.Debug)
pub(all) enum BorutaStatus {
  Confirmed
  Tentative
  Rejected
}

///|
/// All-relevant shadow-feature selector: permutes every feature column across `n_trials`
/// rounds and compares each real feature's importance against the strongest shadow feature.
pub struct BorutaSelector {
  n_trials : Int32
  alpha : Double
  seed : UInt64
  statuses : Array[BorutaStatus]
  hit_counts : Array[Int32]
  keep : Array[Int32]
  fitted : Bool
}

///|
pub fn BorutaSelector::new(
  n_trials~ : Int32 = 20,
  alpha~ : Double = 0.05,
  seed~ : UInt64 = 42UL,
) -> BorutaSelector raise @ml_spec.Refused {
  if n_trials < 1 {
    raise @ml_spec.Param("BorutaSelector n_trials must be positive")
  }
  {
    n_trials,
    alpha,
    seed,
    statuses: [],
    hit_counts: [],
    keep: [],
    fitted: false,
  }
}

///|
pub fn BorutaSelector::statuses(self : BorutaSelector) -> Array[BorutaStatus] {
  self.statuses.copy()
}

///|
pub fn BorutaSelector::hits(self : BorutaSelector) -> Array[Int32] {
  self.hit_counts.copy()
}

///|
pub fn BorutaSelector::selected(self : BorutaSelector) -> Array[Int32] {
  self.keep.copy()
}

///|
fn importance_score(col : Array[Double], y : Array[Double]) -> Double {
  let r = @stat_hyp.pearson_r(col[:], y[:]) catch { _ => return 0.0 }
  r.stat.abs()
}

///|
pub fn BorutaSelector::fit(
  self : BorutaSelector,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> BorutaSelector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || n < 3 {
    raise @ml_spec.Shape("BorutaSelector length mismatch")
  }
  let cols : Array[Array[Double]] = []
  let real_imp : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col = extract_col(rows, n, j)
    real_imp.push(importance_score(col, y))
    cols.push(col)
  }
  let rng = @moonrand.seeded(@spec.seed_bytes(self.seed))
  let hit_counts = Array::make(m, 0)
  for _t = 0; _t < self.n_trials; _t = _t + 1 {
    let mut max_shadow = 0.0
    for j = 0; j < m; j = j + 1 {
      let shadow = cols[j].copy()
      @moonrand.shuffle(rng, shadow)
      let imp = importance_score(shadow, y)
      if imp > max_shadow {
        max_shadow = imp
      }
    }
    for j = 0; j < m; j = j + 1 {
      if real_imp[j] > max_shadow {
        hit_counts[j] = hit_counts[j] + 1
      }
    }
  }
  // Normal approximation to Binomial(n_trials, 0.5) confidence band
  let mu = 0.5 * self.n_trials.to_double()
  let sd = Double::sqrt(0.25 * self.n_trials.to_double())
  let z = if self.alpha <= 0.01 {
    2.576
  } else if self.alpha <= 0.05 {
    1.96
  } else {
    1.645
  }
  let upper = mu + z * sd
  let lower = mu - z * sd
  let statuses : Array[BorutaStatus] = []
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    let h = hit_counts[j].to_double()
    if h >= upper {
      statuses.push(Confirmed)
      keep.push(j)
    } else if h <= lower {
      statuses.push(Rejected)
    } else {
      statuses.push(Tentative)
    }
  }
  {
    n_trials: self.n_trials,
    alpha: self.alpha,
    seed: self.seed,
    statuses,
    hit_counts,
    keep,
    fitted: true,
  }
}

///|
pub fn BorutaSelector::transform(
  self : BorutaSelector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("BorutaSelector is not fitted")
  }
  let (_, _, rows) = @spec.to_rows(x)
  @spec.from_rows(select_columns(rows, self.keep))
}
