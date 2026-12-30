///|
fn select_columns(
  rows : Array[Array[Double]],
  keep : Array[Int32],
) -> Array[Array[Double]] {
  Array::makei(rows.length(), i => {
    Array::makei(keep.length(), k => rows[i][keep[k]])
  })
}

///|
fn extract_col(
  rows : Array[Array[Double]],
  n : Int32,
  j : Int32,
) -> Array[Double] {
  Array::makei(n, i => rows[i][j])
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
/// Groups pairwise correlated features and retains the highest-variance representative per component.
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
  let cols = Array::makei(m, j => extract_col(rows, n, j))
  let vars = Array::makei(m, j => {
    @moonstat.variance(cols[j][:], ddof=0) catch {
      _ => 0.0
    }
  })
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
      head += 1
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
/// One-way ANOVA F-test feature selector with Benjamini-Hochberg FDR adjustment.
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
      nc += 1
    }
  }
  if nc < 2 {
    raise @ml_spec.Data("AnovaFSelector requires at least 2 classes")
  }
  let f_vals : Array[Double] = []
  let raw_p : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let groups : Array[Array[Double]] = Array::makei(nc, _ => [])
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
      let ranked = Array::makei(m, j => (f_vals[j], j))
      ranked.sort_by((a, b) => {
        if a.0 > b.0 {
          -1
        } else if a.0 < b.0 {
          1
        } else {
          a.1 - b.1
        }
      })
      let out = Array::makei(if kk < m { kk } else { m }, i => ranked[i].1)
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
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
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
      nc += 1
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
    let table : Array[Array[Double]] = Array::makei(self.bins, _ => {
      Array::make(nc, 0.0)
    })
    for i = 0; i < n; i = i + 1 {
      table[bin_index(col[i], lo, hi, self.bins)][class_ids[y_classes[i]]] += 1.0
    }
    let non_empty : Array[Array[Double]] = []
    for row in table {
      let mut s = 0.0
      for v in row {
        s += v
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
      let ranked = Array::makei(m, j => (scores[j], j))
      ranked.sort_by((a, b) => {
        if a.0 > b.0 {
          -1
        } else if a.0 < b.0 {
          1
        } else {
          a.1 - b.1
        }
      })
      let out = Array::makei(if kk < m { kk } else { m }, i => ranked[i].1)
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
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
}
