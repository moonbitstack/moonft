// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn abs_pearson(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let r = @stat_hyp.pearson_r(a, b) catch { _ => return 0.0 }
  r.stat.abs()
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
    px[bx] += inv_n
    py[by] += inv_n
    pxy[bx * bins + by] += inv_n
  }
  let mut mi = 0.0
  for bx = 0; bx < bins; bx = bx + 1 {
    for by = 0; by < bins; by = by + 1 {
      let j = pxy[bx * bins + by]
      if j > 0.0 && px[bx] > 0.0 && py[by] > 0.0 {
        mi += j * @math.ln(j / (px[bx] * py[by]))
      }
    }
  }
  mi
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
pub fn MutualInfoSelector::fit(
  self : MutualInfoSelector,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> MutualInfoSelector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  let ranked : Array[(Double, Int32)] = []
  let scores : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let s = mutual_info_1d(extract_col(rows, n, j), y, self.bins)
    scores.push(s)
    ranked.push((s, j))
  }
  ranked.sort_by((a, b) => {
    if a.0 > b.0 {
      -1
    } else if a.0 < b.0 {
      1
    } else {
      a.1 - b.1
    }
  })
  let kk = if self.k < m { self.k } else { m }
  let keep = Array::makei(kk, i => ranked[i].1)
  keep.sort()
  { k: self.k, bins: self.bins, scores, keep, }
}

///|
pub fn MutualInfoSelector::transform(
  self : MutualInfoSelector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
}

///|
pub(all) enum MrmrMode {
  Mid
  Fcq
}

///|
/// Minimum-Redundancy Maximum-Relevance (`mRMR` MID criterion) greedy feature selector.
pub fn mrmr_select(
  x : @moonvec.NDArray,
  y : ArrayView[Double],
  k : Int32,
  mode~ : MrmrMode = Mid,
) -> Array[Int32] raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || m == 0 || k < 1 {
    raise @ml_spec.Shape("mrmr_select: invalid shapes")
  }
  let eff_k = if k < m { k } else { m }
  let cols = Array::makei(m, j => extract_col(rows, n, j))
  let rel = Array::makei(m, j => abs_pearson(cols[j][:], y))
  let chosen = Array::make(m, false)
  let out : Array[Int32] = []
  for step = 0; step < eff_k; step = step + 1 {
    let mut best_j = -1
    let mut best_score = -1.0e300
    for j = 0; j < m; j = j + 1 {
      if chosen[j] {
        continue
      }
      let red = if step == 0 {
        0.0
      } else {
        let mut s = 0.0
        for prev in out {
          s += abs_pearson(cols[j][:], cols[prev][:])
        }
        s / step.to_double()
      }
      let score = match mode {
        Mid => rel[j] - red
        Fcq => rel[j] / (red + 1.0e-6)
      }
      if score > best_score {
        best_score = score
        best_j = j
      }
    }
    if best_j >= 0 {
      chosen[best_j] = true
      out.push(best_j)
    }
  }
  out
}

///|
/// Stateful `mRMR` feature selector supporting `Mid` and `Fcq` modes.
pub struct MrmrFilter {
  k : Int32
  mode : MrmrMode
  keep : Array[Int32]
}

///|
pub fn MrmrFilter::new(k~ : Int32 = 5, mode~ : MrmrMode = Mid) -> MrmrFilter {
  { k, mode, keep: [], }
}

///|
pub fn MrmrFilter::fit(
  self : MrmrFilter,
  x : @moonvec.NDArray,
  y : ArrayView[Double],
) -> MrmrFilter raise @ml_spec.Refused {
  {
    k: self.k,
    mode: self.mode,
    keep: mrmr_select(x, y, self.k, mode=self.mode),
  }
}

///|
pub fn MrmrFilter::selected(self : MrmrFilter) -> Array[Int32] {
  self.keep.copy()
}

///|
pub fn MrmrFilter::transform(
  self : MrmrFilter,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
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
  let cols = Array::makei(m, j => extract_col(rows, n, j))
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
