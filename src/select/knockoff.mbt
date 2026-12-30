// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Finite-sample FDR-controlled Model-X `Knockoff+` feature selector.
/// Constructs permuted knockoff copies `X_tilde`, scores `[X, X_tilde]` with antisymmetric
/// statistics `W_j = |imp(X_j)| - |imp(X_tilde_j)|`, and applies the Knockoff+ threshold
/// `(offset + #{W_j <= -t}) / max(1, #{W_j >= t}) <= q`.
pub struct KnockoffFilter {
  q : Double
  offset : Int32
  seed : UInt64
  stats : Array[Double]
  threshold : Double
  keep : Array[Int32]
}

///|
pub fn KnockoffFilter::new(
  q~ : Double = 0.1,
  offset~ : Int32 = 1,
  seed~ : UInt64 = 42UL,
) -> KnockoffFilter raise @ml_spec.Refused {
  if q <= 0.0 || q >= 1.0 {
    raise @ml_spec.Param("KnockoffFilter q must lie in (0, 1)")
  }
  {
    q,
    offset: if offset >= 1 {
      1
    } else {
      0
    },
    seed,
    stats: [],
    threshold: 0.0,
    keep: [],
  }
}

///|
pub fn KnockoffFilter::statistics(self : KnockoffFilter) -> Array[Double] {
  self.stats.copy()
}

///|
pub fn KnockoffFilter::selected(self : KnockoffFilter) -> Array[Int32] {
  self.keep.copy()
}

///|
pub fn KnockoffFilter::fit(
  self : KnockoffFilter,
  x : @moonvec.NDArray,
  y : ArrayView[Double],
) -> KnockoffFilter raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || n < 4 || m == 0 {
    raise @ml_spec.Shape("KnockoffFilter: invalid shapes")
  }
  let rng = @moonrand.seeded(@spec.seed_bytes(self.seed))
  let stats : Array[Double] = []
  let cands : Array[Double] = []
  for j = 0; j < m; j = j + 1 {
    let col = extract_col(rows, n, j)
    let knock = col.copy()
    @moonrand.shuffle(rng, knock)
    let w = abs_pearson(col[:], y) - abs_pearson(knock[:], y)
    stats.push(w)
    let aw = w.abs()
    if aw > 0.0 {
      cands.push(aw)
    }
  }
  cands.sort()
  let mut best_t = 1.0e30
  for t in cands {
    let mut neg = 0
    let mut pos = 0
    for w in stats {
      if w <= -t {
        neg += 1
      }
      if w >= t {
        pos += 1
      }
    }
    let denom = if pos > 0 { pos } else { 1 }
    let fdp = (self.offset + neg).to_double() / denom.to_double()
    if fdp <= self.q && t < best_t {
      best_t = t
    }
  }
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    if stats[j] >= best_t {
      keep.push(j)
    }
  }
  {
    q: self.q,
    offset: self.offset,
    seed: self.seed,
    stats,
    threshold: best_t,
    keep,
  }
}

///|
pub fn KnockoffFilter::transform(
  self : KnockoffFilter,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
}

///|
/// Meinshausen-Bühlmann subsampled `StabilitySelect` retaining features consistently selected across resamples.
pub struct StabilitySelect {
  n_boot : Int32
  threshold : Double
  alpha : Double
  seed : UInt64
  probs : Array[Double]
  keep : Array[Int32]
}

///|
pub fn StabilitySelect::new(
  n_boot~ : Int32 = 20,
  threshold~ : Double = 0.6,
  alpha~ : Double = 0.05,
  seed~ : UInt64 = 42UL,
) -> StabilitySelect {
  { n_boot, threshold, alpha, seed, probs: [], keep: [], }
}

///|
pub fn StabilitySelect::probabilities(self : StabilitySelect) -> Array[Double] {
  self.probs.copy()
}

///|
pub fn StabilitySelect::selected(self : StabilitySelect) -> Array[Int32] {
  self.keep.copy()
}

///|
pub fn StabilitySelect::fit(
  self : StabilitySelect,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> StabilitySelect raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || n < 4 || m == 0 {
    raise @ml_spec.Shape("StabilitySelect: invalid shapes")
  }
  let rng = @moonrand.seeded(@spec.seed_bytes(self.seed))
  let counts = Array::make(m, 0.0)
  let sub_n = (n / 2).max(2)
  for _b = 0; _b < self.n_boot; _b = _b + 1 {
    let idx = Array::makei(n, i => i)
    @moonrand.shuffle(rng, idx)
    let sub_rows = Array::makei(sub_n, i => rows[idx[i]].copy())
    let sub_y = Array::makei(sub_n, i => y[idx[i]])
    let l1 = L1Selector::new(alpha=self.alpha, max_iter=40).fit(
      @spec.from_rows(sub_rows),
      sub_y,
    )
    for j in l1.selected() {
      counts[j] += 1.0
    }
  }
  let probs = Array::makei(m, j => counts[j] / self.n_boot.to_double())
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    if probs[j] >= self.threshold {
      keep.push(j)
    }
  }
  {
    n_boot: self.n_boot,
    threshold: self.threshold,
    alpha: self.alpha,
    seed: self.seed,
    probs,
    keep,
  }
}
