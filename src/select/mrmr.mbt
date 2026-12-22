// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Correlation magnitude between two slices guarding against zero variance.
fn abs_pearson(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let r = @stat_hyp.pearson_r(a, b) catch { _ => return 0.0 }
  r.stat.abs()
}

///|
/// Minimum-Redundancy Maximum-Relevance (`mRMR` MID criterion) greedy feature selector.
pub fn mrmr_select(
  x : @moonvec.NDArray,
  y : ArrayView[Double],
  k : Int32,
) -> Array[Int32] raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || m == 0 || k < 1 {
    raise @ml_spec.Shape("mrmr_select: invalid shapes")
  }
  let eff_k = if k < m { k } else { m }
  let cols = Array::makei(m, j => Array::makei(n, i => rows[i][j]))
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
      let score = rel[j] - red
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
/// Target-permutation null-importance z-ratios filtering spurious high-variance columns.
pub fn null_imp_select(
  x : @moonvec.NDArray,
  y : ArrayView[Double],
  n_perms~ : Int32 = 16,
  seed~ : UInt64 = 42UL,
) -> Array[Int32] raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || n < 3 || n_perms < 2 {
    raise @ml_spec.Shape("null_imp_select: invalid shapes")
  }
  let cols = Array::makei(m, j => Array::makei(n, i => rows[i][j]))
  let real_s = Array::makei(m, j => abs_pearson(cols[j][:], y))
  let rng = @moonrand.seeded(@spec.seed_bytes(seed))
  let kept : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    let null_s : Array[Double] = []
    for _p = 0; _p < n_perms; _p = _p + 1 {
      let yp = y.to_owned()
      @moonrand.shuffle(rng, yp)
      null_s.push(abs_pearson(cols[j][:], yp[:]))
    }
    null_s.sort()
    let p95 = null_s[((null_s.length() - 1).to_double() * 0.95).to_int()]
    if real_s[j] > p95 {
      kept.push(j)
    }
  }
  kept
}
