// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Build leakage-free historical lag rows `(lag_1..lag_k)` strictly referencing indices `< t`.
pub fn ts_lag_matrix(
  series : ArrayView[Double],
  max_lag : Int32,
) -> Array[Array[Double]] raise @ml_spec.Refused {
  let n = series.length()
  if max_lag < 1 || n <= max_lag {
    raise @ml_spec.Shape("ts_lag_matrix: series too short")
  }
  Array::makei(n - max_lag, r => {
    let t = r + max_lag
    Array::makei(max_lag, l => series[t - l - 1])
  })
}

///|
/// Summary time-series descriptor (`tsfresh` style: mean, std, slope, abs_change_sum, zero_cross_rate).
pub fn ts_stats(series : ArrayView[Double]) -> Array[Double] {
  let n = series.length()
  if n == 0 {
    return [0.0, 0.0, 0.0, 0.0, 0.0]
  }
  let mut sum = 0.0
  for v in series {
    sum += v
  }
  let mean = sum / n.to_double()
  let mut var_ = 0.0
  let mut abs_chg = 0.0
  let mut zcr = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = series[i] - mean
    var_ += d * d
    if i > 0 {
      abs_chg += (series[i] - series[i - 1]).abs()
      if (series[i] - mean) * (series[i - 1] - mean) < 0.0 {
        zcr += 1.0
      }
    }
  }
  let sd = (var_ / n.to_double()).sqrt()
  let mut num = 0.0
  let mut den = 0.0
  let xm = 0.5 * (n - 1).to_double()
  for i = 0; i < n; i = i + 1 {
    let dx = i.to_double() - xm
    num += dx * (series[i] - mean)
    den += dx * dx
  }
  let slope = if den > 1.0e-12 { num / den } else { 0.0 }
  let zcr_rate = if n > 1 { zcr / (n - 1).to_double() } else { 0.0 }
  [mean, sd, slope, abs_chg, zcr_rate]
}
