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
/// Summary time-series descriptor: mean, std, slope, abs_change_sum, zero_cross_rate.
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

///|
/// Compute dominant FFT power spectral density peak and spectral entropy via `@moonvec/fft`.
pub fn spectral_features(series : ArrayView[Double]) -> (Double, Double) {
  let n = series.length()
  if n < 2 {
    return (0.0, 0.0)
  }
  let spec = @vec_fft.rfft(series.to_owned())
  let mut tot_p = 0.0
  let mut max_p = 0.0
  let powers : Array[Double] = []
  for i = 1; i < spec.length(); i = i + 1 {
    let c = spec[i]
    let p = c.re * c.re + c.im * c.im
    powers.push(p)
    tot_p += p
    if p > max_p {
      max_p = p
    }
  }
  if tot_p <= 1.0e-15 {
    return (0.0, 0.0)
  }
  let mut entropy = 0.0
  for p in powers {
    let prob = p / tot_p
    if prob > 1.0e-15 {
      entropy -= prob * @math.ln(prob)
    }
  }
  (max_p / tot_p, entropy)
}

///|
/// Rolling window summary extractor producing `[mean, std, min, max]` per window.
pub fn roll_stats(
  series : ArrayView[Double],
  window : Int32,
) -> Array[Array[Double]] raise @ml_spec.Refused {
  let n = series.length()
  if window < 1 || n < window {
    raise @ml_spec.Shape("roll_stats: invalid window size")
  }
  Array::makei(n - window + 1, i => {
    let mut s = 0.0
    let mut lo = series[i]
    let mut hi = series[i]
    for j = i; j < i + window; j = j + 1 {
      let v = series[j]
      s += v
      if v < lo {
        lo = v
      }
      if v > hi {
        hi = v
      }
    }
    let mu = s / window.to_double()
    let mut ss = 0.0
    for j = i; j < i + window; j = j + 1 {
      let d = series[j] - mu
      ss += d * d
    }
    [mu, (ss / window.to_double()).sqrt(), lo, hi]
  })
}
