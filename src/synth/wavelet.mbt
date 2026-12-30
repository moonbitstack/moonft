// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// 22-dimensional dynamical time-series fingerprint (`catch22`-inspired).
pub fn catch22_features(series : ArrayView[Double]) -> Array[Double] {
  let n = series.length()
  if n < 3 {
    return Array::make(22, 0.0)
  }
  let base = ts_stats(series)
  let mean = base[0]
  let sd = base[1].max(1.0e-12)
  let norm = Array::makei(n, i => (series[i] - mean) / sd)
  // Autocorrelations at lags 1..3
  let ac = (lag : Int32) => {
    if lag >= n {
      return 0.0
    }
    let mut s = 0.0
    for i = 0; i < n - lag; i = i + 1 {
      s += norm[i] * norm[i + lag]
    }
    s / (n - lag).to_double()
  }
  let ac1 = ac(1)
  let ac2 = ac(2)
  let ac3 = ac(3)
  // First-difference statistics & time-reversibility (3rd moment of delta)
  let mut d_pos = 0.0
  let mut d_abs_mean = 0.0
  let mut d_var = 0.0
  let mut d_rev = 0.0
  let nd = (n - 1).to_double()
  for i = 0; i < n - 1; i = i + 1 {
    let d = norm[i + 1] - norm[i]
    if d > 0.0 {
      d_pos += 1.0
    }
    d_abs_mean += d.abs()
    d_var += d * d
    d_rev += d * d * d
  }
  let (dom_psd, spec_ent) = spectral_features(norm[:])
  // Local extrema & positive run lengths
  let mut peaks = 0.0
  let mut troughs = 0.0
  let mut max_pos_run = 0
  let mut cur_run = 0
  let mut outlier_pos = 0.0
  let mut outlier_neg = 0.0
  for i = 0; i < n; i = i + 1 {
    if norm[i] > 0.0 {
      cur_run += 1
      if cur_run > max_pos_run {
        max_pos_run = cur_run
      }
    } else {
      cur_run = 0
    }
    if norm[i] > 1.0 {
      outlier_pos += 1.0
    }
    if norm[i] < -1.0 {
      outlier_neg += 1.0
    }
    if i > 0 && i < n - 1 {
      if norm[i] > norm[i - 1] && norm[i] > norm[i + 1] {
        peaks += 1.0
      }
      if norm[i] < norm[i - 1] && norm[i] < norm[i + 1] {
        troughs += 1.0
      }
    }
  }
  let sorted = @spec.sorted_floats(norm)
  let med = @spec.median_sorted(sorted)
  let q10 = sorted[((n - 1).to_double() * 0.1).to_int()]
  let q90 = sorted[((n - 1).to_double() * 0.9).to_int()]
  // Haar wavelet 2-band energy ratio
  let wave = haar_energy(norm[:])
  [
    mean,
    base[1],
    base[2],
    base[3],
    base[4],
    ac1,
    ac2,
    ac3,
    d_pos / nd,
    d_abs_mean / nd,
    d_var / nd,
    d_rev / nd,
    dom_psd,
    spec_ent,
    peaks / n.to_double(),
    troughs / n.to_double(),
    max_pos_run.to_double() / n.to_double(),
    outlier_pos / n.to_double(),
    outlier_neg / n.to_double(),
    med,
    q90 - q10,
    wave.0,
  ]
}

///|
/// Single-level Haar discrete wavelet detail/approx energy ratio and spectral entropy.
pub fn haar_energy(series : ArrayView[Double]) -> (Double, Double) {
  let pairs = series.length() / 2
  if pairs == 0 {
    return (0.0, 0.0)
  }
  let mut e_approx = 0.0
  let mut e_detail = 0.0
  for i = 0; i < pairs; i = i + 1 {
    let a = (series[2 * i] + series[2 * i + 1]) * 0.7071067811865476
    let d = (series[2 * i] - series[2 * i + 1]) * 0.7071067811865476
    e_approx += a * a
    e_detail += d * d
  }
  let tot = (e_approx + e_detail).max(1.0e-15)
  let pa = e_approx / tot
  let pd = e_detail / tot
  let mut ent = 0.0
  if pa > 1.0e-15 {
    ent -= pa * @math.ln(pa)
  }
  if pd > 1.0e-15 {
    ent -= pd * @math.ln(pd)
  }
  (pd, ent)
}

///|
/// Order-2 rough-path iterated integral signature (`d + d^2` features) for multivariate streams.
/// The antisymmetric difference `S^{i,j} - S^{j,i}` gives the signed Lévy area capturing lead-lag causality.
pub fn path_signature_2(
  path : Array[Array[Double]],
) -> Array[Double] raise @ml_spec.Refused {
  let n = path.length()
  if n < 2 || path[0].length() == 0 {
    raise @ml_spec.Shape("path_signature_2 requires >= 2 rows and >= 1 col")
  }
  let d = path[0].length()
  let s1 = Array::make(d, 0.0)
  let s2 = Array::make(d * d, 0.0)
  for t = 1; t < n; t = t + 1 {
    for i = 0; i < d; i = i + 1 {
      let di = path[t][i] - path[t - 1][i]
      for j = 0; j < d; j = j + 1 {
        let dj = path[t][j] - path[t - 1][j]
        // Chen's identity update for piecewise-linear increment
        s2[i * d + j] += s1[i] * dj + 0.5 * di * dj
      }
    }
    for i = 0; i < d; i = i + 1 {
      s1[i] += path[t][i] - path[t - 1][i]
    }
  }
  let out = s1.copy()
  for v in s2 {
    out.push(v)
  }
  out
}

///|
/// Extract the signed Lévy area `0.5 * (S^{i,j} - S^{j,i})` from an order-2 path signature.
pub fn levy_area(
  sig : ArrayView[Double],
  d : Int32,
  i : Int32,
  j : Int32,
) -> Double {
  let s_ij = sig[d + i * d + j]
  let s_ji = sig[d + j * d + i]
  0.5 * (s_ij - s_ji)
}

///|
fn normalize_band_energies(energies : Array[Double]) -> (Array[Double], Double) {
  let mut tot = 0.0
  for e in energies {
    tot += e
  }
  if tot <= 1.0e-15 {
    return (Array::make(energies.length(), 0.0), 0.0)
  }
  let ratios : Array[Double] = []
  let mut ent = 0.0
  for e in energies {
    let p = e / tot
    ratios.push(p)
    if p > 1.0e-15 {
      ent -= p * @math.ln(p)
    }
  }
  (ratios, ent)
}

///|
/// Multi-level Haar discrete wavelet energy ratios `[D1, ..., Dk, Ak]` and wavelet entropy.
pub fn haar_packet_energy(
  series : ArrayView[Double],
  levels~ : Int32 = 3,
) -> (Array[Double], Double) {
  if series.length() < 2 || levels < 1 {
    return ([], 0.0)
  }
  let inv_sqrt2 = 0.7071067811865476
  let mut cur = series.to_owned()
  let energies : Array[Double] = []
  for lv = 0; lv < levels; lv = lv + 1 {
    let pairs = cur.length() / 2
    if pairs == 0 {
      break
    }
    let next : Array[Double] = []
    let mut e_d = 0.0
    for i = 0; i < pairs; i = i + 1 {
      let a = (cur[2 * i] + cur[2 * i + 1]) * inv_sqrt2
      let d = (cur[2 * i] - cur[2 * i + 1]) * inv_sqrt2
      next.push(a)
      e_d += d * d
    }
    energies.push(e_d)
    cur = next
  }
  let mut e_a = 0.0
  for v in cur {
    e_a += v * v
  }
  energies.push(e_a)
  normalize_band_energies(energies)
}

///|
/// Multi-level Daubechies-4 (`db4`) discrete wavelet energy ratios `[D1, ..., Dk, Ak]` and entropy.
pub fn db4_energy(
  series : ArrayView[Double],
  levels~ : Int32 = 2,
) -> (Array[Double], Double) {
  if series.length() < 4 || levels < 1 {
    return ([], 0.0)
  }
  let h0 = 0.4829629131445341
  let h1 = 0.8365163037378079
  let h2 = 0.2241438680420134
  let h3 = -0.12940952255126037
  let g0 = h3
  let g1 = -h2
  let g2 = h1
  let g3 = -h0
  let mut cur = series.to_owned()
  let energies : Array[Double] = []
  for lv = 0; lv < levels; lv = lv + 1 {
    let m = cur.length()
    if m < 4 {
      break
    }
    let half = m / 2
    let next : Array[Double] = []
    let mut e_d = 0.0
    for i = 0; i < half; i = i + 1 {
      let j = 2 * i
      let x0 = cur[j % m]
      let x1 = cur[(j + 1) % m]
      let x2 = cur[(j + 2) % m]
      let x3 = cur[(j + 3) % m]
      let a = h0 * x0 + h1 * x1 + h2 * x2 + h3 * x3
      let d = g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3
      next.push(a)
      e_d += d * d
    }
    energies.push(e_d)
    cur = next
  }
  let mut e_a = 0.0
  for v in cur {
    e_a += v * v
  }
  energies.push(e_a)
  normalize_band_energies(energies)
}

///|
/// Prepend timestamp coordinate to each row of a non-uniformly sampled multivariate path.
pub fn time_augment(
  times : ArrayView[Double],
  path : Array[Array[Double]],
) -> Array[Array[Double]] raise @ml_spec.Refused {
  if times.length() != path.length() || path.length() == 0 {
    raise @ml_spec.Shape("time_augment: times and path lengths must match")
  }
  Array::makei(path.length(), t => {
    let row : Array[Double] = [times[t]]
    for v in path[t] {
      row.push(v)
    }
    row
  })
}

///|
/// Build the 2D Lead-Lag path of length `2 * n - 1` for rough-path quadratic variation and area features.
pub fn lead_lag(
  series : ArrayView[Double],
) -> Array[Array[Double]] raise @ml_spec.Refused {
  let n = series.length()
  if n < 2 {
    raise @ml_spec.Shape("lead_lag requires at least 2 points")
  }
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    if i > 0 {
      out.push([series[i], series[i - 1]])
    }
    out.push([series[i], series[i]])
  }
  out
}

///|
/// Order-3 rough-path iterated integral signature (`d + d^2 + d^3` features) via Chen's identity.
pub fn path_signature_3(
  path : Array[Array[Double]],
) -> Array[Double] raise @ml_spec.Refused {
  let n = path.length()
  if n < 2 || path[0].length() == 0 {
    raise @ml_spec.Shape("path_signature_3 requires >= 2 rows and >= 1 col")
  }
  let d = path[0].length()
  let d2 = d * d
  let s1 = Array::make(d, 0.0)
  let s2 = Array::make(d2, 0.0)
  let s3 = Array::make(d2 * d, 0.0)
  let inv6 = 1.0 / 6.0
  for t = 1; t < n; t = t + 1 {
    let delta = Array::makei(d, i => path[t][i] - path[t - 1][i])
    for i = 0; i < d; i = i + 1 {
      let di = delta[i]
      let s1_i = s1[i]
      for j = 0; j < d; j = j + 1 {
        let dj = delta[j]
        let s2_ij = s2[i * d + j]
        let base = (i * d + j) * d
        for k = 0; k < d; k = k + 1 {
          let dk = delta[k]
          s3[base + k] += s2_ij * dk +
            0.5 * s1_i * dj * dk +
            inv6 * di * dj * dk
        }
      }
    }
    for i = 0; i < d; i = i + 1 {
      let di = delta[i]
      for j = 0; j < d; j = j + 1 {
        let dj = delta[j]
        s2[i * d + j] += s1[i] * dj + 0.5 * di * dj
      }
    }
    for i = 0; i < d; i = i + 1 {
      s1[i] += delta[i]
    }
  }
  let out = s1.copy()
  for v in s2 {
    out.push(v)
  }
  for v in s3 {
    out.push(v)
  }
  out
}
