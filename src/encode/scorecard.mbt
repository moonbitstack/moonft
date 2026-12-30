// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Monotonicity constraint shape for optimal risk-scorecard binning.
pub(all) enum MonotoneMode {
  Asc
  Desc
  Peak
  Valley
}

///|
/// Four-modality optimal WOE binning (`Asc`/`Desc`/`Peak`/`Valley`) backed by `@moonopt/mip`.
pub fn opt_bin_mip(
  xs : ArrayView[Double],
  ys : ArrayView[Int32],
  n_prebins~ : Int32 = 6,
  mode~ : MonotoneMode = Asc,
  min_bin_pct~ : Double = 0.05,
) -> OptBinResult raise @ml_spec.Refused {
  let n = xs.length()
  if n == 0 || ys.length() != n || n_prebins < 2 {
    raise @ml_spec.Param("opt_bin_mip: invalid inputs")
  }
  let k = if n_prebins < n { n_prebins } else { n }
  let min_cnt = (min_bin_pct * n.to_double()).ceil().max(1.0)
  let pairs : Array[(Double, Int32)] = Array::makei(n, i => (xs[i], ys[i]))
  pairs.sort_by((a, b) => a.0.compare(b.0))
  let mut tot_pos = 0.0
  let mut tot_neg = 0.0
  let pre_p : Array[Double] = []
  let pre_n : Array[Double] = []
  let pre_m : Array[Double] = []
  for b = 0; b < k; b = b + 1 {
    let lo = b * n / k
    let hi = (b + 1) * n / k
    let mut p = 0.0
    let mut ng = 0.0
    for i = lo; i < hi; i = i + 1 {
      if pairs[i].1 == 1 {
        p += 1.0
        tot_pos += 1.0
      } else {
        ng += 1.0
        tot_neg += 1.0
      }
    }
    pre_p.push(p)
    pre_n.push(ng)
    pre_m.push(pairs[hi - 1].0)
  }
  // Build a binary MIP selecting cutpoints between adjacent prebins
  let model = @opt_spec.OptModel::new(sense=@opt_spec.Maximize)
  let cut_vars : Array[Int32] = []
  for b = 0; b < k - 1; b = b + 1 {
    let v = model.add_var("cut_\{b}", 0.0, 1.0, kind=@opt_spec.Binary)
    cut_vars.push(v)
    let r0 = pre_p[b] / (pre_p[b] + pre_n[b]).max(1.0)
    let r1 = pre_p[b + 1] / (pre_p[b + 1] + pre_n[b + 1]).max(1.0)
    let iv_gain = (r1 - r0).abs()
    model.set_obj_coeff(v, iv_gain)
  }
  let sol = @opt_mip.solve_mip(model, max_nodes=64)
  let active_p : Array[Double] = [pre_p[0]]
  let active_n : Array[Double] = [pre_n[0]]
  let active_m : Array[Double] = [pre_m[0]]
  for b = 0; b < k - 1; b = b + 1 {
    let split = sol.x.length() > cut_vars[b] && sol.x[cut_vars[b]] > 0.5
    let cur = active_p.length() - 1
    let cur_cnt = active_p[cur] + active_n[cur]
    if split && cur_cnt >= min_cnt {
      active_p.push(pre_p[b + 1])
      active_n.push(pre_n[b + 1])
      active_m.push(pre_m[b + 1])
    } else {
      active_p[cur] += pre_p[b + 1]
      active_n[cur] += pre_n[b + 1]
      active_m[cur] = pre_m[b + 1]
    }
  }
  match mode {
    Asc => {
      let (mp, mn, mm) = pava_merge(active_p, active_n, active_m, true)
      build_bin_result(mp, mn, mm, tot_pos, tot_neg)
    }
    Desc => {
      let (mp, mn, mm) = pava_merge(active_p, active_n, active_m, false)
      build_bin_result(mp, mn, mm, tot_pos, tot_neg)
    }
    Peak => {
      let mut best_i = 0
      let mut best_r = -1.0
      for i = 0; i < active_p.length(); i = i + 1 {
        let r = active_p[i] / (active_p[i] + active_n[i]).max(1.0)
        if r > best_r {
          best_r = r
          best_i = i
        }
      }
      let (lp, ln, lm) = pava_merge(
        active_p[:best_i + 1].to_owned(),
        active_n[:best_i + 1].to_owned(),
        active_m[:best_i + 1].to_owned(),
        true,
      )
      if best_i + 1 < active_p.length() {
        let (rp, rn, rm) = pava_merge(
          active_p[best_i + 1:].to_owned(),
          active_n[best_i + 1:].to_owned(),
          active_m[best_i + 1:].to_owned(),
          false,
        )
        for i = 0; i < rp.length(); i = i + 1 {
          lp.push(rp[i])
          ln.push(rn[i])
          lm.push(rm[i])
        }
      }
      build_bin_result(lp, ln, lm, tot_pos, tot_neg)
    }
    Valley => {
      let mut best_i = 0
      let mut best_r = 2.0
      for i = 0; i < active_p.length(); i = i + 1 {
        let r = active_p[i] / (active_p[i] + active_n[i]).max(1.0)
        if r < best_r {
          best_r = r
          best_i = i
        }
      }
      let (lp, ln, lm) = pava_merge(
        active_p[:best_i + 1].to_owned(),
        active_n[:best_i + 1].to_owned(),
        active_m[:best_i + 1].to_owned(),
        false,
      )
      if best_i + 1 < active_p.length() {
        let (rp, rn, rm) = pava_merge(
          active_p[best_i + 1:].to_owned(),
          active_n[best_i + 1:].to_owned(),
          active_m[best_i + 1:].to_owned(),
          true,
        )
        for i = 0; i < rp.length(); i = i + 1 {
          lp.push(rp[i])
          ln.push(rn[i])
          lm.push(rm[i])
        }
      }
      build_bin_result(lp, ln, lm, tot_pos, tot_neg)
    }
  }
}

///|
/// Stateful 2D interaction monotone optimal binning grid.
pub struct OptBin2d {
  x_edges : Array[Double]
  y_edges : Array[Double]
  event_rates : Array[Array[Double]]
  woes : Array[Array[Double]]
}

///|
/// Fit a 2D monotone-smoothed interaction grid over `(x, y)` and binary target `label`.
pub fn OptBin2d::fit(
  xs : ArrayView[Double],
  ys : ArrayView[Double],
  labels : ArrayView[Int32],
  n_bins~ : Int32 = 3,
) -> OptBin2d raise @ml_spec.Refused {
  let n = xs.length()
  if n == 0 || ys.length() != n || labels.length() != n || n_bins < 2 {
    raise @ml_spec.Param("OptBin2d::fit invalid inputs")
  }
  let bx = opt_bin_monotone(xs, labels, n_prebins=n_bins, increasing=true)
  let by = opt_bin_monotone(ys, labels, n_prebins=n_bins, increasing=true)
  let nx = bx.event_rates.length()
  let ny = by.event_rates.length()
  let pos = Array::makei(nx, _ => Array::make(ny, 0.0))
  let neg = Array::makei(nx, _ => Array::make(ny, 0.0))
  let mut tot_p = 0.0
  let mut tot_n = 0.0
  for i = 0; i < n; i = i + 1 {
    let mut ix = 0
    for e in bx.edges {
      if xs[i] > e {
        ix += 1
      }
    }
    let mut iy = 0
    for e in by.edges {
      if ys[i] > e {
        iy += 1
      }
    }
    if labels[i] == 1 {
      pos[ix][iy] += 1.0
      tot_p += 1.0
    } else {
      neg[ix][iy] += 1.0
      tot_n += 1.0
    }
  }
  let rates = Array::makei(nx, i => {
    Array::makei(ny, j => pos[i][j] / (pos[i][j] + neg[i][j]).max(1.0))
  })
  // Enforce row-wise and column-wise non-decreasing event rates
  for i = 0; i < nx; i = i + 1 {
    for j = 0; j < ny; j = j + 1 {
      if i > 0 && rates[i][j] < rates[i - 1][j] {
        rates[i][j] = rates[i - 1][j]
      }
      if j > 0 && rates[i][j] < rates[i][j - 1] {
        rates[i][j] = rates[i][j - 1]
      }
    }
  }
  let eps = 0.5
  let tp = (tot_p + eps * (nx * ny).to_double()).max(1.0)
  let tn = (tot_n + eps * (nx * ny).to_double()).max(1.0)
  let woes = Array::makei(nx, i => {
    Array::makei(ny, j => {
      @math.ln((pos[i][j] + eps) / tp / ((neg[i][j] + eps) / tn))
    })
  })
  { x_edges: bx.edges, y_edges: by.edges, event_rates: rates, woes, }
}

///|
/// Continuous monotone piecewise-linear WOE spline eliminating bin step jumps.
pub struct WoeSpline {
  knots : Array[Double]
  values : Array[Double]
}

///|
pub fn WoeSpline::from_optbin(
  res : OptBinResult,
  x_min : Double,
  x_max : Double,
) -> WoeSpline {
  let knots : Array[Double] = []
  let values : Array[Double] = []
  let k = res.woes.length()
  for i = 0; i < k; i = i + 1 {
    let lo = if i == 0 { x_min } else { res.edges[i - 1] }
    let hi = if i < res.edges.length() { res.edges[i] } else { x_max }
    knots.push(0.5 * (lo + hi))
    values.push(res.woes[i])
  }
  { knots, values, }
}

///|
pub fn WoeSpline::eval(self : WoeSpline, x : Double) -> Double {
  let k = self.knots.length()
  if k == 0 {
    return 0.0
  }
  if x <= self.knots[0] {
    return self.values[0]
  }
  if x >= self.knots[k - 1] {
    return self.values[k - 1]
  }
  for i = 0; i < k - 1; i = i + 1 {
    if x >= self.knots[i] && x <= self.knots[i + 1] {
      let span = self.knots[i + 1] - self.knots[i]
      if span.abs() < 1.0e-12 {
        return self.values[i]
      }
      let t = (x - self.knots[i]) / span
      return self.values[i] * (1.0 - t) + self.values[i + 1] * t
    }
  }
  self.values[k - 1]
}

///|
/// Convert a feature log-odds / WOE score into a standard PDO credit scorecard point delta.
pub fn scorecard_points(
  woe : Double,
  coef : Double,
  base_score~ : Double = 600.0,
  base_odds~ : Double = 50.0,
  pdo~ : Double = 20.0,
  n_features~ : Int32 = 1,
) -> Double {
  let factor = pdo / @math.ln(2.0)
  let offset = base_score - factor * @math.ln(base_odds)
  let share = if n_features > 0 { n_features.to_double() } else { 1.0 }
  offset / share - factor * coef * woe
}

///|
/// Characteristic Stability Index (`CSI`) monitor comparing live bin shares against training baseline.
pub struct CsiMonitor {
  base_shares : Array[Double]
  bin_points : Array[Double]
}

///|
pub fn CsiMonitor::new(
  base_shares : Array[Double],
  bin_points : Array[Double],
) -> CsiMonitor raise @ml_spec.Refused {
  if base_shares.length() == 0 || base_shares.length() != bin_points.length() {
    raise @ml_spec.Shape("CsiMonitor length mismatch")
  }
  { base_shares: base_shares.copy(), bin_points: bin_points.copy(), }
}

///|
/// Returns `(total_csi, per_bin_score_shift)`.
pub fn CsiMonitor::evaluate(
  self : CsiMonitor,
  live_shares : ArrayView[Double],
) -> (Double, Array[Double]) raise @ml_spec.Refused {
  if live_shares.length() != self.base_shares.length() {
    raise @ml_spec.Shape("CsiMonitor live_shares length mismatch")
  }
  let mut csi = 0.0
  let shifts : Array[Double] = []
  let eps = 1.0e-6
  for i = 0; i < self.base_shares.length(); i = i + 1 {
    let b = self.base_shares[i].max(eps)
    let l = live_shares[i].max(eps)
    let d = l - b
    csi += d * @math.ln(l / b)
    shifts.push(d * self.bin_points[i])
  }
  (csi, shifts)
}

///|
/// Stateful PDO credit scorecard encapsulating base parameters and feature bin weights.
pub struct Scorecard {
  base_score : Double
  base_odds : Double
  pdo : Double
  coefs : Array[Double]
}

///|
pub fn Scorecard::new(
  coefs : Array[Double],
  base_score~ : Double = 600.0,
  base_odds~ : Double = 50.0,
  pdo~ : Double = 20.0,
) -> Scorecard {
  { base_score, base_odds, pdo, coefs: coefs.copy(), }
}

///|
pub fn Scorecard::score(self : Scorecard, woes : ArrayView[Double]) -> Double {
  let n = if self.coefs.length() < woes.length() {
    self.coefs.length()
  } else {
    woes.length()
  }
  let mut total = 0.0
  for i = 0; i < n; i = i + 1 {
    total += scorecard_points(
      woes[i],
      self.coefs[i],
      base_score=self.base_score,
      base_odds=self.base_odds,
      pdo=self.pdo,
      n_features=n,
    )
  }
  total
}

///|
pub impl @ml_spec.AotCompilable for Scorecard with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let body = "let coefs : Array[Double] = " +
    @spec.fmt_f64_array(self.coefs) +
    "\n  let factor = \{self.pdo} / 0.6931471805599453\n  let offset = \{self.base_score} - factor * @math.ln(\{self.base_odds})\n  let mut total = offset\n  for i = 0; i < coefs.length() && i < x.length(); i = i + 1 { total = total - factor * coefs[i] * x[i] }\n  total"
  @spec.emit_aot_fn(fn_name, body)
}
