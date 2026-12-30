///|
/// Weight-of-Evidence (`ln(%events / %non_events)`) and Information Value encoder for binary targets.
pub struct WoeEncoder {
  reg : Double
  woe : Map[String, Double]
  iv : Double
}

///|
pub fn WoeEncoder::new(reg~ : Double = 0.5) -> WoeEncoder {
  { reg, woe: Map([]), iv: 0.0, }
}

///|
pub fn WoeEncoder::information_value(self : WoeEncoder) -> Double {
  self.iv
}

///|
pub fn WoeEncoder::woe_table(self : WoeEncoder) -> Map[String, Double] {
  self.woe.copy()
}

///|
pub fn WoeEncoder::fit(
  self : WoeEncoder,
  cats : Array[String],
  y_binary : Array[Int32],
) -> WoeEncoder raise @ml_spec.Refused {
  if cats.length() != y_binary.length() || cats.length() == 0 {
    raise @ml_spec.Shape("WoeEncoder length mismatch")
  }
  let pos : Map[String, Double] = Map([])
  let neg : Map[String, Double] = Map([])
  let mut tot_pos = 0.0
  let mut tot_neg = 0.0
  for i = 0; i < cats.length(); i = i + 1 {
    let k = cats[i]
    if y_binary[i] > 0 {
      pos[k] = pos.get(k).unwrap_or(0.0) + 1.0
      tot_pos = tot_pos + 1.0
    } else {
      neg[k] = neg.get(k).unwrap_or(0.0) + 1.0
      tot_neg = tot_neg + 1.0
    }
  }
  let woe_map : Map[String, Double] = Map([])
  let mut iv = 0.0
  let seen : Map[String, Bool] = Map([])
  for k in cats {
    if !seen.contains(k) {
      seen[k] = true
      let p_pos = (pos.get(k).unwrap_or(0.0) + self.reg) / (tot_pos + self.reg)
      let p_neg = (neg.get(k).unwrap_or(0.0) + self.reg) / (tot_neg + self.reg)
      let w = @math.ln(p_pos / p_neg)
      woe_map[k] = w
      iv = iv + (p_pos - p_neg) * w
    }
  }
  { reg: self.reg, woe: woe_map, iv, }
}

///|
pub fn WoeEncoder::transform(
  self : WoeEncoder,
  cats : Array[String],
) -> Array[Double] {
  let out : Array[Double] = []
  for c in cats {
    out.push(self.woe.get(c).unwrap_or(0.0))
  }
  out
}

///|
pub impl @ml_spec.AotCompilable for WoeEncoder with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let vals : Array[Double] = []
  for kv in self.woe {
    vals.push(kv.1)
  }
  let body = "let table = " +
    @spec.fmt_f64_array(vals) +
    "\n  let _ = x\n  let mut acc = 0.0\n  for v in table { acc = acc + v }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}

///|
/// Monotonic optimal WOE bin result.
pub(all) struct OptBinResult {
  edges : Array[Double]
  event_rates : Array[Double]
  woes : Array[Double]
  iv : Double
}

///|
fn pava_merge(
  pos : Array[Double],
  neg : Array[Double],
  maxs : Array[Double],
  increasing : Bool,
) -> (Array[Double], Array[Double], Array[Double]) {
  let bp : Array[Double] = []
  let bn : Array[Double] = []
  let bm : Array[Double] = []
  for i = 0; i < pos.length(); i = i + 1 {
    bp.push(pos[i])
    bn.push(neg[i])
    bm.push(maxs[i])
    while bp.length() >= 2 {
      let m = bp.length()
      let r0 = bp[m - 2] / (bp[m - 2] + bn[m - 2]).max(1.0)
      let r1 = bp[m - 1] / (bp[m - 1] + bn[m - 1]).max(1.0)
      let bad = if increasing { r0 > r1 } else { r0 < r1 }
      if bad {
        let pl = bp.pop().unwrap()
        let nl = bn.pop().unwrap()
        let ml = bm.pop().unwrap()
        bp[m - 2] += pl
        bn[m - 2] += nl
        bm[m - 2] = ml
      } else {
        break
      }
    }
  }
  (bp, bn, bm)
}

///|
fn build_bin_result(
  bp : Array[Double],
  bn : Array[Double],
  bm : Array[Double],
  tot_pos : Double,
  tot_neg : Double,
) -> OptBinResult {
  let edges : Array[Double] = []
  let event_rates : Array[Double] = []
  let woes : Array[Double] = []
  let mut iv = 0.0
  let eps = 0.5
  let tp = (tot_pos + eps * bp.length().to_double()).max(1.0)
  let tn = (tot_neg + eps * bn.length().to_double()).max(1.0)
  for b = 0; b < bp.length(); b = b + 1 {
    if b + 1 < bp.length() {
      edges.push(bm[b])
    }
    let cnt = (bp[b] + bn[b]).max(1.0)
    event_rates.push(bp[b] / cnt)
    let dp = (bp[b] + eps) / tp
    let dn = (bn[b] + eps) / tn
    let w = @math.ln(dp / dn)
    woes.push(w)
    iv += (dp - dn) * w
  }
  { edges, event_rates, woes, iv, }
}

///|
/// Fit a strictly monotone WOE optimal binning via PAVA adjacent-violator merging.
pub fn opt_bin_monotone(
  xs : ArrayView[Double],
  ys : ArrayView[Int32],
  n_prebins~ : Int32 = 5,
  increasing~ : Bool = true,
) -> OptBinResult raise @ml_spec.Refused {
  let n = xs.length()
  if n == 0 || ys.length() != n || n_prebins < 2 {
    raise @ml_spec.Param("opt_bin_monotone: invalid inputs")
  }
  let pairs : Array[(Double, Int32)] = Array::makei(n, i => (xs[i], ys[i]))
  pairs.sort_by((a, b) => a.0.compare(b.0))
  let mut tot_pos = 0.0
  let mut tot_neg = 0.0
  for p in pairs {
    if p.1 == 1 {
      tot_pos += 1.0
    } else {
      tot_neg += 1.0
    }
  }
  let bp : Array[Double] = []
  let bn : Array[Double] = []
  let bm : Array[Double] = []
  let k = if n_prebins < n { n_prebins } else { n }
  for b = 0; b < k; b = b + 1 {
    let lo = b * n / k
    let hi = (b + 1) * n / k
    let mut p = 0.0
    let mut ng = 0.0
    for i = lo; i < hi; i = i + 1 {
      if pairs[i].1 == 1 {
        p += 1.0
      } else {
        ng += 1.0
      }
    }
    bp.push(p)
    bn.push(ng)
    bm.push(pairs[hi - 1].0)
  }
  let (mp, mn, mm) = pava_merge(bp, bn, bm, increasing)
  build_bin_result(mp, mn, mm, tot_pos, tot_neg)
}
