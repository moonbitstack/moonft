// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Unsupervised frequency/proportion categorical encoder (`FreqEnc`).
pub struct FreqEnc {
  normalize : Bool
  counts : Map[String, Double]
  total : Double
}

///|
/// Fit a `FreqEnc` over categorical strings `cats`.
pub fn FreqEnc::fit(
  cats : ArrayView[String],
  normalize~ : Bool = true,
) -> FreqEnc {
  let counts : Map[String, Double] = Map([])
  for c in cats {
    counts[c] = counts.get(c).unwrap_or(0.0) + 1.0
  }
  { normalize, counts, total: cats.length().to_double().max(1.0), }
}

///|
/// Encode each category into its observed training frequency or proportion.
pub fn FreqEnc::transform(
  self : FreqEnc,
  cats : ArrayView[String],
) -> Array[Double] {
  Array::makei(cats.length(), i => {
    let raw = self.counts.get(cats[i]).unwrap_or(0.0)
    if self.normalize {
      raw / self.total
    } else {
      raw
    }
  })
}

///|
/// Extract character trigram set from a string for typo-tolerant similarity encoding.
fn char_ngrams(s : String, n : Int32) -> Map[String, Bool] {
  let chars = s.to_array()
  let out : Map[String, Bool] = Map([])
  if chars.length() < n {
    out[s] = true
    return out
  }
  for i = 0; i <= chars.length() - n; i = i + 1 {
    let sb = StringBuilder()
    for j = 0; j < n; j = j + 1 {
      sb.write_char(chars[i + j])
    }
    out[sb.to_string()] = true
  }
  out
}

///|
/// Jaccard similarity between two character n-gram sets.
fn ngram_jaccard(a : Map[String, Bool], b : Map[String, Bool]) -> Double {
  let mut inter = 0
  let mut union_ = b.length()
  for k in a.keys() {
    if b.contains(k) {
      inter += 1
    } else {
      union_ += 1
    }
  }
  if union_ == 0 {
    0.0
  } else {
    inter.to_double() / union_.to_double()
  }
}

///|
/// Prototype similarity encoder (`skrub` `SimilarityEncoder`) handling dirty/typo category strings.
pub struct SimEnc {
  prototypes : Array[String]
  proto_grams : Array[Map[String, Bool]]
  n_gram : Int32
}

///|
/// Fit a `SimEnc` using unique observed strings as prototypes.
pub fn SimEnc::fit(cats : ArrayView[String], n_gram~ : Int32 = 3) -> SimEnc {
  let seen : Map[String, Bool] = Map([])
  let prototypes : Array[String] = []
  let proto_grams : Array[Map[String, Bool]] = []
  for c in cats {
    if !seen.contains(c) {
      seen[c] = true
      prototypes.push(c)
      proto_grams.push(char_ngrams(c.to_lower(), n_gram))
    }
  }
  { prototypes, proto_grams, n_gram, }
}

///|
/// Transform each string into its similarity vector against fitted prototypes.
pub fn SimEnc::transform(
  self : SimEnc,
  cats : ArrayView[String],
) -> Array[Array[Double]] {
  Array::makei(cats.length(), i => {
    let g = char_ngrams(cats[i].to_lower(), self.n_gram)
    Array::makei(self.proto_grams.length(), j => {
      ngram_jaccard(g, self.proto_grams[j])
    })
  })
}

///|
/// Monotonic optimal WOE bin result (`optbinning` style).
pub(all) struct OptBinResult {
  edges : Array[Double]
  event_rates : Array[Double]
  woes : Array[Double]
  iv : Double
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
  let bin_pos : Array[Double] = []
  let bin_neg : Array[Double] = []
  let bin_max : Array[Double] = []
  let k = if n_prebins < n { n_prebins } else { n }
  for b = 0; b < k; b = b + 1 {
    let lo = b * n / k
    let hi = (b + 1) * n / k
    let mut bp = 0.0
    let mut bn = 0.0
    for i = lo; i < hi; i = i + 1 {
      if pairs[i].1 == 1 {
        bp += 1.0
      } else {
        bn += 1.0
      }
    }
    bin_pos.push(bp)
    bin_neg.push(bn)
    bin_max.push(pairs[hi - 1].0)
    // Merge adjacent violators to guarantee strict monotonicity.
    while bin_pos.length() >= 2 {
      let m = bin_pos.length()
      let r0 = bin_pos[m - 2] / (bin_pos[m - 2] + bin_neg[m - 2]).max(1.0)
      let r1 = bin_pos[m - 1] / (bin_pos[m - 1] + bin_neg[m - 1]).max(1.0)
      let bad = if increasing { r0 > r1 } else { r0 < r1 }
      if bad {
        let p_last = bin_pos.pop().unwrap()
        let n_last = bin_neg.pop().unwrap()
        let mx_last = bin_max.pop().unwrap()
        bin_pos[m - 2] += p_last
        bin_neg[m - 2] += n_last
        bin_max[m - 2] = mx_last
      } else {
        break
      }
    }
  }
  let edges : Array[Double] = []
  let event_rates : Array[Double] = []
  let woes : Array[Double] = []
  let mut iv = 0.0
  let eps = 0.5
  let tp = (tot_pos + eps * bin_pos.length().to_double()).max(1.0)
  let tn = (tot_neg + eps * bin_neg.length().to_double()).max(1.0)
  for b = 0; b < bin_pos.length(); b = b + 1 {
    if b + 1 < bin_pos.length() {
      edges.push(bin_max[b])
    }
    let cnt = (bin_pos[b] + bin_neg[b]).max(1.0)
    event_rates.push(bin_pos[b] / cnt)
    let dp = (bin_pos[b] + eps) / tp
    let dn = (bin_neg[b] + eps) / tn
    let w = @math.ln(dp / dn)
    woes.push(w)
    iv += (dp - dn) * w
  }
  { edges, event_rates, woes, iv, }
}

///|
/// Convert a feature log-odds / WOE score into a standard PDO credit scorecard integer point delta.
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
