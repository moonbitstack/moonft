// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Gamma-Poisson latent-topic encoder (`GapEnc`) for dirty high-cardinality string columns.
/// Extracts `n_components` dense topic activations and interpretable topic names.
pub struct GapEnc {
  n_components : Int32
  n_gram : Int32
  vocab : Map[String, Int32]
  vocab_terms : Array[String]
  topics : Array[Array[Double]]
  topic_names : Array[String]
  fitted : Bool
}

///|
pub fn GapEnc::new(
  n_components~ : Int32 = 8,
  n_gram~ : Int32 = 3,
) -> GapEnc raise @ml_spec.Refused {
  if n_components < 1 || n_gram < 1 {
    raise @ml_spec.Param("GapEnc requires n_components >= 1 and n_gram >= 1")
  }
  {
    n_components,
    n_gram,
    vocab: Map([]),
    vocab_terms: [],
    topics: [],
    topic_names: [],
    fitted: false,
  }
}

///|
pub fn GapEnc::topic_names(self : GapEnc) -> Array[String] {
  self.topic_names.copy()
}

///|
fn ngram_counts(s : String, n : Int32) -> Map[String, Double] {
  let chars = s.to_lower().to_array()
  let out : Map[String, Double] = Map([])
  if chars.length() < n {
    let k = s.to_lower()
    out[k] = 1.0
    return out
  }
  for i = 0; i <= chars.length() - n; i = i + 1 {
    let sb = StringBuilder()
    for j = 0; j < n; j = j + 1 {
      sb.write_char(chars[i + j])
    }
    let g = sb.to_string()
    out[g] = out.get(g).unwrap_or(0.0) + 1.0
  }
  out
}

///|
pub fn GapEnc::fit(
  self : GapEnc,
  cats : ArrayView[String],
  n_iter~ : Int32 = 8,
) -> GapEnc raise @ml_spec.Refused {
  if cats.length() == 0 {
    raise @ml_spec.Data("GapEnc::fit requires non-empty categories")
  }
  let vocab : Map[String, Int32] = Map([])
  let vocab_terms : Array[String] = []
  let doc_maps : Array[Map[String, Double]] = []
  for c in cats {
    let mc = ngram_counts(c, self.n_gram)
    for g in mc.keys() {
      if !vocab.contains(g) {
        vocab[g] = vocab_terms.length()
        vocab_terms.push(g)
      }
    }
    doc_maps.push(mc)
  }
  let n_docs = cats.length()
  let v = vocab_terms.length()
  let k = self.n_components
  // Initialize H (k x v) and W (n_docs x k) deterministically
  let h_mat = Array::makei(k, ki => {
    Array::makei(v, vi => {
      let seed = ((ki * 131 + vi * 17 + 7) % 97).to_double()
      0.1 + seed / 100.0
    })
  })
  let w_mat = Array::makei(n_docs, _ => Array::make(k, 1.0 / k.to_double()))
  // Multiplicative updates for Poisson NMF: X ≈ W H
  for _it = 0; _it < n_iter; _it = _it + 1 {
    let h_num = Array::makei(k, _ => Array::make(v, 0.0))
    let h_den = Array::make(k, 1.0e-9)
    for di = 0; di < n_docs; di = di + 1 {
      let mc = doc_maps[di]
      let row_w = w_mat[di]
      for ki = 0; ki < k; ki = ki + 1 {
        h_den[ki] += row_w[ki]
      }
      let next_w = Array::make(k, 0.0)
      for kv in mc {
        let vi = vocab[kv.0]
        let xij = kv.1
        let mut pred = 1.0e-9
        for ki = 0; ki < k; ki = ki + 1 {
          pred += row_w[ki] * h_mat[ki][vi]
        }
        let ratio = xij / pred
        for ki = 0; ki < k; ki = ki + 1 {
          next_w[ki] += ratio * h_mat[ki][vi]
          h_num[ki][vi] += ratio * row_w[ki]
        }
      }
      for ki = 0; ki < k; ki = ki + 1 {
        row_w[ki] = (row_w[ki] * next_w[ki]).max(1.0e-9)
      }
    }
    for ki = 0; ki < k; ki = ki + 1 {
      let mut row_sum = 1.0e-9
      for vi = 0; vi < v; vi = vi + 1 {
        let nv = (h_mat[ki][vi] * h_num[ki][vi] / h_den[ki]).max(1.0e-9)
        h_mat[ki][vi] = nv
        row_sum += nv
      }
      for vi = 0; vi < v; vi = vi + 1 {
        h_mat[ki][vi] /= row_sum
      }
    }
  }
  let topic_names : Array[String] = []
  for ki = 0; ki < k; ki = ki + 1 {
    let mut best_vi = 0
    let mut best_w = -1.0
    for vi = 0; vi < v; vi = vi + 1 {
      if h_mat[ki][vi] > best_w {
        best_w = h_mat[ki][vi]
        best_vi = vi
      }
    }
    let label = if v > 0 { vocab_terms[best_vi] } else { "\{ki}" }
    topic_names.push("topic:\{label}")
  }
  {
    n_components: k,
    n_gram: self.n_gram,
    vocab,
    vocab_terms,
    topics: h_mat,
    topic_names,
    fitted: true,
  }
}

///|
pub fn GapEnc::transform(
  self : GapEnc,
  cats : ArrayView[String],
) -> Array[Array[Double]] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("GapEnc is not fitted")
  }
  let k = self.n_components
  Array::makei(cats.length(), i => {
    let mc = ngram_counts(cats[i], self.n_gram)
    let act = Array::make(k, 0.0)
    for kv in mc {
      match self.vocab.get(kv.0) {
        Some(vi) =>
          for ki = 0; ki < k; ki = ki + 1 {
            act[ki] += kv.1 * self.topics[ki][vi]
          }
        None => ()
      }
    }
    act
  })
}

///|
/// Constant-memory rolling MinHash morphological similarity encoder (`MinHashEnc`).
pub struct MinHashEnc {
  n_components : Int32
  n_gram : Int32
}

///|
pub fn MinHashEnc::new(
  n_components~ : Int32 = 16,
  n_gram~ : Int32 = 3,
) -> MinHashEnc raise @ml_spec.Refused {
  if n_components < 1 || n_gram < 1 {
    raise @ml_spec.Param(
      "MinHashEnc requires n_components >= 1 and n_gram >= 1",
    )
  }
  { n_components, n_gram, }
}

///|
fn minhash_val(s : String, seed : UInt64) -> UInt64 {
  let mut h = seed
  for ch in s {
    h = h ^ ch.to_int().to_int64().reinterpret_as_uint64()
    h = h * 1099511628211UL
  }
  h
}

///|
pub fn MinHashEnc::transform(
  self : MinHashEnc,
  cats : ArrayView[String],
) -> Array[Array[Double]] {
  let k = self.n_components
  let denom = 18446744073709551615.0
  Array::makei(cats.length(), i => {
    let grams = ngram_counts(cats[i], self.n_gram)
    Array::makei(k, ki => {
      let seed = 14695981039346656037UL ^
        ((ki + 1).to_int64().reinterpret_as_uint64() * 0x9E3779B97F4A7C15UL)
      let mut min_h = 0xFFFFFFFFFFFFFFFFUL
      for g in grams.keys() {
        let hv = minhash_val(g, seed)
        if hv < min_h {
          min_h = hv
        }
      }
      min_h.to_double() / denom
    })
  })
}
