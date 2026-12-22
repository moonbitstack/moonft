// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Lightweight whitespace TF-IDF vectorizer for short tabular text columns (`skrub` companion).
pub struct TfidfFeat {
  vocab : Map[String, Int32]
  idf : Array[Double]
}

///|
/// Split a document into lowercase whitespace tokens.
fn tokenize_ws(doc : String) -> Array[String] {
  let out : Array[String] = []
  let sb = StringBuilder()
  for ch in doc.to_lower() {
    if ch == ' ' || ch == '\t' || ch == '\n' || ch == ',' || ch == '.' {
      if sb.to_string().length() > 0 {
        out.push(sb.to_string())
        sb.reset()
      }
    } else {
      sb.write_char(ch)
    }
  }
  if sb.to_string().length() > 0 {
    out.push(sb.to_string())
  }
  out
}

///|
/// Fit a `TfidfFeat` vocabulary and smoothed IDF vector over `docs`.
pub fn TfidfFeat::fit(docs : ArrayView[String]) -> TfidfFeat {
  let n_docs = docs.length().to_double().max(1.0)
  let vocab : Map[String, Int32] = Map([])
  let df : Array[Double] = []
  for d in docs {
    let seen : Map[String, Bool] = Map([])
    for tok in tokenize_ws(d) {
      let id = match vocab.get(tok) {
        Some(existing) => existing
        None => {
          let next = vocab.length()
          vocab[tok] = next
          df.push(0.0)
          next
        }
      }
      if !seen.contains(tok) {
        seen[tok] = true
        df[id] += 1.0
      }
    }
  }
  let idf = Array::makei(df.length(), i => {
    @math.ln((1.0 + n_docs) / (1.0 + df[i])) + 1.0
  })
  { vocab, idf, }
}

///|
/// Transform documents into L2-normalized dense TF-IDF rows.
pub fn TfidfFeat::transform(
  self : TfidfFeat,
  docs : ArrayView[String],
) -> Array[Array[Double]] {
  let v = self.idf.length()
  Array::makei(docs.length(), i => {
    let row = Array::make(v, 0.0)
    for tok in tokenize_ws(docs[i]) {
      match self.vocab.get(tok) {
        Some(id) => row[id] += 1.0
        None => ()
      }
    }
    let mut norm2 = 0.0
    for j = 0; j < v; j = j + 1 {
      row[j] = row[j] * self.idf[j]
      norm2 += row[j] * row[j]
    }
    let norm = norm2.sqrt()
    if norm > 1.0e-12 {
      for j = 0; j < v; j = j + 1 {
        row[j] = row[j] / norm
      }
    }
    row
  })
}
