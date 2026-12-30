// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Lightweight whitespace TF-IDF vectorizer for short tabular text columns.
pub struct TfidfFeat {
  vocab : Map[String, Int32]
  idf : Array[Double]
}

///|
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

///|
/// Automatic column-type dispatching dirty-table vectorizer (`TableVec`).
pub struct TableVec {
  high_card_threshold : Int32
  n_gap : Int32
  num_cols : Array[String]
  freq_cols : Array[(String, FreqEnc)]
  gap_cols : Array[(String, GapEnc)]
  fitted : Bool
}

///|
pub fn TableVec::new(
  high_card_threshold~ : Int32 = 20,
  n_gap~ : Int32 = 4,
) -> TableVec {
  {
    high_card_threshold,
    n_gap,
    num_cols: [],
    freq_cols: [],
    gap_cols: [],
    fitted: false,
  }
}

///|
pub fn TableVec::fit_df(
  self : TableVec,
  df : @col.DataFrame,
) -> TableVec raise @ml_spec.Refused {
  let num_cols : Array[String] = []
  let freq_cols : Array[(String, FreqEnc)] = []
  let gap_cols : Array[(String, GapEnc)] = []
  for cname in df.column_names() {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let mut is_num = false
    let strs : Array[String] = []
    let uniq : Map[String, Bool] = Map([])
    for r = 0; r < s.len(); r = r + 1 {
      match s.get(r).as_f64() {
        Some(_) => is_num = true
        None => {
          let t = s.get(r).to_display()
          strs.push(t)
          uniq[t] = true
        }
      }
    }
    if is_num {
      num_cols.push(cname)
    } else if uniq.length() <= self.high_card_threshold {
      freq_cols.push((cname, FreqEnc::fit(strs[:])))
    } else {
      let g = GapEnc::new(n_components=self.n_gap).fit(strs[:])
      gap_cols.push((cname, g))
    }
  }
  {
    high_card_threshold: self.high_card_threshold,
    n_gap: self.n_gap,
    num_cols,
    freq_cols,
    gap_cols,
    fitted: true,
  }
}

///|
pub fn TableVec::transform_df(
  self : TableVec,
  df : @col.DataFrame,
) -> @col.DataFrame raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("TableVec is not fitted")
  }
  let cols : Array[@col.Series] = []
  for cname in self.num_cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let vals : Array[Double] = Array::makei(s.len(), r => {
      s.get(r).as_f64().unwrap_or(0.0)
    })
    cols.push(@col.Series::from_f64(cname, vals))
  }
  for pair in self.freq_cols {
    let s = df.column(pair.0) catch { e => raise @ml_spec.Data(e.message()) }
    let strs : Array[String] = Array::makei(s.len(), r => s.get(r).to_display())
    cols.push(
      @col.Series::from_f64("\{pair.0}_freq", pair.1.transform(strs[:])),
    )
  }
  for pair in self.gap_cols {
    let s = df.column(pair.0) catch { e => raise @ml_spec.Data(e.message()) }
    let strs : Array[String] = Array::makei(s.len(), r => s.get(r).to_display())
    let mat = pair.1.transform(strs[:])
    for k = 0; k < pair.1.n_components; k = k + 1 {
      let vals = Array::makei(mat.length(), r => mat[r][k])
      cols.push(@col.Series::from_f64("\{pair.0}_gap\{k}", vals))
    }
  }
  @col.DataFrame::new(cols) catch {
    e => raise @ml_spec.Data(e.message())
  }
}

///|
pub impl @pipe.FrameTransform for TableVec with fn transform_frame(self, df) {
  self.transform_df(df) catch {
    e => raise @col.Broken(e.message())
  }
}
