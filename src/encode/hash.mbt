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
/// Signed double-hash feature-hashing encoder projecting arbitrary categories into `n_components` columns.
pub struct HashingEncoder {
  n_components : Int32
  double_hash : Bool
}

///|
pub fn HashingEncoder::new(
  n_components~ : Int32 = 8,
  double_hash~ : Bool = true,
) -> HashingEncoder raise @ml_spec.Refused {
  if n_components <= 0 {
    raise @ml_spec.Param("n_components must be positive")
  }
  { n_components, double_hash, }
}

///|
fn fnv1a_hash(s : String, seed~ : UInt64 = 14695981039346656037UL) -> UInt64 {
  let mut h = seed
  for ch in s {
    h = h ^ ch.to_int().to_int64().reinterpret_as_uint64()
    h = h * 1099511628211UL
  }
  h
}

///|
fn hash_bucket_sign(
  s : String,
  n_components : Int32,
  double_hash : Bool,
) -> (Int32, Double) {
  let nc = n_components.to_int64().reinterpret_as_uint64()
  let h1 = fnv1a_hash(s)
  let bucket = (h1 % nc).to_int()
  let sign = if double_hash {
    let h2 = fnv1a_hash(s, seed=0x9E3779B97F4A7C15UL)
    if (h2 & 1UL) == 0UL {
      1.0
    } else {
      -1.0
    }
  } else if ((h1 >> 63) & 1UL) == 0UL {
    1.0
  } else {
    -1.0
  }
  (bucket, sign)
}

///|
pub fn HashingEncoder::transform_strings(
  self : HashingEncoder,
  cats : Array[String],
) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  for c in cats {
    let row = Array::make(self.n_components, 0.0)
    let (bucket, sign) = hash_bucket_sign(
      c,
      self.n_components,
      self.double_hash,
    )
    row[bucket] = sign
    out.push(row)
  }
  out
}

///|
pub impl @ml_spec.Transformer for HashingEncoder with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for HashingEncoder with fn transform(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row = Array::make(self.n_components, 0.0)
    for j = 0; j < m; j = j + 1 {
      let (bucket, sign) = hash_bucket_sign(
        "\{j}:\{rows[i][j]}",
        self.n_components,
        self.double_hash,
      )
      row[bucket] = row[bucket] + sign
    }
    out.push(row)
  }
  @spec.from_rows(out)
}

///|
/// Extract character n-gram set from a string for typo-tolerant similarity encoding.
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
/// Prototype similarity encoder handling dirty/typo category strings.
pub struct SimEnc {
  prototypes : Array[String]
  proto_grams : Array[Map[String, Bool]]
  n_gram : Int32
}

///|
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
/// Groups infrequent categories below `tol` frequency (or beyond `max_categories`) into `replace_with`.
pub struct RareLabelEncoder {
  tol : Double
  max_categories : Int32
  replace_with : String
  kept : Map[String, Map[String, Bool]]
  cols : Array[String]
  fitted : Bool
}

///|
pub fn RareLabelEncoder::new(
  tol~ : Double = 0.05,
  max_categories~ : Int32 = 100,
  replace_with~ : String = "Rare",
) -> RareLabelEncoder {
  { tol, max_categories, replace_with, kept: Map([]), cols: [], fitted: false, }
}

///|
pub impl @spec.FrameTransformer for RareLabelEncoder with fn fit_df(
  self,
  df,
  cols,
) {
  let kept : Map[String, Map[String, Bool]] = Map([])
  let n = df.height().to_double()
  for cname in cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let cnts : Map[String, Int32] = Map([])
    for r = 0; r < s.len(); r = r + 1 {
      let k = s.get(r).to_display()
      cnts[k] = cnts.get(k).unwrap_or(0) + 1
    }
    let ranked : Array[(Int32, String)] = []
    for kv in cnts {
      if kv.1.to_double() / n >= self.tol {
        ranked.push((kv.1, kv.0))
      }
    }
    ranked.sort_by(fn(a, b) {
      if a.0 > b.0 {
        -1
      } else if a.0 < b.0 {
        1
      } else {
        a.1.compare(b.1)
      }
    })
    let allow : Map[String, Bool] = Map([])
    let limit = if ranked.length() < self.max_categories {
      ranked.length()
    } else {
      self.max_categories
    }
    for i = 0; i < limit; i = i + 1 {
      allow[ranked[i].1] = true
    }
    kept[cname] = allow
  }
  {
    tol: self.tol,
    max_categories: self.max_categories,
    replace_with: self.replace_with,
    kept,
    cols: cols.copy(),
    fitted: true,
  }
}

///|
pub impl @spec.FrameTransformer for RareLabelEncoder with fn transform_df(
  self,
  df,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("RareLabelEncoder is not fitted")
  }
  let mut out = df
  for cname in self.cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let allow = self.kept.get(cname).unwrap_or(Map([]))
    let vals : Array[String] = []
    for r = 0; r < s.len(); r = r + 1 {
      let k = s.get(r).to_display()
      vals.push(if allow.contains(k) { k } else { self.replace_with })
    }
    out = out.with_column(@col.Series::from_str(cname, vals)) catch {
      e => raise @ml_spec.Data(e.message())
    }
  }
  out
}

///|
pub impl @pipe.FrameTransform for RareLabelEncoder with fn transform_frame(
  self,
  df,
) {
  @spec.FrameTransformer::transform_df(self, df) catch {
    e => raise @col.Broken(e.message())
  }
}
