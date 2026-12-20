///|
/// Supervised optimal-split discretizer with optional Pool-Adjacent-Violators monotone merge.
pub struct DecisionTreeDiscretizer {
  max_bins : Int32
  min_samples_leaf : Int32
  monotone : Bool
  edges : Array[Array[Double]]
  means : Array[Array[Double]]
  fitted : Bool
}

///|
pub fn DecisionTreeDiscretizer::new(
  max_bins~ : Int32 = 4,
  min_samples_leaf~ : Int32 = 2,
  monotone~ : Bool = false,
) -> DecisionTreeDiscretizer raise @ml_spec.Refused {
  if max_bins < 2 || min_samples_leaf < 1 {
    raise @ml_spec.Param(
      "DecisionTreeDiscretizer requires max_bins >= 2 and min_samples_leaf >= 1",
    )
  }
  { max_bins, min_samples_leaf, monotone, edges: [], means: [], fitted: false, }
}

///|
pub fn DecisionTreeDiscretizer::bin_edges(
  self : DecisionTreeDiscretizer,
) -> Array[Array[Double]] {
  self.edges.copy()
}

///|
pub fn DecisionTreeDiscretizer::bin_means(
  self : DecisionTreeDiscretizer,
) -> Array[Array[Double]] {
  self.means.copy()
}

///|
pub fn DecisionTreeDiscretizer::feature_names_out(
  self : DecisionTreeDiscretizer,
  input_names : Array[String],
) -> Array[String] {
  let _ = self.fitted
  input_names.copy()
}

///|
fn seg_sse(pairs : Array[(Double, Double)], lo : Int32, hi : Int32) -> Double {
  let cnt = hi - lo
  if cnt <= 0 {
    return 0.0
  }
  let mut s = 0.0
  for i = lo; i < hi; i = i + 1 {
    s = s + pairs[i].1
  }
  let mu = s / cnt.to_double()
  let mut ss = 0.0
  for i = lo; i < hi; i = i + 1 {
    let d = pairs[i].1 - mu
    ss = ss + d * d
  }
  ss
}

///|
fn seg_mean(pairs : Array[(Double, Double)], lo : Int32, hi : Int32) -> Double {
  let cnt = hi - lo
  if cnt <= 0 {
    return 0.0
  }
  let mut s = 0.0
  for i = lo; i < hi; i = i + 1 {
    s = s + pairs[i].1
  }
  s / cnt.to_double()
}

///|
pub fn DecisionTreeDiscretizer::fit_supervised(
  self : DecisionTreeDiscretizer,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> DecisionTreeDiscretizer raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || n < 2 {
    raise @ml_spec.Shape("DecisionTreeDiscretizer length mismatch")
  }
  let all_edges : Array[Array[Double]] = []
  let all_means : Array[Array[Double]] = []
  for j = 0; j < m; j = j + 1 {
    let pairs : Array[(Double, Double)] = []
    for i = 0; i < n; i = i + 1 {
      pairs.push((rows[i][j], y[i]))
    }
    pairs.sort_by(fn(a, b) {
      if a.0 < b.0 {
        -1
      } else if a.0 > b.0 {
        1
      } else {
        0
      }
    })
    // Greedy recursive MSE-reduction splitting up to max_bins segments
    let segs : Array[(Int32, Int32)] = [(0, n)]
    while segs.length() < self.max_bins {
      let mut best_seg = -1
      let mut best_cut = -1
      let mut best_gain = 1.0e-12
      for sidx = 0; sidx < segs.length(); sidx = sidx + 1 {
        let (lo, hi) = segs[sidx]
        if hi - lo < 2 * self.min_samples_leaf {
          continue
        }
        let parent_sse = seg_sse(pairs, lo, hi)
        for cut = lo + self.min_samples_leaf
            cut <= hi - self.min_samples_leaf
            cut = cut + 1 {
          if (pairs[cut].0 - pairs[cut - 1].0).abs() < 1.0e-12 {
            continue
          }
          let gain = parent_sse -
            (seg_sse(pairs, lo, cut) + seg_sse(pairs, cut, hi))
          if gain > best_gain {
            best_gain = gain
            best_seg = sidx
            best_cut = cut
          }
        }
      }
      if best_seg < 0 {
        break
      }
      let (lo, hi) = segs[best_seg]
      segs[best_seg] = (lo, best_cut)
      segs.insert(best_seg + 1, (best_cut, hi))
    }
    // Optional monotone merge via pool-adjacent-violators (increasing order if net slope >= 0, else decreasing)
    let mut active = segs
    if self.monotone && active.length() > 1 {
      let first_m = seg_mean(pairs, active[0].0, active[0].1)
      let last_idx = active.length() - 1
      let last_m = seg_mean(pairs, active[last_idx].0, active[last_idx].1)
      let want_inc = last_m >= first_m
      let mut merged = true
      while merged && active.length() > 1 {
        merged = false
        for i = 0; i < active.length() - 1; i = i + 1 {
          let m0 = seg_mean(pairs, active[i].0, active[i].1)
          let m1 = seg_mean(pairs, active[i + 1].0, active[i + 1].1)
          let bad = if want_inc { m0 > m1 + 1.0e-12 } else { m0 < m1 - 1.0e-12 }
          if bad {
            active = active
            let combined = (active[i].0, active[i + 1].1)
            active[i] = combined
            let _ = active.remove(i + 1)
            merged = true
            break
          }
        }
      }
    }
    let edges : Array[Double] = []
    let means : Array[Double] = []
    for sidx = 0; sidx < active.length(); sidx = sidx + 1 {
      let (lo, hi) = active[sidx]
      means.push(seg_mean(pairs, lo, hi))
      if sidx < active.length() - 1 {
        edges.push(0.5 * (pairs[hi - 1].0 + pairs[hi].0))
      }
    }
    all_edges.push(edges)
    all_means.push(means)
  }
  {
    max_bins: self.max_bins,
    min_samples_leaf: self.min_samples_leaf,
    monotone: self.monotone,
    edges: all_edges,
    means: all_means,
    fitted: true,
  }
}

///|
fn find_bin_edge(v : Double, edges : Array[Double]) -> Int32 {
  let mut idx = 0
  for e in edges {
    if v > e {
      idx = idx + 1
    } else {
      break
    }
  }
  idx
}

///|
pub fn DecisionTreeDiscretizer::transform(
  self : DecisionTreeDiscretizer,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("DecisionTreeDiscretizer is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.edges.length() {
    raise @ml_spec.Shape("DecisionTreeDiscretizer column count mismatch")
  }
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row = Array::make(m, 0.0)
    for j = 0; j < m; j = j + 1 {
      let b = find_bin_edge(rows[i][j], self.edges[j])
      row[j] = self.means[j][b]
    }
    out.push(row)
  }
  @spec.from_rows(out)
}

///|
pub impl @ml_spec.AotCompilable for DecisionTreeDiscretizer with fn emit_mbt_predict(
  self,
  fn_name,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("DecisionTreeDiscretizer is not fitted")
  }
  let body = "let _ = x\n  " +
    (if self.means.length() > 0 && self.means[0].length() > 0 {
      "\{self.means[0][0]}"
    } else {
      "0.0"
    })
  @spec.emit_aot_fn(fn_name, body)
}

///|
/// User-specified per-column bin-edge discretizer returning ordinal bin indices `0..K-1`.
pub struct ArbitraryDiscretizer {
  edges : Array[Array[Double]]
}

///|
pub fn ArbitraryDiscretizer::new(
  edges : Array[Array[Double]],
) -> ArbitraryDiscretizer raise @ml_spec.Refused {
  if edges.length() == 0 {
    raise @ml_spec.Param("ArbitraryDiscretizer requires at least one column")
  }
  for col in edges {
    for i = 1; i < col.length(); i = i + 1 {
      if col[i] < col[i - 1] {
        raise @ml_spec.Param("ArbitraryDiscretizer bin edges must be sorted")
      }
    }
  }
  { edges: edges.copy(), }
}

///|
pub impl @ml_spec.Transformer for ArbitraryDiscretizer with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for ArbitraryDiscretizer with fn transform(
  self,
  x,
) {
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.edges.length() {
    raise @ml_spec.Shape("ArbitraryDiscretizer column count mismatch")
  }
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row = Array::make(m, 0.0)
    for j = 0; j < m; j = j + 1 {
      row[j] = find_bin_edge(rows[i][j], self.edges[j]).to_double()
    }
    out.push(row)
  }
  @spec.from_rows(out)
}

///|
pub impl @ml_spec.AotCompilable for ArbitraryDiscretizer with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let body = "let _ = x\n  " + self.edges.length().to_string() + ".0"
  @spec.emit_aot_fn(fn_name, body)
}

///|
/// Periodic projection mapping each feature `x` to `[sin(2*pi*x/p), cos(2*pi*x/p)]`.
pub struct CyclicalFeatures {
  periods : Array[Double]
  cols : Array[String]
}

///|
pub fn CyclicalFeatures::new(
  periods : Array[Double],
  cols~ : Array[String] = [],
) -> CyclicalFeatures raise @ml_spec.Refused {
  if periods.length() == 0 {
    raise @ml_spec.Param("CyclicalFeatures requires at least one period")
  }
  for p in periods {
    if p <= 0.0 {
      raise @ml_spec.Param("CyclicalFeatures period must be positive")
    }
  }
  { periods: periods.copy(), cols: cols.copy(), }
}

///|
pub fn CyclicalFeatures::feature_names_out(
  self : CyclicalFeatures,
  input_names : Array[String],
) -> Array[String] {
  let _ = self.periods.length()
  let out : Array[String] = []
  for name in input_names {
    out.push("\{name}_sin")
    out.push("\{name}_cos")
  }
  out
}

///|
pub impl @ml_spec.Transformer for CyclicalFeatures with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for CyclicalFeatures with fn transform(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.periods.length() {
    raise @ml_spec.Shape("CyclicalFeatures column count mismatch")
  }
  let two_pi = 2.0 * @math.PI
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let feat : Array[Double] = []
    for j = 0; j < m; j = j + 1 {
      let angle = two_pi * rows[i][j] / self.periods[j]
      feat.push(@math.sin(angle))
      feat.push(@math.cos(angle))
    }
    out.push(feat)
  }
  @spec.from_rows(out)
}

///|
pub impl @pipe.FrameTransform for CyclicalFeatures with fn transform_frame(
  self,
  df,
) {
  if self.cols.length() != self.periods.length() {
    raise @col.ShapeMismatch(
      "CyclicalFeatures cols and periods length mismatch",
    )
  }
  let two_pi = 2.0 * @math.PI
  let mut out = df
  for j = 0; j < self.cols.length(); j = j + 1 {
    let cname = self.cols[j]
    let p = self.periods[j]
    let s = df.column(cname)
    let sv : Array[Double] = []
    let cv : Array[Double] = []
    for r = 0; r < s.len(); r = r + 1 {
      let v = s.get(r).as_f64().unwrap_or(0.0)
      let angle = two_pi * v / p
      sv.push(@math.sin(angle))
      cv.push(@math.cos(angle))
    }
    out = out.with_column(@col.Series::from_f64("\{cname}_sin", sv))
    out = out.with_column(@col.Series::from_f64("\{cname}_cos", cv))
  }
  out
}

///|
pub impl @ml_spec.AotCompilable for CyclicalFeatures with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let body = "let periods : Array[Double] = " +
    @spec.fmt_f64_array(self.periods) +
    "\n  let mut acc = 0.0\n  for i = 0; i < periods.length() && i < x.length(); i = i + 1 {\n    let a = 6.283185307179586 * x[i] / periods[i]\n    acc = acc + @math.sin(a) + @math.cos(a)\n  }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}
