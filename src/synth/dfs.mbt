///|
pub(all) enum DfsAgg {
  Sum
  Mean
  Std
  Skew
  Max
  Min
  Count
  NUnique
  TimeSinceLast
  Trend
}

///|
fn dfs_agg_name(kind : DfsAgg) -> String {
  match kind {
    Sum => "SUM"
    Mean => "MEAN"
    Std => "STD"
    Skew => "SKEW"
    Max => "MAX"
    Min => "MIN"
    Count => "COUNT"
    NUnique => "NUNIQUE"
    TimeSinceLast => "TIME_SINCE_LAST"
    Trend => "TREND"
  }
}

///|
/// Provenance record describing how a synthesized feature was derived.
#derive(Eq, @debug.Debug)
pub(all) struct FeatureLineage {
  name : String
  depth : Int32
  source_table : String
  source_col : String
  op : String
  parents : Array[String]
}

///|
pub fn FeatureLineage::new(
  name : String,
  depth : Int32,
  source_table : String,
  source_col : String,
  op : String,
  parents~ : Array[String] = [],
) -> FeatureLineage {
  { name, depth, source_table, source_col, op, parents, }
}

///|
/// Result of running Deep Feature Synthesis over a `@moondata/dataset.RelationalDataset`.
pub struct DfsResult {
  frame : @col.DataFrame
  feature_names : Array[String]
  lineages : Array[FeatureLineage]
}

///|
pub fn DfsResult::frame(self : DfsResult) -> @col.DataFrame {
  self.frame
}

///|
pub fn DfsResult::feature_names(self : DfsResult) -> Array[String] {
  self.feature_names.copy()
}

///|
pub fn DfsResult::lineages(self : DfsResult) -> Array[FeatureLineage] {
  self.lineages.copy()
}

///|
pub impl @ml_spec.AotCompilable for DfsResult with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let n_feats = self.feature_names.length()
  let mut comments = ""
  for lin in self.lineages {
    comments = comments +
      "  // \{lin.name} [d=\{lin.depth}] <- \{lin.op}(\{lin.source_table}.\{lin.source_col})\n"
  }
  let body = comments +
    "  let n = if x.length() < \{n_feats} { x.length() } else { \{n_feats} }\n  let mut acc = 0.0\n  for i = 0; i < n; i = i + 1 { acc = acc + x[i] }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}

///|
fn compute_dfs_agg(
  vals : Array[Double],
  times : Array[Double],
  raw_keys : Array[String],
  cutoff : Double?,
  kind : DfsAgg,
) -> Double {
  match kind {
    Count => vals.length().to_double()
    NUnique => {
      let seen : Map[String, Bool] = Map([])
      for k in raw_keys {
        seen[k] = true
      }
      seen.length().to_double()
    }
    TimeSinceLast =>
      if times.length() == 0 {
        0.0
      } else {
        let mut last_t = times[0]
        for t in times {
          if t > last_t {
            last_t = t
          }
        }
        match cutoff {
          Some(c) => if c >= last_t { c - last_t } else { 0.0 }
          None => last_t
        }
      }
    Trend =>
      if vals.length() < 2 {
        0.0
      } else {
        let n = vals.length().to_double()
        let mut sx = 0.0
        let mut sy = 0.0
        for i = 0; i < vals.length(); i = i + 1 {
          let ti = if i < times.length() { times[i] } else { i.to_double() }
          sx = sx + ti
          sy = sy + vals[i]
        }
        let mx = sx / n
        let my = sy / n
        let mut num = 0.0
        let mut den = 0.0
        for i = 0; i < vals.length(); i = i + 1 {
          let ti = if i < times.length() { times[i] } else { i.to_double() }
          let dx = ti - mx
          num = num + dx * (vals[i] - my)
          den = den + dx * dx
        }
        if den > 1.0e-12 {
          num / den
        } else {
          0.0
        }
      }
    Skew =>
      if vals.length() < 3 {
        0.0
      } else {
        let n = vals.length().to_double()
        let mut s = 0.0
        for v in vals {
          s = s + v
        }
        let mu = s / n
        let mut m2 = 0.0
        let mut m3 = 0.0
        for v in vals {
          let d = v - mu
          m2 = m2 + d * d
          m3 = m3 + d * d * d
        }
        let sd = Double::sqrt(m2 / n)
        if sd > 1.0e-12 {
          m3 / n / (sd * sd * sd)
        } else {
          0.0
        }
      }
    Sum => {
      let mut s = 0.0
      for v in vals {
        s = s + v
      }
      s
    }
    Mean =>
      if vals.length() == 0 {
        0.0
      } else {
        let mut s = 0.0
        for v in vals {
          s = s + v
        }
        s / vals.length().to_double()
      }
    Std =>
      if vals.length() <= 1 {
        0.0
      } else {
        let mut s = 0.0
        for v in vals {
          s = s + v
        }
        let mu = s / vals.length().to_double()
        let mut ss = 0.0
        for v in vals {
          let d = v - mu
          ss = ss + d * d
        }
        Double::sqrt(ss / vals.length().to_double())
      }
    Max =>
      if vals.length() == 0 {
        0.0
      } else {
        let mut m = vals[0]
        for v in vals {
          if v > m {
            m = v
          }
        }
        m
      }
    Min =>
      if vals.length() == 0 {
        0.0
      } else {
        let mut m = vals[0]
        for v in vals {
          if v < m {
            m = v
          }
        }
        m
      }
  }
}

///|
fn is_numeric_series(s : @col.Series) -> Bool {
  for r = 0; r < s.len(); r = r + 1 {
    if s.get(r).as_f64() is Some(_) {
      return true
    }
  }
  false
}

///|
/// Deep Feature Synthesis engine consuming `@moondata/dataset.RelationalDataset`
/// with strict `cutoff_time` temporal leakage guarding via `rel.as_of(...)`.
pub struct DeepFeatureSynthesis {
  agg_primitives : Array[DfsAgg]
  trans_primitives : Array[TransKind]
  max_depth : Int32
  custom_primitives : Array[&SynthPrimitive]
}

///|
pub fn DeepFeatureSynthesis::new(
  agg_primitives~ : Array[DfsAgg] = [Sum, Mean, Std, Count],
  trans_primitives~ : Array[TransKind] = [],
  max_depth~ : Int32 = 2,
  custom_primitives~ : Array[&SynthPrimitive] = [],
) -> DeepFeatureSynthesis raise @ml_spec.Refused {
  if max_depth < 0 {
    raise @ml_spec.Param("DeepFeatureSynthesis max_depth must be non-negative")
  }
  { agg_primitives, trans_primitives, max_depth, custom_primitives, }
}

///|
fn load_table_as_of(
  rel : @dataset.RelationalDataset,
  table_name : String,
  cutoff_time : Int64?,
  time_col : String?,
) -> @col.DataFrame raise @ml_spec.Refused {
  match (cutoff_time, time_col) {
    (Some(cut), Some(tc)) =>
      rel.as_of(table_name, cut, time_col=tc) catch {
        e => raise @ml_spec.Data(e.message())
      }
    _ => rel.table(table_name) catch { e => raise @ml_spec.Data(e.message()) }
  }
}

///|
fn synthesize_level(
  rel : @dataset.RelationalDataset,
  table_name : String,
  current_frames : Map[String, @col.DataFrame],
  agg_primitives : Array[DfsAgg],
  cutoff_time : Int64?,
  depth : Int32,
  lineages : Array[FeatureLineage],
  feat_names : Array[String],
) -> @col.DataFrame raise @ml_spec.Refused {
  let mut out = current_frames[table_name]
  let cut_f = match cutoff_time {
    Some(c) => Some(c.to_double())
    None => None
  }
  for edge in rel.relations() {
    if edge.parent_table != table_name {
      continue
    }
    let child_name = edge.child_table
    let child_df = match cutoff_time {
      Some(_) => load_table_as_of(rel, child_name, cutoff_time, edge.time_col)
      None => current_frames[child_name]
    }
    // If child already has synthesized columns from a deeper level and no cutoff filter stripped them, reuse them
    let child_src = match (cutoff_time, edge.time_col) {
      (Some(_), Some(_)) => child_df
      _ => current_frames[child_name]
    }
    let p_keys = out.column(edge.parent_key) catch {
      e => raise @ml_spec.Data(e.message())
    }
    let c_keys = child_src.column(edge.child_key) catch {
      e => raise @ml_spec.Data(e.message())
    }
    let t_series : @col.Series? = match edge.time_col {
      Some(tc) => Some(child_src.column(tc) catch { _ => return out })
      None => None
    }
    for col_s in child_src.columns() {
      let cname = col_s.name()
      if cname == edge.child_key {
        continue
      }
      match edge.time_col {
        Some(tc) if cname == tc => continue
        _ => ()
      }
      let numeric = is_numeric_series(col_s)
      let grp_vals : Map[String, Array[Double]] = Map([])
      let grp_times : Map[String, Array[Double]] = Map([])
      let grp_raw : Map[String, Array[String]] = Map([])
      for r = 0; r < child_src.height(); r = r + 1 {
        let k = c_keys.get(r).to_display()
        let raw_s = col_s.get(r).to_display()
        match grp_raw.get(k) {
          Some(arr) => arr.push(raw_s)
          None => grp_raw[k] = [raw_s]
        }
        match t_series {
          Some(ts) => {
            let tv = ts
              .get(r)
              .as_i64()
              .map(x => x.to_double())
              .unwrap_or(ts.get(r).as_f64().unwrap_or(r.to_double()))
            match grp_times.get(k) {
              Some(arr) => arr.push(tv)
              None => grp_times[k] = [tv]
            }
          }
          None => ()
        }
        if numeric {
          match col_s.get(r).as_f64() {
            Some(v) =>
              match grp_vals.get(k) {
                Some(arr) => arr.push(v)
                None => grp_vals[k] = [v]
              }
            None => ()
          }
        }
      }
      for ak in agg_primitives {
        let needs_num = match ak {
          NUnique | Count | TimeSinceLast => false
          _ => true
        }
        if needs_num && !numeric {
          continue
        }
        let op_lbl = dfs_agg_name(ak)
        let fname = "\{op_lbl}(\{child_name}.\{cname})"
        if out.column_names().contains(fname) {
          continue
        }
        let vals : Array[Double] = []
        for r = 0; r < out.height(); r = r + 1 {
          let pk = p_keys.get(r).to_display()
          let v = compute_dfs_agg(
            grp_vals.get(pk).unwrap_or([]),
            grp_times.get(pk).unwrap_or([]),
            grp_raw.get(pk).unwrap_or([]),
            cut_f,
            ak,
          )
          vals.push(v)
        }
        out = out.with_column(@col.Series::from_f64(fname, vals)) catch {
          e => raise @ml_spec.Data(e.message())
        }
        feat_names.push(fname)
        lineages.push(
          FeatureLineage::new(fname, depth, child_name, cname, op_lbl, parents=[
            "\{child_name}.\{cname}",
          ]),
        )
      }
    }
  }
  out
}

///|
pub fn DeepFeatureSynthesis::run(
  self : DeepFeatureSynthesis,
  rel : @dataset.RelationalDataset,
  target_table~ : String,
  cutoff_time? : Int64,
) -> DfsResult raise @ml_spec.Refused {
  let frames : Map[String, @col.DataFrame] = Map([])
  for name in rel.table_names() {
    frames[name] = rel.table(name) catch {
      e => raise @ml_spec.Data(e.message())
    }
  }
  if !frames.contains(target_table) {
    raise @ml_spec.Param("unknown target_table \{target_table}")
  }
  let feat_names : Array[String] = []
  let lineages : Array[FeatureLineage] = []
  if self.max_depth >= 1 {
    // Process bottom-up using reverse topological order of relations (depth 1..max_depth)
    for d = 1; d <= self.max_depth; d = d + 1 {
      let next_frames : Map[String, @col.DataFrame] = Map([])
      for name in rel.table_names() {
        if d < self.max_depth || name == target_table {
          next_frames[name] = synthesize_level(
            rel,
            name,
            frames,
            self.agg_primitives,
            cutoff_time,
            d,
            lineages,
            feat_names,
          )
        } else {
          next_frames[name] = frames[name]
        }
      }
      for name in rel.table_names() {
        frames[name] = next_frames[name]
      }
    }
  }
  let mut out = frames[target_table]
  // Apply optional unary / custom primitives
  for tk in self.trans_primitives {
    if tk is Log1p {
      for col_s in out.columns() {
        let cname = col_s.name()
        if !feat_names.contains(cname) {
          continue
        }
        let vals : Array[Double] = []
        let mut ok = true
        for r = 0; r < col_s.len(); r = r + 1 {
          match col_s.get(r).as_f64() {
            Some(v) if v > -1.0 => vals.push(@math.ln(1.0 + v))
            _ => {
              ok = false
              break
            }
          }
        }
        if ok && vals.length() == out.height() {
          let fname = "LOG1P(\{cname})"
          out = out.with_column(@col.Series::from_f64(fname, vals)) catch {
            e => raise @ml_spec.Data(e.message())
          }
          feat_names.push(fname)
          lineages.push(
            FeatureLineage::new(
              fname,
              self.max_depth + 1,
              target_table,
              cname,
              "LOG1P",
              parents=[cname],
            ),
          )
        }
      }
    }
  }
  for prim in self.custom_primitives {
    let s = prim.apply(out)
    let fname = s.name()
    out = out.with_column(s) catch { e => raise @ml_spec.Data(e.message()) }
    feat_names.push(fname)
    lineages.push(
      FeatureLineage::new(
        fname,
        self.max_depth + 1,
        target_table,
        fname,
        prim.name(),
      ),
    )
  }
  { frame: out, feature_names: feat_names, lineages, }
}

///|
pub(all) enum SymbolicOp {
  Ratio
  Product
  Diff
  Log1p
  Square
  SqrtAbs
}

///|
/// Generates nonlinear symbolic ratio/product/difference/unary interaction features.
pub struct SymbolicFeatureBuilder {
  ops : Array[SymbolicOp]
  n_input : Int32
  fitted : Bool
}

///|
pub fn SymbolicFeatureBuilder::new(
  ops~ : Array[SymbolicOp] = [Ratio, Product, Log1p],
) -> SymbolicFeatureBuilder {
  { ops, n_input: 0, fitted: false, }
}

///|
pub fn SymbolicFeatureBuilder::feature_names_out(
  self : SymbolicFeatureBuilder,
  input_names : Array[String],
) -> Array[String] {
  let out = input_names.copy()
  let m = input_names.length()
  for op in self.ops {
    match op {
      Log1p =>
        for name in input_names {
          out.push("log1p(\{name})")
        }
      Square =>
        for name in input_names {
          out.push("sq(\{name})")
        }
      SqrtAbs =>
        for name in input_names {
          out.push("sqrt_abs(\{name})")
        }
      Ratio =>
        for i = 0; i < m; i = i + 1 {
          for j = i + 1; j < m; j = j + 1 {
            out.push("\{input_names[i]}/\{input_names[j]}")
          }
        }
      Product =>
        for i = 0; i < m; i = i + 1 {
          for j = i + 1; j < m; j = j + 1 {
            out.push("\{input_names[i]}*\{input_names[j]}")
          }
        }
      Diff =>
        for i = 0; i < m; i = i + 1 {
          for j = i + 1; j < m; j = j + 1 {
            out.push("\{input_names[i]}-\{input_names[j]}")
          }
        }
    }
  }
  out
}

///|
pub impl @ml_spec.Transformer for SymbolicFeatureBuilder with fn fit(self, x) {
  let (_, m, _) = @spec.to_rows(x)
  { ops: self.ops, n_input: m, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for SymbolicFeatureBuilder with fn transform(
  self,
  x,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("SymbolicFeatureBuilder is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.n_input {
    raise @ml_spec.Shape("SymbolicFeatureBuilder column count mismatch")
  }
  let out : Array[Array[Double]] = []
  for r = 0; r < n; r = r + 1 {
    let row = rows[r]
    let feat = row.copy()
    for op in self.ops {
      match op {
        Log1p =>
          for j = 0; j < m; j = j + 1 {
            let v = if row[j] > -0.999999 { row[j] } else { -0.999999 }
            feat.push(@math.ln(1.0 + v))
          }
        Square =>
          for j = 0; j < m; j = j + 1 {
            feat.push(row[j] * row[j])
          }
        SqrtAbs =>
          for j = 0; j < m; j = j + 1 {
            feat.push(Double::sqrt(row[j].abs()))
          }
        Ratio =>
          for i = 0; i < m; i = i + 1 {
            for j = i + 1; j < m; j = j + 1 {
              let den = if row[j].abs() > 1.0e-12 {
                row[j]
              } else if row[j] >= 0.0 {
                1.0e-12
              } else {
                -1.0e-12
              }
              feat.push(row[i] / den)
            }
          }
        Product =>
          for i = 0; i < m; i = i + 1 {
            for j = i + 1; j < m; j = j + 1 {
              feat.push(row[i] * row[j])
            }
          }
        Diff =>
          for i = 0; i < m; i = i + 1 {
            for j = i + 1; j < m; j = j + 1 {
              feat.push(row[i] - row[j])
            }
          }
      }
    }
    out.push(feat)
  }
  @spec.from_rows(out)
}

///|
pub impl @ml_spec.AotCompilable for SymbolicFeatureBuilder with fn emit_mbt_predict(
  self,
  fn_name,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("SymbolicFeatureBuilder is not fitted")
  }
  let body = "let mut acc = 0.0\n  for i = 0; i < \{self.n_input} && i < x.length(); i = i + 1 { acc = acc + x[i] }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}
