///|
pub(all) enum TransKind {
  Add
  Multiply
  Ratio
  Diff
  Log1p
}

///|
/// Open custom relational synthesis primitive contract.
pub(open) trait SynthPrimitive {
  fn name(Self) -> String
  fn apply(Self, @col.DataFrame) -> @col.Series raise @ml_spec.Refused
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
    let child_src = match (cutoff_time, edge.time_col) {
      (Some(_), Some(_)) =>
        load_table_as_of(rel, child_name, cutoff_time, edge.time_col)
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
        let vals = Array::makei(out.height(), r => {
          let pk = p_keys.get(r).to_display()
          compute_dfs_agg(
            grp_vals.get(pk).unwrap_or([]),
            grp_times.get(pk).unwrap_or([]),
            grp_raw.get(pk).unwrap_or([]),
            cut_f,
            ak,
          )
        })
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
