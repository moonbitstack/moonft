///|
/// Polynomial and interaction feature generator (`degree = 2` or `3`), matching `sklearn.preprocessing.PolynomialFeatures`.
pub struct PolynomialFeatures {
  degree : Int32
  interaction_only : Bool
  include_bias : Bool
  n_input_features : Int32
  fitted : Bool
}

///|
pub fn PolynomialFeatures::new(
  degree~ : Int32 = 2,
  interaction_only~ : Bool = false,
  include_bias~ : Bool = true,
) -> PolynomialFeatures raise @ml_spec.Refused {
  if degree < 1 || degree > 3 {
    raise @ml_spec.Param("PolynomialFeatures supports degree 1..3")
  }
  {
    degree,
    interaction_only,
    include_bias,
    n_input_features: 0,
    fitted: false,
  }
}

///|
pub impl @ml_spec.Transformer for PolynomialFeatures with fn fit(self, x) {
  let (_, m, _) = @spec.to_rows(x)
  {
    degree: self.degree,
    interaction_only: self.interaction_only,
    include_bias: self.include_bias,
    n_input_features: m,
    fitted: true,
  }
}

///|
pub impl @ml_spec.Transformer for PolynomialFeatures with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("PolynomialFeatures is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.n_input_features {
    raise @ml_spec.Shape("PolynomialFeatures column count mismatch")
  }
  let out : Array[Array[Double]] = []
  for r = 0; r < n; r = r + 1 {
    let row = rows[r]
    let feat : Array[Double] = []
    if self.include_bias {
      feat.push(1.0)
    }
    // Degree 1
    for i = 0; i < m; i = i + 1 {
      feat.push(row[i])
    }
    // Degree 2
    if self.degree >= 2 {
      for i = 0; i < m; i = i + 1 {
        let j_start = if self.interaction_only { i + 1 } else { i }
        for j = j_start; j < m; j = j + 1 {
          feat.push(row[i] * row[j])
        }
      }
    }
    // Degree 3
    if self.degree >= 3 {
      for i = 0; i < m; i = i + 1 {
        let j_start = if self.interaction_only { i + 1 } else { i }
        for j = j_start; j < m; j = j + 1 {
          let k_start = if self.interaction_only { j + 1 } else { j }
          for k = k_start; k < m; k = k + 1 {
            feat.push(row[i] * row[j] * row[k])
          }
        }
      }
    }
    out.push(feat)
  }
  @spec.from_rows(out)
}

///|
pub(all) enum AggKind {
  Sum
  Mean
  Max
  Min
  Count
  Std
}

///|
pub(all) enum TransKind {
  Add
  Multiply
  Ratio
  Diff
  Log1p
}

///|
/// Open custom synthesis primitive contract.
pub(open) trait SynthPrimitive {
  fn name(Self) -> String
  fn apply(Self, @col.DataFrame) -> @col.Series raise @ml_spec.Refused
}

///|
/// Entity-relationship graph over `moondata.DataFrame` and `moongraph.Graph` for Deep Feature Synthesis.
pub struct EntitySet {
  graph : @moongraph.Graph[String, (String, String)]
  ids : Map[String, Int32]
  frames : Map[String, @col.DataFrame]
  index_cols : Map[String, String]
}

///|
pub fn EntitySet::new() -> EntitySet {
  {
    graph: @moongraph.Graph::new(directed=true),
    ids: Map([]),
    frames: Map([]),
    index_cols: Map([]),
  }
}

///|
pub fn EntitySet::add_entity(
  self : EntitySet,
  name~ : String,
  index_col~ : String,
  df~ : @col.DataFrame,
) -> Unit raise @ml_spec.Refused {
  if self.ids.contains(name) {
    raise @ml_spec.Param("duplicate entity \{name}")
  }
  let _ = df.column(index_col) catch {
    _ => raise @ml_spec.Data("missing index_col \{index_col}")
  }
  let id = self.graph.add_node(name)
  self.ids[name] = id
  self.frames[name] = df
  self.index_cols[name] = index_col
}

///|
pub fn EntitySet::add_relationship(
  self : EntitySet,
  parent~ : String,
  parent_col~ : String,
  child~ : String,
  child_col~ : String,
) -> Unit raise @ml_spec.Refused {
  let pid = match self.ids.get(parent) {
    Some(id) => id
    None => raise @ml_spec.Param("unknown parent entity \{parent}")
  }
  let cid = match self.ids.get(child) {
    Some(id) => id
    None => raise @ml_spec.Param("unknown child entity \{child}")
  }
  if pid == cid {
    raise @ml_spec.Param("self-referential DFS cycle rejected")
  }
  let _ = self.graph.add_edge(pid, cid, (parent_col, child_col))
}

///|
fn agg_name(kind : AggKind) -> String {
  match kind {
    Sum => "SUM"
    Mean => "MEAN"
    Max => "MAX"
    Min => "MIN"
    Count => "COUNT"
    Std => "STD"
  }
}

///|
fn compute_agg(vals : Array[Double], kind : AggKind) -> Double {
  match kind {
    Count => vals.length().to_double()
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
  }
}

///|
/// Deep Feature Synthesis aggregating child entity features onto `target_entity`.
pub fn EntitySet::dfs(
  self : EntitySet,
  target_entity~ : String,
  agg_primitives~ : Array[AggKind] = [Sum, Mean, Count],
  trans_primitives~ : Array[TransKind] = [],
  max_depth~ : Int32 = 1,
) -> @col.DataFrame raise @ml_spec.Refused {
  let pid = match self.ids.get(target_entity) {
    Some(id) => id
    None => raise @ml_spec.Param("unknown target entity \{target_entity}")
  }
  let mut out = self.frames[target_entity]
  if max_depth <= 0 {
    return out
  }
  for eid in self.graph.incident(pid) {
    let (_, cid) = self.graph.endpoints(eid)
    let child_name = self.graph.node_data(cid)
    let (parent_col, child_col) = self.graph.edge_data(eid)
    let child_df = self.frames[child_name]
    let p_keys = out.column(parent_col) catch {
      _ => raise @ml_spec.Data("missing parent_col \{parent_col}")
    }
    let c_keys = child_df.column(child_col) catch {
      _ => raise @ml_spec.Data("missing child_col \{child_col}")
    }
    let c_index = self.index_cols[child_name]
    for col_s in child_df.columns() {
      let cname = col_s.name()
      if cname == child_col || cname == c_index {
        continue
      }
      // Check numeric
      let mut is_num = false
      for r = 0; r < col_s.len(); r = r + 1 {
        if col_s.get(r).as_f64() is Some(_) {
          is_num = true
          break
        }
      }
      if !is_num {
        continue
      }
      // Group child values by child_col key
      let groups : Map[String, Array[Double]] = Map([])
      for r = 0; r < child_df.height(); r = r + 1 {
        let k = c_keys.get(r).to_display()
        match col_s.get(r).as_f64() {
          Some(v) =>
            match groups.get(k) {
              Some(arr) => arr.push(v)
              None => groups[k] = [v]
            }
          None => ()
        }
      }
      for ak in agg_primitives {
        let fname = "\{agg_name(ak)}(\{child_name}.\{cname})"
        let vals : Array[Double] = []
        for r = 0; r < out.height(); r = r + 1 {
          let pk = p_keys.get(r).to_display()
          let grp = groups.get(pk).unwrap_or([])
          vals.push(compute_agg(grp, ak))
        }
        out = out.with_column(@col.Series::from_f64(fname, vals)) catch {
          _ => raise @ml_spec.Data("failed to add feature \{fname}")
        }
      }
    }
  }
  for tk in trans_primitives {
    if tk is Log1p {
      for col_s in out.columns() {
        let cname = col_s.name()
        if cname == self.index_cols[target_entity] {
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
          out = out.with_column(@col.Series::from_f64("LOG1P(\{cname})", vals)) catch {
            _ => raise @ml_spec.Data("failed to add LOG1P(\{cname})")
          }
        }
      }
    }
  }
  out
}
