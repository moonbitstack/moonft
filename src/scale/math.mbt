// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Row-wise mathematical reduction operations for `MathFeat`.
pub(all) enum MathOp {
  Sum
  Prod
  Mean
  Std
  Min
  Max
}

///|
fn math_op_name(op : MathOp) -> String {
  match op {
    Sum => "sum"
    Prod => "prod"
    Mean => "mean"
    Std => "std"
    Min => "min"
    Max => "max"
  }
}

///|
fn eval_math_op(vals : ArrayView[Double], op : MathOp) -> Double {
  let n = vals.length()
  if n == 0 {
    return 0.0
  }
  match op {
    Sum => {
      let mut s = 0.0
      for v in vals {
        s += v
      }
      s
    }
    Prod => {
      let mut p = 1.0
      for v in vals {
        p *= v
      }
      p
    }
    Mean => {
      let mut s = 0.0
      for v in vals {
        s += v
      }
      s / n.to_double()
    }
    Std => {
      let mut s = 0.0
      for v in vals {
        s += v
      }
      let mu = s / n.to_double()
      let mut ss = 0.0
      for v in vals {
        let d = v - mu
        ss += d * d
      }
      (ss / n.to_double()).sqrt()
    }
    Min => {
      let mut m = vals[0]
      for v in vals {
        if v < m {
          m = v
        }
      }
      m
    }
    Max => {
      let mut m = vals[0]
      for v in vals {
        if v > m {
          m = v
        }
      }
      m
    }
  }
}

///|
/// Declarative multi-column row-wise mathematical feature combiner (`MathFeat`).
pub struct MathFeat {
  cols : Array[String]
  ops : Array[MathOp]
  n_input : Int32
  fitted : Bool
}

///|
pub fn MathFeat::new(
  cols~ : Array[String] = [],
  ops~ : Array[MathOp] = [Sum, Mean, Std],
) -> MathFeat {
  { cols: cols.copy(), ops: ops.copy(), n_input: 0, fitted: false, }
}

///|
pub fn MathFeat::feature_names_out(
  self : MathFeat,
  input_names : Array[String],
) -> Array[String] {
  let out = input_names.copy()
  for op in self.ops {
    out.push("math_\{math_op_name(op)}")
  }
  out
}

///|
pub impl @ml_spec.Transformer for MathFeat with fn fit(self, x) {
  let (_, m, _) = @spec.to_rows(x)
  { cols: self.cols.copy(), ops: self.ops.copy(), n_input: m, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for MathFeat with fn transform(self, x) {
  if !self.fitted {
    raise @ml_spec.NotFitted("MathFeat is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.n_input {
    raise @ml_spec.Shape("MathFeat column count mismatch")
  }
  let out = Array::makei(n, r => {
    let feat = rows[r].copy()
    for op in self.ops {
      feat.push(eval_math_op(rows[r][:], op))
    }
    feat
  })
  @spec.from_rows(out)
}

///|
pub impl @pipe.FrameTransform for MathFeat with fn transform_frame(self, df) {
  let mut out = df
  let target = if self.cols.length() > 0 {
    self.cols
  } else {
    df.column_names()
  }
  let series_list : Array[@col.Series] = []
  for c in target {
    series_list.push(df.column(c))
  }
  let n = df.height()
  for op in self.ops {
    let vals : Array[Double] = Array::makei(n, r => {
      let row : Array[Double] = Array::makei(series_list.length(), j => {
        series_list[j].get(r).as_f64().unwrap_or(0.0)
      })
      eval_math_op(row[:], op)
    })
    out = out.with_column(
      @col.Series::from_f64("math_\{math_op_name(op)}", vals),
    )
  }
  out
}

///|
pub impl @ml_spec.AotCompilable for MathFeat with fn emit_mbt_predict(
  self,
  fn_name,
) {
  @spec.emit_aot_fn(
    fn_name,
    "let mut acc = 0.0\n  for v in x { acc = acc + v }\n  let _ = \{self.ops.length()}\n  acc",
  )
}

///|
/// Group-relative baseline feature transformer (`RelFeat`) computing `diff`, `ratio`, and `zscore`
/// relative to training-fold per-group mean and std (unseen groups fall back to global baseline).
pub struct RelFeat {
  group_col : String
  target_cols : Array[String]
  group_mean : Map[String, Map[String, Double]]
  group_std : Map[String, Map[String, Double]]
  global_mean : Map[String, Double]
  global_std : Map[String, Double]
  fitted : Bool
}

///|
pub fn RelFeat::new(group_col~ : String) -> RelFeat {
  {
    group_col,
    target_cols: [],
    group_mean: Map([]),
    group_std: Map([]),
    global_mean: Map([]),
    global_std: Map([]),
    fitted: false,
  }
}

///|
fn mean_std(vals : Array[Double]) -> (Double, Double) {
  if vals.length() == 0 {
    return (0.0, 1.0)
  }
  let mut s = 0.0
  for v in vals {
    s += v
  }
  let mu = s / vals.length().to_double()
  let mut ss = 0.0
  for v in vals {
    let d = v - mu
    ss += d * d
  }
  let sd = (ss / vals.length().to_double()).sqrt()
  (mu, if sd > 1.0e-12 { sd } else { 1.0 })
}

///|
pub impl @spec.FrameTransformer for RelFeat with fn fit_df(self, df, cols) {
  let gcol = df.column(self.group_col) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let gmu : Map[String, Map[String, Double]] = Map([])
  let gsd : Map[String, Map[String, Double]] = Map([])
  let glob_mu : Map[String, Double] = Map([])
  let glob_sd : Map[String, Double] = Map([])
  for cname in cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let all_v : Array[Double] = []
    let by_g : Map[String, Array[Double]] = Map([])
    for r = 0; r < df.height(); r = r + 1 {
      let g = gcol.get(r).to_display()
      match s.get(r).as_f64() {
        Some(v) if !v.is_nan() => {
          all_v.push(v)
          match by_g.get(g) {
            Some(arr) => arr.push(v)
            None => by_g[g] = [v]
          }
        }
        _ => ()
      }
    }
    let (gm, gs) = mean_std(all_v)
    glob_mu[cname] = gm
    glob_sd[cname] = gs
    let pm : Map[String, Double] = Map([])
    let ps : Map[String, Double] = Map([])
    for kv in by_g {
      let (mu, sd) = mean_std(kv.1)
      pm[kv.0] = mu
      ps[kv.0] = sd
    }
    gmu[cname] = pm
    gsd[cname] = ps
  }
  {
    group_col: self.group_col,
    target_cols: cols.copy(),
    group_mean: gmu,
    group_std: gsd,
    global_mean: glob_mu,
    global_std: glob_sd,
    fitted: true,
  }
}

///|
pub impl @spec.FrameTransformer for RelFeat with fn transform_df(self, df) {
  if !self.fitted {
    raise @ml_spec.NotFitted("RelFeat is not fitted")
  }
  let gcol = df.column(self.group_col) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let mut out = df
  for cname in self.target_cols {
    let s = df.column(cname) catch { e => raise @ml_spec.Data(e.message()) }
    let pm = self.group_mean.get(cname).unwrap_or(Map([]))
    let ps = self.group_std.get(cname).unwrap_or(Map([]))
    let gm = self.global_mean.get(cname).unwrap_or(0.0)
    let gs = self.global_std.get(cname).unwrap_or(1.0)
    let diffs : Array[Double] = []
    let ratios : Array[Double] = []
    let zscores : Array[Double] = []
    for r = 0; r < df.height(); r = r + 1 {
      let g = gcol.get(r).to_display()
      let mu = pm.get(g).unwrap_or(gm)
      let sd = ps.get(g).unwrap_or(gs)
      let v = s.get(r).as_f64().unwrap_or(mu)
      diffs.push(v - mu)
      let den = if mu.abs() > 1.0e-12 { mu } else { 1.0 }
      ratios.push(v / den)
      zscores.push((v - mu) / sd)
    }
    out = out.with_column(@col.Series::from_f64("\{cname}_rel_diff", diffs)) catch {
      e => raise @ml_spec.Data(e.message())
    }
    out = out.with_column(@col.Series::from_f64("\{cname}_rel_ratio", ratios)) catch {
      e => raise @ml_spec.Data(e.message())
    }
    out = out.with_column(@col.Series::from_f64("\{cname}_rel_z", zscores)) catch {
      e => raise @ml_spec.Data(e.message())
    }
  }
  out
}

///|
pub impl @pipe.FrameTransform for RelFeat with fn transform_frame(self, df) {
  @spec.FrameTransformer::transform_df(self, df) catch {
    e => raise @col.Broken(e.message())
  }
}
