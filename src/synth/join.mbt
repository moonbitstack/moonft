// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Zero-Cartesian-blowup streaming join-aggregator (`AggJoiner`).
/// Aggregates an auxiliary table onto a main table by exact key or backward `asof` timestamp
/// (`t_aux <= t_main`) without materializing an intermediate joined wide table.
pub struct AggJoiner {
  main_key : String
  aux_key : String
  value_cols : Array[String]
  aggs : Array[DfsAgg]
  time_col : String?
}

///|
pub fn AggJoiner::new(
  main_key~ : String,
  aux_key~ : String,
  value_cols : Array[String],
  aggs~ : Array[DfsAgg] = [Sum, Mean, Count],
  time_col? : String,
) -> AggJoiner {
  {
    main_key,
    aux_key,
    value_cols: value_cols.copy(),
    aggs: aggs.copy(),
    time_col,
  }
}

///|
/// Aggregate `aux` directly onto `main` using exact-key streaming buckets (and optional `t_aux <= t_main`).
pub fn AggJoiner::transform(
  self : AggJoiner,
  main : @col.DataFrame,
  aux : @col.DataFrame,
) -> @col.DataFrame raise @ml_spec.Refused {
  let m_keys = main.column(self.main_key) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let a_keys = aux.column(self.aux_key) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let m_time : @col.Series? = match self.time_col {
    Some(tc) =>
      Some(main.column(tc) catch { e => raise @ml_spec.Data(e.message()) })
    None => None
  }
  let a_time : @col.Series? = match self.time_col {
    Some(tc) =>
      Some(aux.column(tc) catch { e => raise @ml_spec.Data(e.message()) })
    None => None
  }
  // Pre-bucket aux indices by key (O(len(aux)) memory, zero Cartesian expansion)
  let buckets : Map[String, Array[Int32]] = Map([])
  for r = 0; r < aux.height(); r = r + 1 {
    let k = a_keys.get(r).to_display()
    match buckets.get(k) {
      Some(arr) => arr.push(r)
      None => buckets[k] = [r]
    }
  }
  let mut out = main
  for vc in self.value_cols {
    let a_val = aux.column(vc) catch { e => raise @ml_spec.Data(e.message()) }
    for ak in self.aggs {
      let col_vals = Array::makei(main.height(), r => {
        let mk = m_keys.get(r).to_display()
        let cutoff : Double? = match m_time {
          Some(ts) =>
            Some(
              ts
              .get(r)
              .as_i64()
              .map(x => x.to_double())
              .unwrap_or(ts.get(r).as_f64().unwrap_or(0.0)),
            )
          None => None
        }
        let rows_idx = buckets.get(mk).unwrap_or([])
        let vals : Array[Double] = []
        let times : Array[Double] = []
        let raws : Array[String] = []
        for ai in rows_idx {
          match (cutoff, a_time) {
            (Some(c), Some(at)) => {
              let tv = at
                .get(ai)
                .as_i64()
                .map(x => x.to_double())
                .unwrap_or(at.get(ai).as_f64().unwrap_or(0.0))
              if tv > c {
                continue
              }
              times.push(tv)
            }
            _ => ()
          }
          match a_val.get(ai).as_f64() {
            Some(v) => vals.push(v)
            None => ()
          }
          raws.push(a_val.get(ai).to_display())
        }
        compute_dfs_agg(vals, times, raws, cutoff, ak)
      })
      let fname = "join_\{dfs_agg_name(ak)}_\{vc}"
      out = out.with_column(@col.Series::from_f64(fname, col_vals)) catch {
        e => raise @ml_spec.Data(e.message())
      }
    }
  }
  out
}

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
  Mode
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
    Mode => "MODE"
    TimeSinceLast => "TIME_SINCE_LAST"
    Trend => "TREND"
  }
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
    Mode => {
      if vals.length() == 0 {
        return 0.0
      }
      let cnts : Map[String, (Double, Int32)] = Map([])
      for v in vals {
        let k = "\{v}"
        match cnts.get(k) {
          Some((bv, c)) => cnts[k] = (bv, c + 1)
          None => cnts[k] = (v, 1)
        }
      }
      let mut best_v = vals[0]
      let mut best_c = -1
      for _, e in cnts {
        if e.1 > best_c {
          best_c = e.1
          best_v = e.0
        }
      }
      best_v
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
    Trend => {
      if vals.length() < 2 {
        return 0.0
      }
      let n = vals.length().to_double()
      let mut sx = 0.0
      let mut sy = 0.0
      for i = 0; i < vals.length(); i = i + 1 {
        sx += if i < times.length() { times[i] } else { i.to_double() }
        sy += vals[i]
      }
      let mx = sx / n
      let my = sy / n
      let mut num = 0.0
      let mut den = 0.0
      for i = 0; i < vals.length(); i = i + 1 {
        let dx = (if i < times.length() { times[i] } else { i.to_double() }) -
          mx
        num += dx * (vals[i] - my)
        den += dx * dx
      }
      if den > 1.0e-12 {
        num / den
      } else {
        0.0
      }
    }
    Skew => {
      if vals.length() < 3 {
        return 0.0
      }
      let n = vals.length().to_double()
      let mut s = 0.0
      for v in vals {
        s += v
      }
      let mu = s / n
      let mut m2 = 0.0
      let mut m3 = 0.0
      for v in vals {
        let d = v - mu
        m2 += d * d
        m3 += d * d * d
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
        s += v
      }
      s
    }
    Mean =>
      if vals.length() == 0 {
        0.0
      } else {
        let mut s = 0.0
        for v in vals {
          s += v
        }
        s / vals.length().to_double()
      }
    Std =>
      if vals.length() <= 1 {
        0.0
      } else {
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
