///|
/// Exact degree-2 polynomial feature count `1 + d + d * (d + 1) / 2` with bias.
pub fn poly2_feature_count(
  d : Int32,
) -> Int32 where {
  proof_require: d >= 0 && d <= 1000,
  proof_ensure: result => result >= 1 + d,
} {
  1 + d + d * (d + 1) / 2
}

///|
/// Discretiser bin index always stays inside `[0, n_bins - 1]`.
pub fn discretizer_bin_clamp(
  bin : Int32,
  n_bins : Int32,
) -> Int32 where {
  proof_require: n_bins >= 2,
  proof_ensure: result => result >= 0 && result < n_bins,
} {
  if bin < 0 {
    0
  } else if bin >= n_bins {
    n_bins - 1
  } else {
    bin
  }
}

///|
/// One-hot output width is `n_cats - 1` when `drop_first` is true, else `n_cats`.
pub fn onehot_output_width(
  n_cats : Int32,
  drop_first : Bool,
) -> Int32 where {
  proof_require: n_cats >= 1,
  proof_ensure: result => result >= 0 && result <= n_cats,
} {
  if drop_first {
    n_cats - 1
  } else {
    n_cats
  }
}

///|
/// Deep Feature Synthesis traversal depth never exceeds `max_depth`.
pub fn dfs_depth_bound(
  depth : Int32,
  max_depth : Int32,
) -> Bool where {
  proof_require: max_depth >= 0 && depth >= 0 && depth <= max_depth,
  proof_ensure: result => result,
} {
  depth <= max_depth
}

///|
/// Winsorized integer-scaled value stays strictly within `[lo, hi]`.
pub fn winsorize_bounds_preserved(
  v : Int32,
  lo : Int32,
  hi : Int32,
) -> Int32 where {
  proof_require: lo <= hi,
  proof_ensure: result => result >= lo && result <= hi,
} {
  if v < lo {
    lo
  } else if v > hi {
    hi
  } else {
    v
  }
}

///|
/// Cyclical projection doubles the input column count (`sin` + `cos` per column).
pub fn cyclical_output_width(
  n_cols : Int32,
) -> Int32 where {
  proof_require: n_cols >= 1 && n_cols <= 10000,
  proof_ensure: result => result == 2 * n_cols && result > n_cols,
} {
  2 * n_cols
}

///|
/// Temporal cutoff guard accepts a row only when `event_time <= cutoff_time`.
pub fn cutoff_time_no_leak(
  event_time : Int64,
  cutoff_time : Int64,
) -> Bool where {
  proof_ensure: result => !result || event_time <= cutoff_time,
} {
  event_time <= cutoff_time
}

///|
/// Boruta hit count accumulated across `n_trials` rounds stays inside `[0, n_trials]`.
pub fn boruta_hit_bound(
  hits : Int32,
  n_trials : Int32,
) -> Bool where {
  proof_require: n_trials >= 1 && hits >= 0 && hits <= n_trials,
  proof_ensure: result => result,
} {
  hits >= 0 && hits <= n_trials
}

///|
/// Monotone optimal WOE adjacent bin rates satisfy transitivity `r0 <= r1 <= r2`.
pub fn law_optbin_monotone_adj(
  r0 : Int32,
  r1 : Int32,
  r2 : Int32,
) -> Bool where {
  proof_require: r0 <= r1 && r1 <= r2,
  proof_ensure: ok => ok && r0 <= r2,
} {
  r0 <= r2
}

///|
/// Scorecard PDO linearity: doubling odds changes score by exact `pdo` step.
pub fn law_scorecard_pdo_step(
  base_score : Int32,
  pdo : Int32,
) -> Int32 where {
  proof_require: base_score >= 0 && base_score <= 1000 && pdo >= 1 && pdo <= 200,
  proof_ensure: next_score => next_score - base_score == pdo,
} {
  base_score + pdo
}

///|
/// Time-series lag index `t - lag` strictly precedes target time `t` when `lag >= 1`.
pub fn law_lag_non_positive_no_leak(
  t : Int32,
  lag : Int32,
) -> Int32 where {
  proof_require: lag >= 1 && lag <= 10000 && t >= lag && t <= 1000000,
  proof_ensure: src => src >= 0 && src < t,
} {
  t - lag
}

///|
/// Knockoff+ FDP numerator `offset + neg` is non-negative and denominator is strictly positive.
pub fn law_knockoff_fdp_nonneg(
  offset : Int32,
  neg : Int32,
  pos : Int32,
) -> Bool where {
  proof_require: offset >= 0 &&
  offset <= 1 &&
  neg >= 0 &&
  pos >= 0 &&
  neg <= 10000,
  proof_ensure: ok => ok,
} {
  let num = offset + neg
  let den = if pos > 0 { pos } else { 1 }
  num >= 0 && den >= 1
}

///|
/// AggJoiner backward as-of join accepts an auxiliary event only when `t_aux <= t_main`.
pub fn law_asof_join_no_leak(
  t_aux : Int64,
  t_main : Int64,
) -> Bool where {
  proof_ensure: accepted => !accepted || t_aux <= t_main,
} {
  t_aux <= t_main
}

///|
/// Order-2 path signature vector width equals `d + d * d` and strictly exceeds `d`.
pub fn law_path_sig2_width(
  d : Int32,
) -> Int32 where {
  proof_require: d >= 1 && d <= 200,
  proof_ensure: w => w == d + d * d && w > d,
} {
  d + d * d
}

///|
/// FeatConfig generated-column guard accepts `count` only when `count <= max_cols`.
pub fn law_knob_max_cols_guard(
  count : Int32,
  max_cols : Int32,
) -> Bool where {
  proof_require: count >= 0 && max_cols >= 0,
  proof_ensure: allowed => !allowed || count <= max_cols,
} {
  count <= max_cols
}

///|
/// Physical dimension addition guard accepts two quantities only when exponents match.
pub fn law_unit_dim_add_compat(
  m1 : Int32,
  l1 : Int32,
  m2 : Int32,
  l2 : Int32,
) -> Bool where {
  proof_ensure: ok => !ok || (m1 == m2 && l1 == l2),
} {
  m1 == m2 && l1 == l2
}

///|
/// Count-Min Sketch counter update preserves non-negativity for non-negative increments.
pub fn law_cms_estimate_nonneg(
  cur : Int64,
  inc : Int64,
) -> Int64 where {
  proof_require: cur >= 0L &&
  cur <= 1000000000L &&
  inc >= 0L &&
  inc <= 1000000000L,
  proof_ensure: next => next >= cur && next >= 0L,
} {
  cur + inc
}
