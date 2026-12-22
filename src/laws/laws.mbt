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
