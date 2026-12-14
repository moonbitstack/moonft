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
