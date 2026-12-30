///|
#derive(Eq, @debug.Debug)
pub(all) enum BorutaStatus {
  Confirmed
  Tentative
  Rejected
}

///|
/// All-relevant shadow-feature selector: permutes every feature column across `n_trials`
/// rounds and compares each real feature's importance against the strongest shadow feature.
pub struct BorutaSelector {
  n_trials : Int32
  alpha : Double
  seed : UInt64
  statuses : Array[BorutaStatus]
  hit_counts : Array[Int32]
  keep : Array[Int32]
  fitted : Bool
}

///|
pub fn BorutaSelector::new(
  n_trials~ : Int32 = 20,
  alpha~ : Double = 0.05,
  seed~ : UInt64 = 42UL,
) -> BorutaSelector raise @ml_spec.Refused {
  if n_trials < 1 {
    raise @ml_spec.Param("BorutaSelector n_trials must be positive")
  }
  {
    n_trials,
    alpha,
    seed,
    statuses: [],
    hit_counts: [],
    keep: [],
    fitted: false,
  }
}

///|
pub fn BorutaSelector::statuses(self : BorutaSelector) -> Array[BorutaStatus] {
  self.statuses.copy()
}

///|
pub fn BorutaSelector::hits(self : BorutaSelector) -> Array[Int32] {
  self.hit_counts.copy()
}

///|
pub fn BorutaSelector::selected(self : BorutaSelector) -> Array[Int32] {
  self.keep.copy()
}

///|
fn importance_score(col : Array[Double], y : Array[Double]) -> Double {
  let r = @stat_hyp.pearson_r(col[:], y[:]) catch { _ => return 0.0 }
  r.stat.abs()
}

///|
pub fn BorutaSelector::fit(
  self : BorutaSelector,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> BorutaSelector raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || n < 3 {
    raise @ml_spec.Shape("BorutaSelector length mismatch")
  }
  let cols = Array::makei(m, j => extract_col(rows, n, j))
  let real_imp = Array::makei(m, j => importance_score(cols[j], y))
  let rng = @moonrand.seeded(@spec.seed_bytes(self.seed))
  let hit_counts = Array::make(m, 0)
  for _t = 0; _t < self.n_trials; _t = _t + 1 {
    let mut max_shadow = 0.0
    for j = 0; j < m; j = j + 1 {
      let shadow = cols[j].copy()
      @moonrand.shuffle(rng, shadow)
      let imp = importance_score(shadow, y)
      if imp > max_shadow {
        max_shadow = imp
      }
    }
    for j = 0; j < m; j = j + 1 {
      if real_imp[j] > max_shadow {
        hit_counts[j] += 1
      }
    }
  }
  let mu = 0.5 * self.n_trials.to_double()
  let sd = Double::sqrt(0.25 * self.n_trials.to_double())
  let z = if self.alpha <= 0.01 {
    2.576
  } else if self.alpha <= 0.05 {
    1.96
  } else {
    1.645
  }
  let upper = mu + z * sd
  let lower = mu - z * sd
  let statuses : Array[BorutaStatus] = []
  let keep : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    let h = hit_counts[j].to_double()
    if h >= upper {
      statuses.push(Confirmed)
      keep.push(j)
    } else if h <= lower {
      statuses.push(Rejected)
    } else {
      statuses.push(Tentative)
    }
  }
  {
    n_trials: self.n_trials,
    alpha: self.alpha,
    seed: self.seed,
    statuses,
    hit_counts,
    keep,
    fitted: true,
  }
}

///|
pub fn BorutaSelector::transform(
  self : BorutaSelector,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("BorutaSelector is not fitted")
  }
  @spec.from_rows(select_columns(@spec.to_rows(x).2, self.keep))
}

///|
/// Target-permutation null-importance selector filtering spurious high-variance columns.
pub fn null_imp_select(
  x : @moonvec.NDArray,
  y : ArrayView[Double],
  n_perms~ : Int32 = 16,
  seed~ : UInt64 = 42UL,
) -> Array[Int32] raise @ml_spec.Refused {
  let (n, m, rows) = @spec.to_rows(x)
  if n != y.length() || n < 3 || n_perms < 2 {
    raise @ml_spec.Shape("null_imp_select: invalid shapes")
  }
  let cols = Array::makei(m, j => extract_col(rows, n, j))
  let real_s = Array::makei(m, j => abs_pearson(cols[j][:], y))
  let rng = @moonrand.seeded(@spec.seed_bytes(seed))
  let kept : Array[Int32] = []
  for j = 0; j < m; j = j + 1 {
    let null_s : Array[Double] = []
    for _p = 0; _p < n_perms; _p = _p + 1 {
      let yp = y.to_owned()
      @moonrand.shuffle(rng, yp)
      null_s.push(abs_pearson(cols[j][:], yp[:]))
    }
    null_s.sort()
    let p95 = null_s[((null_s.length() - 1).to_double() * 0.95).to_int()]
    if real_s[j] > p95 {
      kept.push(j)
    }
  }
  kept
}

///|
/// Stateful `NullImp` permutation selector.
pub struct NullImp {
  n_perms : Int32
  seed : UInt64
  keep : Array[Int32]
}

///|
pub fn NullImp::new(n_perms~ : Int32 = 16, seed~ : UInt64 = 42UL) -> NullImp {
  { n_perms, seed, keep: [], }
}

///|
pub fn NullImp::fit(
  self : NullImp,
  x : @moonvec.NDArray,
  y : ArrayView[Double],
) -> NullImp raise @ml_spec.Refused {
  {
    n_perms: self.n_perms,
    seed: self.seed,
    keep: null_imp_select(x, y, n_perms=self.n_perms, seed=self.seed),
  }
}

///|
pub fn NullImp::selected(self : NullImp) -> Array[Int32] {
  self.keep.copy()
}
