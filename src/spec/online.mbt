///|
/// Single-pass streaming feature stage contract for online feature stores.
pub(open) trait OnlineFrameStage {
  fn update(Self, ArrayView[Double]) -> Unit
  fn transform_row(Self, ArrayView[Double]) -> Array[Double]
  fn update_transform(Self, ArrayView[Double]) -> Array[Double]
}

///|
/// Streaming per-column mean/variance tracker using Welford's online recurrence.
pub struct WelfordStats {
  n_cols : Int32
  counts : Array[Int64]
  means : Array[Double]
  m2 : Array[Double]
}

///|
/// Create a zero-initialized `WelfordStats` tracker for `n_cols` numeric columns.
pub fn WelfordStats::new(n_cols : Int32) -> WelfordStats raise @ml_spec.Refused {
  if n_cols < 1 {
    raise @ml_spec.Param("WelfordStats n_cols must be positive")
  }
  {
    n_cols,
    counts: Array::make(n_cols, 0L),
    means: Array::make(n_cols, 0.0),
    m2: Array::make(n_cols, 0.0),
  }
}

///|
pub fn WelfordStats::update_one(
  self : WelfordStats,
  row : ArrayView[Double],
) -> Unit {
  let limit = if row.length() < self.n_cols {
    row.length()
  } else {
    self.n_cols
  }
  for j = 0; j < limit; j = j + 1 {
    let x = row[j]
    if x.is_nan() {
      continue
    }
    let c = self.counts[j] + 1L
    self.counts[j] = c
    let delta = x - self.means[j]
    let next_mean = self.means[j] + delta / c.to_double()
    self.means[j] = next_mean
    let delta2 = x - next_mean
    self.m2[j] = self.m2[j] + delta * delta2
  }
}

///|
pub fn WelfordStats::std_at(self : WelfordStats, col : Int32) -> Double {
  let c = self.counts[col]
  if c < 2L {
    0.0
  } else {
    (self.m2[col] / c.to_double()).sqrt()
  }
}

///|
pub fn WelfordStats::zscore_row(
  self : WelfordStats,
  row : ArrayView[Double],
) -> Array[Double] {
  let out : Array[Double] = []
  let limit = if row.length() < self.n_cols {
    row.length()
  } else {
    self.n_cols
  }
  for j = 0; j < limit; j = j + 1 {
    let sd = self.std_at(j)
    if sd > 1.0e-12 {
      out.push((row[j] - self.means[j]) / sd)
    } else {
      out.push(0.0)
    }
  }
  out
}

///|
pub impl OnlineFrameStage for WelfordStats with fn update(self, row) {
  self.update_one(row)
}

///|
pub impl OnlineFrameStage for WelfordStats with fn transform_row(self, row) {
  self.zscore_row(row)
}

///|
pub impl OnlineFrameStage for WelfordStats with fn update_transform(self, row) {
  self.update_one(row)
  self.zscore_row(row)
}

///|
/// Bounded-memory Count-Min Sketch for streaming categorical frequency tracking.
pub struct CountMinSketch {
  width : Int32
  depth : Int32
  table : Array[Int64]
  total : Array[Int64]
}

///|
pub fn CountMinSketch::new(
  width~ : Int32 = 128,
  depth~ : Int32 = 4,
) -> CountMinSketch raise @ml_spec.Refused {
  if width < 8 || depth < 1 {
    raise @ml_spec.Param("CountMinSketch requires width >= 8 and depth >= 1")
  }
  { width, depth, table: Array::make(width * depth, 0L), total: [0L], }
}

///|
fn cms_hash(key : String, row : Int32) -> UInt64 {
  let mut h = 14695981039346656037UL ^
    (row.to_int64().reinterpret_as_uint64() * 0x9E3779B97F4A7C15UL)
  for ch in key {
    h = h ^ ch.to_int().to_int64().reinterpret_as_uint64()
    h = h * 1099511628211UL
  }
  h
}

///|
pub fn CountMinSketch::add(
  self : CountMinSketch,
  key : String,
  count~ : Int64 = 1L,
) -> Unit {
  let w = self.width.to_int64().reinterpret_as_uint64()
  for d = 0; d < self.depth; d = d + 1 {
    let col = (cms_hash(key, d) % w).to_int()
    let idx = d * self.width + col
    self.table[idx] = self.table[idx] + count
  }
  self.total[0] = self.total[0] + count
}

///|
pub fn CountMinSketch::estimate(self : CountMinSketch, key : String) -> Int64 {
  let w = self.width.to_int64().reinterpret_as_uint64()
  let mut best = 0L
  for d = 0; d < self.depth; d = d + 1 {
    let col = (cms_hash(key, d) % w).to_int()
    let v = self.table[d * self.width + col]
    if d == 0 || v < best {
      best = v
    }
  }
  best
}

///|
pub fn CountMinSketch::frequency(self : CountMinSketch, key : String) -> Double {
  let tot = self.total[0]
  if tot <= 0L {
    0.0
  } else {
    self.estimate(key).to_double() / tot.to_double()
  }
}
