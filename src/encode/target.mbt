///|
/// Smoothed target encoder `(sum_y + smoothing * global_mean) / (count + smoothing)`.
pub struct TargetEncoder {
  smoothing : Double
  global_mean : Double
  mapping : Map[String, Double]
}

///|
pub fn TargetEncoder::new(smoothing~ : Double = 10.0) -> TargetEncoder {
  { smoothing, global_mean: 0.0, mapping: Map([]), }
}

///|
pub fn TargetEncoder::fit(
  self : TargetEncoder,
  cats : Array[String],
  y : Array[Double],
) -> TargetEncoder raise @ml_spec.Refused {
  if cats.length() != y.length() || cats.length() == 0 {
    raise @ml_spec.Shape("TargetEncoder input length mismatch")
  }
  let mut gsum = 0.0
  for v in y {
    gsum = gsum + v
  }
  let gmean = gsum / y.length().to_double()
  let sums : Map[String, Double] = Map([])
  let cnts : Map[String, Int32] = Map([])
  for i = 0; i < cats.length(); i = i + 1 {
    let k = cats[i]
    sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
    cnts[k] = cnts.get(k).unwrap_or(0) + 1
  }
  let mp : Map[String, Double] = Map([])
  for k, s in sums {
    let n = cnts[k].to_double()
    mp[k] = (s + self.smoothing * gmean) / (n + self.smoothing)
  }
  { smoothing: self.smoothing, global_mean: gmean, mapping: mp, }
}

///|
pub fn TargetEncoder::transform(
  self : TargetEncoder,
  cats : Array[String],
) -> Array[Double] {
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
/// Out-of-fold leakage-free target encoder powered by `@moondata/split.k_fold`.
pub struct CrossFoldTargetEncoder {
  smoothing : Double
  n_splits : Int32
  seed : UInt64
  global_mean : Double
  mapping : Map[String, Double]
  col_name : String
  out_name : String
  fitted : Bool
}

///|
pub fn CrossFoldTargetEncoder::new(
  smoothing~ : Double = 10.0,
  n_splits~ : Int32 = 5,
  seed~ : UInt64 = 42UL,
  col_name~ : String = "",
  out_name~ : String = "",
) -> CrossFoldTargetEncoder raise @ml_spec.Refused {
  if n_splits < 2 {
    raise @ml_spec.Param("CrossFoldTargetEncoder requires n_splits >= 2")
  }
  {
    smoothing,
    n_splits,
    seed,
    global_mean: 0.0,
    mapping: Map([]),
    col_name,
    out_name,
    fitted: false,
  }
}

///|
pub fn CrossFoldTargetEncoder::fit_transform_oof(
  self : CrossFoldTargetEncoder,
  cats : Array[String],
  y : Array[Double],
) -> (CrossFoldTargetEncoder, Array[Double]) raise @ml_spec.Refused {
  let n = cats.length()
  if n != y.length() || n < self.n_splits {
    raise @ml_spec.Shape("CrossFoldTargetEncoder length mismatch or too small")
  }
  let folds = @split.k_fold(
    n,
    n_splits=self.n_splits,
    shuffle=true,
    seed=self.seed,
  ) catch {
    e => raise @ml_spec.Data(e.message())
  }
  let oof = Array::make(n, 0.0)
  for fold in folds {
    let mut gsum = 0.0
    let sums : Map[String, Double] = Map([])
    let cnts : Map[String, Double] = Map([])
    for i in fold.train {
      let k = cats[i]
      gsum = gsum + y[i]
      sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
      cnts[k] = cnts.get(k).unwrap_or(0.0) + 1.0
    }
    let fold_mean = if fold.train.length() > 0 {
      gsum / fold.train.length().to_double()
    } else {
      0.0
    }
    for i in fold.val {
      let k = cats[i]
      match (sums.get(k), cnts.get(k)) {
        (Some(s), Some(c)) =>
          oof[i] = (s + self.smoothing * fold_mean) / (c + self.smoothing)
        _ => oof[i] = fold_mean
      }
    }
  }
  let mut tot = 0.0
  let full_sums : Map[String, Double] = Map([])
  let full_cnts : Map[String, Double] = Map([])
  for i = 0; i < n; i = i + 1 {
    let k = cats[i]
    tot = tot + y[i]
    full_sums[k] = full_sums.get(k).unwrap_or(0.0) + y[i]
    full_cnts[k] = full_cnts.get(k).unwrap_or(0.0) + 1.0
  }
  let global_mean = tot / n.to_double()
  let mapping : Map[String, Double] = Map([])
  for kv in full_sums {
    let c = full_cnts[kv.0]
    mapping[kv.0] = (kv.1 + self.smoothing * global_mean) / (c + self.smoothing)
  }
  (
    {
      smoothing: self.smoothing,
      n_splits: self.n_splits,
      seed: self.seed,
      global_mean,
      mapping,
      col_name: self.col_name,
      out_name: self.out_name,
      fitted: true,
    },
    oof,
  )
}

///|
pub fn CrossFoldTargetEncoder::transform(
  self : CrossFoldTargetEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("CrossFoldTargetEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
pub impl @pipe.FrameTransform for CrossFoldTargetEncoder with fn transform_frame(
  self,
  df,
) {
  if !self.fitted {
    raise @col.Broken("CrossFoldTargetEncoder is not fitted")
  }
  if self.col_name == "" {
    raise @col.MissingColumn("CrossFoldTargetEncoder col_name is empty")
  }
  let s = df.column(self.col_name)
  let cats : Array[String] = Array::makei(s.len(), r => s.get(r).to_display())
  let encoded = self.transform(cats) catch {
    e => raise @col.Broken(e.message())
  }
  let dst = if self.out_name == "" {
    "\{self.col_name}_te"
  } else {
    self.out_name
  }
  df.with_column(@col.Series::from_f64(dst, encoded))
}

///|
pub impl @ml_spec.AotCompilable for CrossFoldTargetEncoder with fn emit_mbt_predict(
  self,
  fn_name,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("CrossFoldTargetEncoder is not fitted")
  }
  @spec.emit_aot_fn(fn_name, "let _ = x\n  \{self.global_mean}")
}

///|
/// Ordered target encoder delegating directly to `@moonml/preprocess.OrderedTargetStats`.
pub struct OrderedTargetEncoder {
  smoothing : Double
  vocab : Map[String, Int32]
  global_mean : Double
  mapping : Map[String, Double]
  fitted : Bool
}

///|
pub fn OrderedTargetEncoder::new(
  smoothing~ : Double = 1.0,
) -> OrderedTargetEncoder {
  {
    smoothing,
    vocab: Map([]),
    global_mean: 0.0,
    mapping: Map([]),
    fitted: false,
  }
}

///|
pub fn OrderedTargetEncoder::fit_transform_ordered(
  self : OrderedTargetEncoder,
  cats : Array[String],
  y : Array[Double],
) -> (OrderedTargetEncoder, Array[Double]) raise @ml_spec.Refused {
  if cats.length() != y.length() || cats.length() == 0 {
    raise @ml_spec.Shape("OrderedTargetEncoder length mismatch")
  }
  let mut tot = 0.0
  for v in y {
    tot = tot + v
  }
  let prior = tot / y.length().to_double()
  let vocab : Map[String, Int32] = Map([])
  let ids : Array[Int32] = []
  let sums : Map[String, Double] = Map([])
  let cnts : Map[String, Double] = Map([])
  for i = 0; i < cats.length(); i = i + 1 {
    let k = cats[i]
    let id = match vocab.get(k) {
      Some(existing) => existing
      None => {
        let next = vocab.length()
        vocab[k] = next
        next
      }
    }
    ids.push(id)
    sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
    cnts[k] = cnts.get(k).unwrap_or(0.0) + 1.0
  }
  let stats = @ml_prep.OrderedTargetStats::new(prior~, smoothing=self.smoothing)
  let out = stats.fit_transform_ordered(ids[:], y[:])
  let mapping : Map[String, Double] = Map([])
  for kv in sums {
    let c = cnts[kv.0]
    mapping[kv.0] = (kv.1 + self.smoothing * prior) / (c + self.smoothing)
  }
  (
    {
      smoothing: self.smoothing,
      vocab,
      global_mean: prior,
      mapping,
      fitted: true,
    },
    out,
  )
}

///|
pub fn OrderedTargetEncoder::transform(
  self : OrderedTargetEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("OrderedTargetEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}

///|
/// Leave-one-out target encoder with optional deterministic Gaussian regularisation noise.
pub struct LeaveOneOutEncoder {
  sigma : Double
  seed : UInt64
  global_mean : Double
  mapping : Map[String, Double]
  fitted : Bool
}

///|
pub fn LeaveOneOutEncoder::new(
  sigma~ : Double = 0.0,
  seed~ : UInt64 = 42UL,
) -> LeaveOneOutEncoder {
  { sigma, seed, global_mean: 0.0, mapping: Map([]), fitted: false, }
}

///|
pub fn LeaveOneOutEncoder::fit_transform(
  self : LeaveOneOutEncoder,
  cats : Array[String],
  y : Array[Double],
) -> (LeaveOneOutEncoder, Array[Double]) raise @ml_spec.Refused {
  let n = cats.length()
  if n != y.length() || n == 0 {
    raise @ml_spec.Shape("LeaveOneOutEncoder length mismatch")
  }
  let sums : Map[String, Double] = Map([])
  let cnts : Map[String, Double] = Map([])
  let mut tot = 0.0
  for i = 0; i < n; i = i + 1 {
    let k = cats[i]
    tot = tot + y[i]
    sums[k] = sums.get(k).unwrap_or(0.0) + y[i]
    cnts[k] = cnts.get(k).unwrap_or(0.0) + 1.0
  }
  let global_mean = tot / n.to_double()
  let rng = @moonrand.seeded(@spec.seed_bytes(self.seed))
  let out : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let k = cats[i]
    let c = cnts[k]
    let base = if c > 1.0 { (sums[k] - y[i]) / (c - 1.0) } else { global_mean }
    let noise = if self.sigma > 0.0 {
      @moonrand.gauss(rng, mu=0.0, sigma=self.sigma)
    } else {
      0.0
    }
    out.push(base + noise)
  }
  let mapping : Map[String, Double] = Map([])
  for kv in sums {
    mapping[kv.0] = kv.1 / cnts[kv.0]
  }
  (
    { sigma: self.sigma, seed: self.seed, global_mean, mapping, fitted: true, },
    out,
  )
}

///|
pub fn LeaveOneOutEncoder::transform(
  self : LeaveOneOutEncoder,
  cats : Array[String],
) -> Array[Double] raise @ml_spec.Refused {
  if !self.fitted {
    raise @ml_spec.NotFitted("LeaveOneOutEncoder is not fitted")
  }
  let out : Array[Double] = []
  for c in cats {
    out.push(self.mapping.get(c).unwrap_or(self.global_mean))
  }
  out
}
