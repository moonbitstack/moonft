///|
/// SI physical dimension exponent vector `[M, L, T, I, Theta]` guarding symbolic synthesis.
#derive(Eq, @debug.Debug)
pub(all) struct UnitDim {
  mass : Int32
  length : Int32
  time : Int32
  current : Int32
  temp : Int32
}

///|
pub fn UnitDim::dimensionless() -> UnitDim {
  { mass: 0, length: 0, time: 0, current: 0, temp: 0, }
}

///|
pub fn UnitDim::mul(self : UnitDim, other : UnitDim) -> UnitDim {
  {
    mass: self.mass + other.mass,
    length: self.length + other.length,
    time: self.time + other.time,
    current: self.current + other.current,
    temp: self.temp + other.temp,
  }
}

///|
pub fn UnitDim::div(self : UnitDim, other : UnitDim) -> UnitDim {
  {
    mass: self.mass - other.mass,
    length: self.length - other.length,
    time: self.time - other.time,
    current: self.current - other.current,
    temp: self.temp - other.temp,
  }
}

///|
/// Guard additive combination: refuses mismatched physical dimensions.
pub fn UnitDim::check_add(
  self : UnitDim,
  other : UnitDim,
) -> UnitDim raise @ml_spec.Refused {
  if self != other {
    raise @ml_spec.Param(
      "incompatible physical dimensions for addition/subtraction",
    )
  }
  self
}

///|
pub(all) enum SymbolicOp {
  Ratio
  Product
  Diff
  Log1p
  Square
  SqrtAbs
}

///|
/// Generates nonlinear symbolic ratio/product/difference/unary interaction features
/// with optional `UnitDim` dimensional consistency checks.
pub struct SymbolicFeatureBuilder {
  ops : Array[SymbolicOp]
  units : Array[UnitDim]
  n_input : Int32
  fitted : Bool
}

///|
pub fn SymbolicFeatureBuilder::new(
  ops~ : Array[SymbolicOp] = [Ratio, Product, Log1p],
  units~ : Array[UnitDim] = [],
) -> SymbolicFeatureBuilder {
  { ops, units: units.copy(), n_input: 0, fitted: false, }
}

///|
pub fn SymbolicFeatureBuilder::feature_names_out(
  self : SymbolicFeatureBuilder,
  input_names : Array[String],
) -> Array[String] {
  let out = input_names.copy()
  let m = input_names.length()
  for op in self.ops {
    match op {
      Log1p =>
        for name in input_names {
          out.push("log1p(\{name})")
        }
      Square =>
        for name in input_names {
          out.push("sq(\{name})")
        }
      SqrtAbs =>
        for name in input_names {
          out.push("sqrt_abs(\{name})")
        }
      Ratio =>
        for i = 0; i < m; i = i + 1 {
          for j = i + 1; j < m; j = j + 1 {
            out.push("\{input_names[i]}/\{input_names[j]}")
          }
        }
      Product =>
        for i = 0; i < m; i = i + 1 {
          for j = i + 1; j < m; j = j + 1 {
            out.push("\{input_names[i]}*\{input_names[j]}")
          }
        }
      Diff =>
        for i = 0; i < m; i = i + 1 {
          for j = i + 1; j < m; j = j + 1 {
            if self.units.length() == m && self.units[i] != self.units[j] {
              continue
            }
            out.push("\{input_names[i]}-\{input_names[j]}")
          }
        }
    }
  }
  out
}

///|
pub impl @ml_spec.Transformer for SymbolicFeatureBuilder with fn fit(self, x) {
  let (_, m, _) = @spec.to_rows(x)
  if self.units.length() > 0 && self.units.length() != m {
    raise @ml_spec.Shape("SymbolicFeatureBuilder units length mismatch")
  }
  { ops: self.ops, units: self.units.copy(), n_input: m, fitted: true, }
}

///|
pub impl @ml_spec.Transformer for SymbolicFeatureBuilder with fn transform(
  self,
  x,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("SymbolicFeatureBuilder is not fitted")
  }
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.n_input {
    raise @ml_spec.Shape("SymbolicFeatureBuilder column count mismatch")
  }
  let out : Array[Array[Double]] = []
  for r = 0; r < n; r = r + 1 {
    let row = rows[r]
    let feat = row.copy()
    for op in self.ops {
      match op {
        Log1p =>
          for j = 0; j < m; j = j + 1 {
            let v = if row[j] > -0.999999 { row[j] } else { -0.999999 }
            feat.push(@math.ln(1.0 + v))
          }
        Square =>
          for j = 0; j < m; j = j + 1 {
            feat.push(row[j] * row[j])
          }
        SqrtAbs =>
          for j = 0; j < m; j = j + 1 {
            feat.push(Double::sqrt(row[j].abs()))
          }
        Ratio =>
          for i = 0; i < m; i = i + 1 {
            for j = i + 1; j < m; j = j + 1 {
              let den = if row[j].abs() > 1.0e-12 {
                row[j]
              } else if row[j] >= 0.0 {
                1.0e-12
              } else {
                -1.0e-12
              }
              feat.push(row[i] / den)
            }
          }
        Product =>
          for i = 0; i < m; i = i + 1 {
            for j = i + 1; j < m; j = j + 1 {
              feat.push(row[i] * row[j])
            }
          }
        Diff =>
          for i = 0; i < m; i = i + 1 {
            for j = i + 1; j < m; j = j + 1 {
              if self.units.length() == m && self.units[i] != self.units[j] {
                continue
              }
              feat.push(row[i] - row[j])
            }
          }
      }
    }
    out.push(feat)
  }
  @spec.from_rows(out)
}

///|
pub impl @ml_spec.AotCompilable for SymbolicFeatureBuilder with fn emit_mbt_predict(
  self,
  fn_name,
) {
  if !self.fitted {
    raise @ml_spec.NotFitted("SymbolicFeatureBuilder is not fitted")
  }
  let body = "let mut acc = 0.0\n  for i = 0; i < \{self.n_input} && i < x.length(); i = i + 1 { acc = acc + x[i] }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}
