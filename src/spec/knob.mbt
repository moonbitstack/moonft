///|
/// Three-layer configurable feature-engineering knobs backed by `@moonknob`.
#derive(Eq, @debug.Debug)
pub(all) struct FeatConfig {
  smoothing : Double
  rare_tol : Double
  min_bin_pct : Double
  max_depth : Int32
  max_generated_cols : Int32
  seed : UInt64
}

///|
/// Default configuration preset for `FeatConfig`.
pub fn FeatConfig::defaults() -> FeatConfig {
  {
    smoothing: 10.0,
    rare_tol: 0.05,
    min_bin_pct: 0.05,
    max_depth: 2,
    max_generated_cols: 512,
    seed: 42UL,
  }
}

///|
/// Schema metadata describing every knob in `FeatConfig`.
pub fn FeatConfig::schema() -> @moonknob.KnobSchema {
  @moonknob.KnobSchema::new([
    @moonknob.KnobMeta::new(
      "smoothing",
      type_name="Double",
      default_repr="10.0",
      doc="Target encoding empirical-Bayes smoothing weight.",
    ),
    @moonknob.KnobMeta::new(
      "rare_tol",
      type_name="Double",
      default_repr="0.05",
      doc="Minimum category share retained by RareLabelEncoder.",
    ),
    @moonknob.KnobMeta::new(
      "min_bin_pct",
      type_name="Double",
      default_repr="0.05",
      doc="Minimum sample share required per OptBin bin.",
    ),
    @moonknob.KnobMeta::new(
      "max_depth",
      type_name="Int32",
      default_repr="2",
      doc="Maximum relational synthesis recursion depth.",
    ),
    @moonknob.KnobMeta::new(
      "max_generated_cols",
      type_name="Int32",
      default_repr="512",
      doc="Hard upper bound on synthesized columns before refusing.",
    ),
    @moonknob.KnobMeta::new(
      "seed",
      type_name="UInt64",
      default_repr="42",
      doc="Deterministic RNG seed for CV, permutations, and knockoffs.",
    ),
  ])
}

///|
/// Merge two `FeatConfig` layers under `@moonknob` precedence rules.
pub fn FeatConfig::merge(
  base : FeatConfig,
  over : FeatConfig,
  wins~ : @moonknob.Wins = @moonknob.Extra,
) -> FeatConfig {
  let m = @moonknob.Merge::new(wins)
  {
    smoothing: m.pick("smoothing", base.smoothing, Some(over.smoothing)),
    rare_tol: m.pick("rare_tol", base.rare_tol, Some(over.rare_tol)),
    min_bin_pct: m.pick("min_bin_pct", base.min_bin_pct, Some(over.min_bin_pct)),
    max_depth: m.pick("max_depth", base.max_depth, Some(over.max_depth)),
    max_generated_cols: m.pick(
      "max_generated_cols",
      base.max_generated_cols,
      Some(over.max_generated_cols),
    ),
    seed: m.pick("seed", base.seed, Some(over.seed)),
  }
}

///|
/// Guard generated column count against `max_generated_cols` to prevent combinatorial blowup.
pub fn FeatConfig::guard_cols(
  self : FeatConfig,
  count : Int32,
) -> Unit raise @ml_spec.Refused {
  if count > self.max_generated_cols {
    raise @ml_spec.Param(
      "generated column count \{count} exceeds max_generated_cols=\{self.max_generated_cols}",
    )
  }
}
