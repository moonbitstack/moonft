// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Encode a periodic coordinate (e.g. hour in `[0, 24)`) into smooth `(sin, cos)` components.
pub fn cyclical_pair(val : Double, period : Double) -> (Double, Double) {
  let angle = 2.0 * @math.PI * val / period
  (@math.sin(angle), @math.cos(angle))
}

///|
/// Expand calendar parts `(year, month, day, weekday, hour)` into numeric + cyclical features.
pub fn date_features(
  year : Int32,
  month : Int32,
  day : Int32,
  weekday : Int32,
  hour : Int32,
) -> Array[Double] {
  let (ms, mc) = cyclical_pair(month.to_double(), 12.0)
  let (ws, wc) = cyclical_pair(weekday.to_double(), 7.0)
  let (hs, hc) = cyclical_pair(hour.to_double(), 24.0)
  let is_weekend = if weekday >= 5 { 1.0 } else { 0.0 }
  [
    year.to_double(),
    month.to_double(),
    day.to_double(),
    weekday.to_double(),
    hour.to_double(),
    is_weekend,
    ms,
    mc,
    ws,
    wc,
    hs,
    hc,
  ]
}

///|
/// Calendar feature extractor backed by `@moondate.Date`.
pub struct DateFeat {
  ref_days : Int32
}

///|
pub fn DateFeat::new(
  ref_year~ : Int32 = 2020,
  ref_month~ : Int32 = 1,
  ref_day~ : Int32 = 1,
) -> DateFeat raise @ml_spec.Refused {
  let d = @moondate.Date::new(ref_year, ref_month, ref_day) catch {
    e => raise @ml_spec.Param(e.to_string())
  }
  { ref_days: d.days(), }
}

///|
/// Extract `[year, quarter, month, iso_week, iso_weekday, day, is_weekend, is_month_start, is_month_end, days_since_ref, sin_m, cos_m]` for a calendar date.
pub fn DateFeat::extract_ymd(
  self : DateFeat,
  year : Int32,
  month : Int32,
  day : Int32,
) -> Array[Double] raise @ml_spec.Refused {
  let d = @moondate.Date::new(year, month, day) catch {
    e => raise @ml_spec.Data(e.to_string())
  }
  let (_, iso_week, iso_wd) = d.isocalendar()
  let quarter = (month - 1) / 3 + 1
  let is_weekend = if iso_wd >= 6 { 1.0 } else { 0.0 }
  let is_month_start = if day == 1 { 1.0 } else { 0.0 }
  let month_len = @moondate.length(year, month)
  let is_month_end = if day == month_len { 1.0 } else { 0.0 }
  let days_since = (d.days() - self.ref_days).to_double()
  let (ms, mc) = cyclical_pair(month.to_double(), 12.0)
  [
    year.to_double(),
    quarter.to_double(),
    month.to_double(),
    iso_week.to_double(),
    iso_wd.to_double(),
    day.to_double(),
    is_weekend,
    is_month_start,
    is_month_end,
    days_since,
    ms,
    mc,
  ]
}

///|
/// Periodic projection mapping each feature `x` to `[sin(2*pi*x/p), cos(2*pi*x/p)]`.
pub struct CyclicalFeatures {
  periods : Array[Double]
  cols : Array[String]
}

///|
pub fn CyclicalFeatures::new(
  periods : Array[Double],
  cols~ : Array[String] = [],
) -> CyclicalFeatures raise @ml_spec.Refused {
  if periods.length() == 0 {
    raise @ml_spec.Param("CyclicalFeatures requires at least one period")
  }
  for p in periods {
    if p <= 0.0 {
      raise @ml_spec.Param("CyclicalFeatures period must be positive")
    }
  }
  { periods: periods.copy(), cols: cols.copy(), }
}

///|
pub fn CyclicalFeatures::feature_names_out(
  self : CyclicalFeatures,
  input_names : Array[String],
) -> Array[String] {
  let _ = self.periods.length()
  let out : Array[String] = []
  for name in input_names {
    out.push("\{name}_sin")
    out.push("\{name}_cos")
  }
  out
}

///|
pub impl @ml_spec.Transformer for CyclicalFeatures with fn fit(self, _x) {
  self
}

///|
pub impl @ml_spec.Transformer for CyclicalFeatures with fn transform(self, x) {
  let (n, m, rows) = @spec.to_rows(x)
  if m != self.periods.length() {
    raise @ml_spec.Shape("CyclicalFeatures column count mismatch")
  }
  let two_pi = 2.0 * @math.PI
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let feat : Array[Double] = []
    for j = 0; j < m; j = j + 1 {
      let angle = two_pi * rows[i][j] / self.periods[j]
      feat.push(@math.sin(angle))
      feat.push(@math.cos(angle))
    }
    out.push(feat)
  }
  @spec.from_rows(out)
}

///|
pub impl @pipe.FrameTransform for CyclicalFeatures with fn transform_frame(
  self,
  df,
) {
  if self.cols.length() != self.periods.length() {
    raise @col.ShapeMismatch(
      "CyclicalFeatures cols and periods length mismatch",
    )
  }
  let two_pi = 2.0 * @math.PI
  let mut out = df
  for j = 0; j < self.cols.length(); j = j + 1 {
    let cname = self.cols[j]
    let p = self.periods[j]
    let s = df.column(cname)
    let sv : Array[Double] = []
    let cv : Array[Double] = []
    for r = 0; r < s.len(); r = r + 1 {
      let v = s.get(r).as_f64().unwrap_or(0.0)
      let angle = two_pi * v / p
      sv.push(@math.sin(angle))
      cv.push(@math.cos(angle))
    }
    out = out.with_column(@col.Series::from_f64("\{cname}_sin", sv))
    out = out.with_column(@col.Series::from_f64("\{cname}_cos", cv))
  }
  out
}

///|
pub impl @ml_spec.AotCompilable for CyclicalFeatures with fn emit_mbt_predict(
  self,
  fn_name,
) {
  let body = "let periods : Array[Double] = " +
    @spec.fmt_f64_array(self.periods) +
    "\n  let mut acc = 0.0\n  for i = 0; i < periods.length() && i < x.length(); i = i + 1 {\n    let a = 6.283185307179586 * x[i] / periods[i]\n    acc = acc + @math.sin(a) + @math.cos(a)\n  }\n  acc"
  @spec.emit_aot_fn(fn_name, body)
}
