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
