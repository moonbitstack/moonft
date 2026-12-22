// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn ft_approx(a : Double, b : Double, tol~ : Double = 1.0e-5) -> Bool {
  (a - b).abs() <= tol
}

///|
test "Wave5 moonft: FreqEnc, SimEnc, OptBin, Scorecard, TfidfFeat, DateFeat, mRMR, NullImp, TsStats" {
  // FreqEnc
  let fe = @encode.FreqEnc::fit(["a", "a", "b", "a"])
  let fv = fe.transform(["a", "b", "c"])
  assert_true(ft_approx(fv[0], 0.75) && ft_approx(fv[1], 0.25) && fv[2] == 0.0)

  // SimEnc typo tolerance
  let se = @encode.SimEnc::fit(["california", "texas"])
  let sv = se.transform(["californai"])
  assert_true(sv[0][0] > sv[0][1])

  // OptBin monotone increasing event rates
  let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let ys = [0, 1, 1, 0, 0, 0, 1, 1]
  let ob = @encode.opt_bin_monotone(xs[:], ys[:], n_prebins=4, increasing=true)
  assert_true(ob.event_rates.length() < 4)
  for i = 0; i < ob.event_rates.length() - 1; i = i + 1 {
    assert_true(ob.event_rates[i] <= ob.event_rates[i + 1] + 1.0e-12)
  }
  let p1 = @encode.scorecard_points(0.0, 1.0, base_score=600.0, pdo=20.0)
  let p2 = @encode.scorecard_points(
    0.6931471805599453,
    1.0,
    base_score=600.0,
    pdo=20.0,
  )
  assert_true(ft_approx(p1 - p2, 20.0, tol=1.0e-4))

  // TfidfFeat L2 normalized
  let tf = @encode.TfidfFeat::fit(["alpha beta", "beta gamma"])
  let tm = tf.transform(["alpha beta"])
  let mut n2 = 0.0
  for v in tm[0] {
    n2 += v * v
  }
  assert_true(ft_approx(n2, 1.0))

  // DateFeat cyclical continuity: Sunday 23h vs Monday 0h
  let (s1, c1) = @scale.cyclical_pair(23.5, 24.0)
  let (s2, c2) = @scale.cyclical_pair(0.5, 24.0)
  let dist = ((s1 - s2) * (s1 - s2) + (c1 - c2) * (c1 - c2)).sqrt()
  assert_true(dist < 0.3)
  assert_eq(@scale.date_features(2026, 12, 22, 1, 10).length(), 12)

  // mRMR drops cloned redundant feature in favor of complementary feature
  let x_mr = @spec.from_rows([
    [1.0, 1.0, 0.0],
    [2.0, 2.0, 1.0],
    [3.0, 3.0, 0.0],
    [4.0, 4.0, 1.0],
    [5.0, 5.0, 0.0],
    [6.0, 6.0, 1.0],
  ])
  let y_mr = [1.0, 2.5, 3.0, 4.5, 5.0, 6.5]
  let kept = @select.mrmr_select(x_mr, y_mr[:], 2)
  assert_eq(kept.length(), 2)
  assert_true(kept.contains(2))
  let _ = @select.null_imp_select(x_mr, y_mr[:], n_perms=10)

  // TsLagMatrix & TsStats
  let lags = @synth.ts_lag_matrix([10.0, 20.0, 30.0, 40.0], 2)
  assert_eq(lags, [[20.0, 10.0], [30.0, 20.0]])
  let st = @synth.ts_stats([1.0, 2.0, 3.0, 4.0])
  assert_true(ft_approx(st[0], 2.5) && ft_approx(st[2], 1.0))
}
