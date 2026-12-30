// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wave A1: FeatConfig, WelfordStats, CountMinSketch, UnitDim" {
  let base = @moonft.FeatConfig::defaults()
  let over : @moonft.FeatConfig = { ..base, max_generated_cols: 4, }
  let merged = @moonft.FeatConfig::merge(base, over)
  assert_eq(merged.max_generated_cols, 4)
  let refused : Result[Unit, @ml_spec.Refused] = try {
    merged.guard_cols(10)
    Ok(())
  } catch {
    e => Err(e)
  }
  assert_true(refused is Err(_))

  let wf = @moonft.WelfordStats::new(2)
  let _ = @moonft.OnlineFrameStage::update_transform(wf, [2.0, 10.0][:])
  let _ = @moonft.OnlineFrameStage::update_transform(wf, [4.0, 20.0][:])
  assert_true((wf.means[0] - 3.0).abs() < 1.0e-12)
  assert_true((wf.std_at(0) - 1.0).abs() < 1.0e-12)

  let cms = @moonft.CountMinSketch::new()
  cms.add("apple", count=3L)
  cms.add("banana", count=1L)
  assert_true(cms.estimate("apple") >= 3L)
  assert_true(cms.frequency("apple") > cms.frequency("banana"))

  let mass : @moonft.UnitDim = {
    mass: 1,
    length: 0,
    time: 0,
    current: 0,
    temp: 0,
  }
  let vel : @moonft.UnitDim = {
    mass: 0,
    length: 1,
    time: -1,
    current: 0,
    temp: 0,
  }
  let mom = mass.mul(vel)
  assert_eq(mom.mass, 1)
  assert_eq(mom.time, -1)
  let bad_add : Result[@moonft.UnitDim, @ml_spec.Refused] = Ok(
    mass.check_add(vel),
  ) catch {
    e => Err(e)
  }
  assert_true(bad_add is Err(_))
}

///|
test "Wave A1: GapEnc, MinHashEnc, OptBin2d, WoeSpline, Scorecard, CsiMonitor" {
  let cats = ["california", "californai", "texas", "texass", "florida"]
  let gap = @moonft.GapEnc::new(n_components=3).fit(cats[:])
  assert_eq(gap.topic_names().length(), 3)
  let gv = gap.transform(["california"][:])
  assert_eq(gv[0].length(), 3)

  let mh = @moonft.MinHashEnc::new(n_components=8)
  let mv = mh.transform(["california", "texas"][:])
  assert_eq(mv[0].length(), 8)

  let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let ys = [0, 0, 1, 0, 1, 1, 1, 1]
  let mip = @moonft.opt_bin_mip(xs[:], ys[:], n_prebins=4, mode=@encode.Asc)
  for i = 0; i < mip.event_rates.length() - 1; i = i + 1 {
    assert_true(mip.event_rates[i] <= mip.event_rates[i + 1] + 1.0e-12)
  }
  let sp = @moonft.WoeSpline::from_optbin(mip, 1.0, 8.0)
  let v_mid = sp.eval(4.5)
  assert_true(!v_mid.is_nan())

  let ob2 = @moonft.OptBin2d::fit(xs[:], xs[:], ys[:], n_bins=3)
  assert_true(ob2.event_rates.length() >= 1)

  let sc = @moonft.Scorecard::new([1.0, 0.5])
  assert_true(sc.score([0.1, -0.2]) > 0.0)

  let csi_m = @moonft.CsiMonitor::new([0.5, 0.5], [10.0, -10.0])
  let (csi0, _) = csi_m.evaluate([0.5, 0.5][:])
  assert_true(csi0.abs() < 1.0e-12)
  let (csi1, shifts) = csi_m.evaluate([0.8, 0.2][:])
  assert_true(csi1 > 0.1 && shifts[0] > 0.0)
}

///|
test "Wave A1: MathFeat, RelFeat, DateFeat, AggJoiner, Catch22, PathSignature, KnockoffFilter" {
  let xm = @moonft.from_rows([[1.0, 3.0], [2.0, 6.0]])
  let mf = @ml_spec.Transformer::fit(
    @moonft.MathFeat::new(ops=[@scale.Sum, @scale.Mean]),
    xm,
  )
  let mo = @moonft.to_rows(@ml_spec.Transformer::transform(mf, xm)).2
  assert_eq(mo[0], [1.0, 3.0, 4.0, 2.0])

  let df_rel = @col.DataFrame::new([
    @col.Series::from_str("g", ["a", "a", "b", "b"]),
    @col.Series::from_f64("v", [10.0, 20.0, 100.0, 100.0]),
  ]) catch {
    _ => abort("df_rel failed")
  }
  let rf = @moonft.FrameTransformer::fit_df(
    @moonft.RelFeat::new(group_col="g"),
    df_rel,
    ["v"],
  )
  let ro = @moonft.FrameTransformer::transform_df(rf, df_rel)
  assert_eq(ro.width(), 5)

  let df_date = @moonft.DateFeat::new(ref_year=2026, ref_month=1, ref_day=1)
  let dv = df_date.extract_ymd(2026, 1, 11)
  assert_eq(dv.length(), 12)
  assert_true((dv[9] - 10.0).abs() < 1.0e-9)

  // AggJoiner backward asof guard (t_aux <= t_main)
  let main = @col.DataFrame::new([
    @col.Series::from_i64("id", [1L, 2L]),
    @col.Series::from_i64("t", [10L, 10L]),
  ]) catch {
    _ => abort("main failed")
  }
  let aux = @col.DataFrame::new([
    @col.Series::from_i64("id", [1L, 1L, 2L]),
    @col.Series::from_i64("t", [5L, 20L, 8L]),
    @col.Series::from_f64("amt", [30.0, 999.0, 40.0]),
  ]) catch {
    _ => abort("aux failed")
  }
  let aj = @moonft.AggJoiner::new(
    main_key="id",
    aux_key="id",
    ["amt"],
    aggs=[@synth.Sum],
    time_col="t",
  ).transform(main, aux)
  assert_eq(aj.column("join_SUM_amt").get(0).as_f64().unwrap(), 30.0)
  assert_eq(aj.column("join_SUM_amt").get(1).as_f64().unwrap(), 40.0)

  // Catch22 & PathSignature Levy area antisymmetry
  let ts = [1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0]
  assert_eq(@moonft.catch22_features(ts[:]).length(), 22)
  let p_fwd = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
  let p_rev = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
  let s_fwd = @moonft.path_signature_2(p_fwd)
  let s_rev = @moonft.path_signature_2(p_rev)
  assert_eq(s_fwd.length(), 6)
  assert_true(
    @moonft.levy_area(s_fwd[:], 2, 0, 1) * @moonft.levy_area(s_rev[:], 2, 0, 1) <
    0.0,
  )

  // KnockoffFilter & StabilitySelect
  let xk = @moonft.from_rows([
    [1.0, 0.2, 5.0],
    [2.0, -0.5, 4.0],
    [3.0, 0.1, 6.0],
    [4.0, -0.3, 3.0],
    [5.0, 0.4, 7.0],
    [6.0, -0.2, 2.0],
  ])
  let yk = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
  let kf = @moonft.KnockoffFilter::new(q=0.5).fit(xk, yk[:])
  assert_eq(kf.statistics().length(), 3)
  let st = @moonft.StabilitySelect::new(n_boot=6, threshold=0.3).fit(xk, yk)
  assert_eq(st.probabilities().length(), 3)
}

///|
test "F01: FeatPipe builder and stage_aot inline code emission" {
  let cap = @moonft.ArbitraryOutlierCapper::new([0.0, 0.0], [10.0, 10.0])
  let pipe = @moonft.FeatPipe::new()
    .push_matrix(@moonft.stage_aot(cap))
    .with_names(["a", "b"])
  assert_eq(pipe.names_out(["x", "y"]), ["a", "b"])
  let out = @moonft.to_rows(
      @ml_spec.Transformer::transform(
        pipe,
        @moonft.from_rows([[-5.0, 20.0], [3.0, 7.0]]),
      ),
    ).2
  assert_eq(out, [[0.0, 10.0], [3.0, 7.0]])
  let code = @ml_spec.AotCompilable::emit_mbt_predict(pipe, "fe")
  assert_true(code.contains("fe_s0"))
  assert_true(code.contains("inlined=1"))
  let empty_code = @moonft.FeatPipe::new().to_mbt("fe_empty")
  assert_true(empty_code.contains("matrix_stages=0"))
}

///|
test "F31: multi-level Haar/db4 wavelets, time_augment, lead_lag, path_signature_3" {
  let sig = [1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0]
  let (h_ratios, h_ent) = @moonft.haar_packet_energy(sig[:], levels=3)
  assert_eq(h_ratios.length(), 4)
  let mut h_sum = 0.0
  for r in h_ratios {
    h_sum += r
  }
  assert_true((h_sum - 1.0).abs() < 1.0e-12 && h_ent >= 0.0)

  let (d_ratios, d_ent) = @moonft.db4_energy(sig[:], levels=2)
  assert_eq(d_ratios.length(), 3)
  let mut d_sum = 0.0
  for r in d_ratios {
    d_sum += r
  }
  assert_true((d_sum - 1.0).abs() < 1.0e-12 && d_ent >= 0.0)
  // Constant signal has zero db4 detail energy.
  let (c_ratios, _) = @moonft.db4_energy(
    [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0][:],
    levels=1,
  )
  assert_true(c_ratios[0].abs() < 1.0e-12)
  assert_true((c_ratios[1] - 1.0).abs() < 1.0e-12)

  // Time augmentation and mismatch guard
  let aug = @moonft.time_augment([0.0, 1.5, 4.0][:], [[1.0], [2.0], [3.0]])
  assert_eq(aug.length(), 3)
  assert_eq(aug[1], [1.5, 2.0])
  let bad_aug : Result[Array[Array[Double]], @ml_spec.Refused] = Ok(
    @moonft.time_augment([0.0][:], [[1.0], [2.0]]),
  ) catch {
    e => Err(e)
  }
  assert_true(bad_aug is Err(_))

  // Lead-Lag path length 2n - 1 and coordinates
  let ll = @moonft.lead_lag([1.0, 3.0, 2.0][:])
  assert_eq(ll, [[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [2.0, 3.0], [2.0, 2.0]])

  // Order-3 signature width d + d^2 + d^3 and Chen's identity on 1D line
  let s1d = @moonft.path_signature_3([[0.0], [1.0], [3.0]])
  assert_eq(s1d.length(), 3)
  assert_true((s1d[0] - 3.0).abs() < 1.0e-12)
  assert_true((s1d[1] - 4.5).abs() < 1.0e-12)
  assert_true((s1d[2] - 4.5).abs() < 1.0e-12) // 3^3 / 6 = 4.5

  let s2d = @moonft.path_signature_3(ll)
  assert_eq(s2d.length(), 2 + 4 + 8)
  // Order-1 and order-2 prefixes match path_signature_2 exactly.
  let s2d_prefix = @moonft.path_signature_2(ll)
  for i = 0; i < s2d_prefix.length(); i = i + 1 {
    assert_true((s2d[i] - s2d_prefix[i]).abs() < 1.0e-12)
  }
}
