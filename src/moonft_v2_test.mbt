///|
fn assert_close(got : Double, want : Double, tol : Double) -> Unit {
  let diff = (got - want).abs()
  if diff > tol {
    abort("expected \{want}, got \{got} (diff=\{diff})")
  }
}

///|
test "impute v2: Winsorizer, ArbitraryOutlierCapper, GroupImputer, TimeSeriesImputer, MiceImputer" {
  // Winsorizer IQR & upper/lower cap enforcement + AOT emission
  let x = @ml_spec.matrix_from_rows([
    [-100.0, 1.0],
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 4.0],
    [4.0, 5.0],
    [100.0, 50.0],
  ])
  let w = @ml_spec.Transformer::fit(
    @moonft.Winsorizer::new(capping_method=Iqr, tail=Both, fold=1.5),
    x,
  )
  let w_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(w, x)).2
  let lo = w.lower_caps()
  let hi = w.upper_caps()
  assert_true(w_out[0] >= lo[0] - 1.0e-12 && w_out[0] <= hi[0] + 1.0e-12)
  assert_true(w_out[10] >= lo[0] - 1.0e-12 && w_out[10] <= hi[0] + 1.0e-12)
  assert_true(w_out[11] >= lo[1] - 1.0e-12 && w_out[11] <= hi[1] + 1.0e-12)
  assert_true(w_out[10] < 100.0)
  assert_true(w_out[11] < 50.0)
  let aot_w = @ml_spec.AotCompilable::emit_mbt_predict(w, "cap_fn")
  assert_true(aot_w.contains("fn cap_fn"))

  // ArbitraryOutlierCapper
  let ac = @moonft.ArbitraryOutlierCapper::new([0.0, 1.0], [5.0, 10.0])
  let ac_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(ac, x)).2
  assert_close(ac_out[0], 0.0, 1.0e-12)
  assert_close(ac_out[10], 5.0, 1.0e-12)
  assert_close(ac_out[11], 10.0, 1.0e-12)

  // GroupImputer + FrameTransform
  let nan = 0.0 / 0.0
  let df = @col.DataFrame::new([
    @col.Series::from_str("grp", ["a", "a", "b", "b"]),
    @col.Series::from_f64("val", [10.0, nan, 100.0, nan]),
  ]) catch {
    _ => abort("df failed")
  }
  let gi = @moonft.FrameTransformer::fit_df(
    @moonft.GroupImputer::new(group_col="grp", strategy=Mean),
    df,
    ["val"],
  )
  let gi_df = @pipe.FrameTransform::transform_frame(gi, df) catch {
    _ => abort("gi transform_frame failed")
  }
  let vcol = gi_df.column("val") catch { _ => abort("missing val") }
  assert_close(vcol.get(1).as_f64().unwrap_or(-1.0), 10.0, 1.0e-9)
  assert_close(vcol.get(3).as_f64().unwrap_or(-1.0), 100.0, 1.0e-9)

  // TimeSeriesImputer linear interpolation
  let ts_x = @ml_spec.matrix_from_rows([[1.0], [nan], [nan], [4.0]])
  let ts = @moonft.TimeSeriesImputer::new(mode=LinearInterp)
  let ts_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(ts, ts_x)).2
  assert_close(ts_out[1], 2.0, 1.0e-9)
  assert_close(ts_out[2], 3.0, 1.0e-9)

  // MiceImputer injecting @moonml/linear.Ridge
  let x_m = @ml_spec.matrix_from_rows([
    [1.0, 3.0],
    [2.0, 5.0],
    [3.0, 7.0],
    [4.0, nan],
    [5.0, 11.0],
  ])
  let mice = @ml_spec.Transformer::fit(
    @moonft.MiceImputer::new(
      () => {
        @linear.Ridge::new(alpha=1.0e-4) catch {
          _ => abort("ridge init failed")
        }
      },
      max_iter=8,
    ),
    x_m,
  )
  let m_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(mice, x_m)).2
  assert_close(m_out[7], 9.0, 0.25)
}

///|
test "encode v2: CrossFold, Ordered parity, LOO, JamesStein, MEstimate, Helmert, RareLabel" {
  let cats = ["a", "a", "a", "b", "b", "b", "c", "c"]
  let y = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]

  // CrossFoldTargetEncoder
  let (cf, oof) = @moonft.CrossFoldTargetEncoder::new(
    smoothing=2.0,
    n_splits=4,
    seed=7UL,
  ).fit_transform_oof(cats, y)
  assert_eq(oof.length(), 8)
  let unseen = cf.transform(["z"])
  assert_close(unseen[0], 5.0 / 8.0, 1.0e-9)
  let aot_cf = @ml_spec.AotCompilable::emit_mbt_predict(cf, "cf_fn")
  assert_true(aot_cf.contains("fn cf_fn"))

  // OrderedTargetEncoder parity with @moonml/preprocess.OrderedTargetStats
  let (ote, ote_out) = @moonft.OrderedTargetEncoder::new(smoothing=1.5).fit_transform_ordered(
    cats, y,
  )
  let ids = [0, 0, 0, 1, 1, 1, 2, 2]
  let ref_stats = @ml_prep.OrderedTargetStats::new(
    prior=5.0 / 8.0,
    smoothing=1.5,
  ).fit_transform_ordered(ids[:], y[:])
  for i = 0; i < ote_out.length(); i = i + 1 {
    assert_close(ote_out[i], ref_stats[i], 1.0e-12)
  }
  assert_eq(ote.transform(["a", "unknown"]).length(), 2)

  // LeaveOneOutEncoder
  let (loo, loo_out) = @moonft.LeaveOneOutEncoder::new(sigma=0.0).fit_transform(
    cats, y,
  )
  // Row 0 is "a" (y=1); remaining "a" are [0, 1] -> mean 0.5
  assert_close(loo_out[0], 0.5, 1.0e-9)
  assert_close(loo.transform(["b"])[0], 1.0 / 3.0, 1.0e-9)

  // JamesStein, MEstimate, Helmert
  let js = @moonft.JamesSteinEncoder::new().fit(cats, y)
  assert_eq(js.transform(["a", "b", "c"]).length(), 3)
  let me = @moonft.MEstimateEncoder::new(m=2.0).fit(cats, y)
  assert_eq(me.transform(["a", "z"]).length(), 2)
  let hm = @moonft.HelmertEncoder::new().fit(["a", "b", "c"])
  let hm_out = hm.transform(["a", "b", "c"])
  assert_eq(hm_out[0].length(), 2)
  assert_close(hm_out[0][0], -0.5, 1.0e-12)
  assert_close(hm_out[1][0], 0.5, 1.0e-12)

  // RareLabelEncoder
  let r_df = @col.DataFrame::new([
    @col.Series::from_str("city", ["a", "a", "a", "b", "b", "tiny"]),
  ]) catch {
    _ => abort("r_df failed")
  }
  let rle = @moonft.FrameTransformer::fit_df(
    @moonft.RareLabelEncoder::new(tol=0.2, replace_with="Other"),
    r_df,
    ["city"],
  )
  let r_out = @pipe.FrameTransform::transform_frame(rle, r_df) catch {
    _ => abort("rle transform failed")
  }
  let c = r_out.column("city") catch { _ => abort("missing city") }
  assert_eq(c.get(5).to_display(), "Other")
}

///|
test "scale v2: DecisionTreeDiscretizer monotone, ArbitraryDiscretizer, CyclicalFeatures" {
  // Non-monotone middle bump smoothed by monotone PAV merge
  let x = @ml_spec.matrix_from_rows([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
    [6.0],
    [7.0],
    [8.0],
  ])
  let y = [1.0, 1.0, 6.0, 6.0, 2.0, 2.0, 9.0, 9.0]
  let dt = @moonft.DecisionTreeDiscretizer::new(
    max_bins=4,
    min_samples_leaf=2,
    monotone=true,
  ).fit_supervised(x, y)
  let means = dt.bin_means()[0]
  for i = 1; i < means.length(); i = i + 1 {
    assert_true(means[i] >= means[i - 1] - 1.0e-12)
  }
  let dt_out = dt.transform(x)
  assert_eq(dt_out.shape(), [8, 1])

  let ad = @moonft.ArbitraryDiscretizer::new([[2.5, 5.5]])
  let ad_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(ad, x)).2
  assert_close(ad_out[0], 0.0, 1.0e-12)
  assert_close(ad_out[3], 1.0, 1.0e-12)
  assert_close(ad_out[7], 2.0, 1.0e-12)

  let cyc = @moonft.CyclicalFeatures::new([24.0], cols=["hour"])
  let cx = @ml_spec.matrix_from_rows([[0.0], [6.0], [12.0]])
  let co = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(cyc, cx)).2
  assert_close(co[0], 0.0, 1.0e-9)
  assert_close(co[1], 1.0, 1.0e-9)
  assert_close(co[2], 1.0, 1.0e-9)
  assert_close(co[3], 0.0, 1.0e-9)
  assert_eq(cyc.feature_names_out(["hour"]), ["hour_sin", "hour_cos"])
}

///|
test "synth v2: 3-table RelationalDataset DFS with cutoff_time leakage block and AOT" {
  let users = @col.DataFrame::new([@col.Series::from_i64("user_id", [1L, 2L])]) catch {
    _ => abort("users failed")
  }
  let orders = @col.DataFrame::new([
    @col.Series::from_i64("order_id", [10L, 11L, 12L]),
    @col.Series::from_i64("user_id", [1L, 1L, 2L]),
    @col.Series::from_i64("ts", [100L, 500L, 120L]),
    @col.Series::from_f64("total", [50.0, 999.0, 30.0]),
  ]) catch {
    _ => abort("orders failed")
  }
  let items = @col.DataFrame::new([
    @col.Series::from_i64("item_id", [100L, 101L, 102L]),
    @col.Series::from_i64("order_id", [10L, 11L, 12L]),
    @col.Series::from_f64("qty", [2.0, 88.0, 1.0]),
  ]) catch {
    _ => abort("items failed")
  }
  let tables : Map[String, @col.DataFrame] = Map([
    ("users", users),
    ("orders", orders),
    ("items", items),
  ])
  let rels = [
    @dataset.RelationEdge::new(
      "users",
      "user_id",
      "orders",
      "user_id",
      time_col="ts",
    ),
    @dataset.RelationEdge::new("orders", "order_id", "items", "order_id"),
  ]
  let rel = @dataset.RelationalDataset::new(tables, rels) catch {
    _ => abort("rel failed")
  }
  let dfs = @moonft.DeepFeatureSynthesis::new(
    agg_primitives=[Sum, Count, NUnique, TimeSinceLast],
    trans_primitives=[Log1p],
    max_depth=1,
  )
  // cutoff_time=200 MUST exclude order 11 (ts=500, total=999.0) for user 1!
  let res = dfs.run(rel, target_table="users", cutoff_time=200L)
  let sum_col = res.frame().column("SUM(orders.total)") catch {
      _ => abort("missing SUM(orders.total)")
    }
  assert_close(sum_col.get(0).as_f64().unwrap_or(-1.0), 50.0, 1.0e-9)
  assert_close(sum_col.get(1).as_f64().unwrap_or(-1.0), 30.0, 1.0e-9)
  let tsl_col = res.frame().column("TIME_SINCE_LAST(orders.total)") catch {
      _ => abort("missing TIME_SINCE_LAST(orders.total)")
    }
  assert_close(tsl_col.get(0).as_f64().unwrap_or(-1.0), 100.0, 1.0e-9)
  assert_close(tsl_col.get(1).as_f64().unwrap_or(-1.0), 80.0, 1.0e-9)
  assert_true(res.lineages().length() >= 4)
  let aot = @ml_spec.AotCompilable::emit_mbt_predict(res, "dfs_score")
  assert_true(aot.contains("SUM(orders.total)"))

  // SymbolicFeatureBuilder
  let sym = @ml_spec.Transformer::fit(
    @moonft.SymbolicFeatureBuilder::new(ops=[Ratio, Product, Square]),
    @ml_spec.matrix_from_rows([[2.0, 4.0], [3.0, 6.0]]),
  )
  let sym_out = @ml_spec.Transformer::transform(
    sym,
    @ml_spec.matrix_from_rows([[2.0, 4.0]]),
  )
  assert_eq(sym_out.shape(), [1, 6])
}

///|
test "select v2: SmartCorrelated, AnovaF, Chi2, DropHighPsi parity, Boruta, DataLoader FramePipeline" {
  // SmartCorrelatedSelection keeps higher-variance column from correlated pair
  let x_corr = @ml_spec.matrix_from_rows([
    [1.0, 10.0, 5.0],
    [2.0, 20.0, 1.0],
    [3.0, 30.0, 8.0],
    [4.0, 40.0, 2.0],
    [5.0, 50.0, 7.0],
  ])
  let scs = @ml_spec.Transformer::fit(
    @moonft.SmartCorrelatedSelection::new(threshold=0.95),
    x_corr,
  )
  assert_eq(scs.selected(), [1, 2])

  // AnovaFSelector & Chi2Selector
  let x_cls = @ml_spec.matrix_from_rows([
    [0.1, 1.0],
    [0.2, 2.0],
    [0.3, 1.0],
    [0.2, 2.0],
    [10.0, 1.0],
    [10.2, 2.0],
    [9.9, 1.0],
    [10.1, 2.0],
  ])
  let y_cls = [0, 0, 0, 0, 1, 1, 1, 1]
  let anova = @moonft.AnovaFSelector::new(k=1).fit(x_cls, y_cls)
  assert_eq(anova.selected(), [0])
  let chi2 = @moonft.Chi2Selector::new(bins=2, k=1).fit(x_cls, y_cls)
  assert_eq(chi2.selected(), [0])

  // DropHighPsiFeatures matches @moonstat/hyp.psi
  let r_rows : Array[Array[Double]] = []
  let c_rows : Array[Array[Double]] = []
  let r_col0 : Array[Double] = []
  let c_col0 : Array[Double] = []
  for i = 0; i < 40; i = i + 1 {
    let v = i.to_double()
    r_rows.push([v, v])
    c_rows.push([v + 0.1, v + 100.0])
    r_col0.push(v)
    c_col0.push(v + 0.1)
  }
  let dp = @moonft.DropHighPsiFeatures::new(threshold=0.25, bins=5).fit_compare(
    @ml_spec.matrix_from_rows(r_rows),
    @ml_spec.matrix_from_rows(c_rows),
  )
  let want_psi = @stat_hyp.psi(r_col0[:], c_col0[:], bins=5) catch {
    _ => abort("psi failed")
  }
  assert_close(dp.psi_values()[0], want_psi, 1.0e-12)
  assert_eq(dp.selected(), [0])

  // BorutaSelector confirms strong signal column over pure noise
  let bx : Array[Array[Double]] = []
  let by : Array[Double] = []
  for i = 0; i < 30; i = i + 1 {
    let t = i.to_double()
    let noise = ((i * 37 + 13) % 11).to_double()
    bx.push([2.0 * t + 0.5, noise])
    by.push(t)
  }
  let bor = @moonft.BorutaSelector::new(n_trials=25, alpha=0.05, seed=99UL).fit(
    @ml_spec.matrix_from_rows(bx),
    by,
  )
  assert_true(bor.selected().contains(0))

  // End-to-end FramePipeline wired into @moondata/pipe.DataLoader
  let df = @col.DataFrame::new([
    @col.Series::from_f64("hour", [0.0, 6.0, 12.0, 18.0]),
  ]) catch {
    _ => abort("df failed")
  }
  let fp = @moonft.FramePipeline::new([
    @moonft.frame_stage(@moonft.CyclicalFeatures::new([24.0], cols=["hour"])),
  ])
  let ds = @dataset.ArrayDataset::new([df]).as_dataset()
  let collate = @pipe.Collate::new(frames => {
    @pipe.FrameTransform::transform_frame(fp, frames[0])
  })
  let loader = @pipe.DataLoader::new(
    ds,
    @sample.SequentialSampler::new(1),
    collate,
  ) catch {
    _ => abort("loader failed")
  }
  let batch = loader.next_batch() catch { _ => abort("next_batch failed") }
  match batch {
    Some(bdf) => assert_eq(bdf.width(), 3)
    None => abort("expected a batch")
  }
}
