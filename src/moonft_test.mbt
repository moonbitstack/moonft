///|
fn assert_arr_close(
  got : Array[Double],
  want : Array[Double],
  tol : Double,
) -> Unit {
  if got.length() != want.length() {
    abort("length mismatch: \{got.length()} != \{want.length()}")
  }
  for i = 0; i < got.length(); i = i + 1 {
    let diff = (got[i] - want[i]).abs()
    if diff > tol {
      abort("idx \{i}: expected \{want[i]}, got \{got[i]} (diff=\{diff})")
    }
  }
}

///|
test "differential parity vs sklearn 1.8.0: impute, scale, encode, synth, select" {
  let nan = 0.0 / 0.0
  let x_nan = @ml_spec.matrix_from_rows([[1.0, 2.0], [nan, 3.0], [7.0, 6.0]])
  let si = @ml_spec.Transformer::fit(@moonft.SimpleImputer::new(), x_nan)
  let si_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(si, x_nan)).2
  assert_arr_close(si_out, [1.0, 2.0, 4.0, 3.0, 7.0, 6.0], 1.0e-9)

  let ki = @ml_spec.Transformer::fit(
    @moonft.KnnImputer::new(n_neighbors=2),
    x_nan,
  )
  let ki_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(ki, x_nan)).2
  assert_arr_close(ki_out, [1.0, 2.0, 4.0, 3.0, 7.0, 6.0], 1.0e-9)

  let x_num = @ml_spec.matrix_from_rows([
    [1.0, 10.0],
    [2.0, 20.0],
    [4.0, 30.0],
    [8.0, 40.0],
  ])
  let mm = @ml_spec.Transformer::fit(@moonft.MinMaxScaler::new(), x_num)
  assert_arr_close(
    @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(mm, x_num)).2,
    [
      0.0, 0.0, 0.14285714285714285, 0.3333333333333333, 0.42857142857142855, 0.6666666666666667,
      1.0, 1.0,
    ],
    1.0e-9,
  )

  let rb = @ml_spec.Transformer::fit(@moonft.RobustScaler::new(), x_num)
  assert_arr_close(
    @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(rb, x_num)).2,
    [
      -0.6153846153846154, -1.0, -0.3076923076923077, -0.3333333333333333, 0.3076923076923077,
      0.3333333333333333, 1.5384615384615385, 1.0,
    ],
    1.0e-9,
  )

  let pt = @ml_spec.Transformer::fit(@moonft.PowerTransformer::new(), x_num)
  assert_arr_close(
    pt.lambdas(),
    [-0.24548903388185142, 0.6623276165221835],
    1.0e-5,
  )
  assert_arr_close(
    @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(pt, x_num)).2,
    [
      -1.3089841023797437, -1.4053860707479966, -0.48891575631607864, -0.37301050173840683,
      0.43456859251699237, 0.4990662744672674, 1.3633312661788308, 1.279330298019136,
    ],
    1.0e-5,
  )

  let kb = @ml_spec.Transformer::fit(
    @moonft.KBinsDiscretizer::new(n_bins=3, strategy=@scale.Uniform),
    x_num,
  )
  assert_arr_close(
    @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(kb, x_num)).2,
    [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    1.0e-9,
  )

  let x_poly_in = @ml_spec.matrix_from_rows([[1.0, 10.0], [2.0, 20.0]])
  let pf = @ml_spec.Transformer::fit(
    @moonft.PolynomialFeatures::new(degree=2),
    x_poly_in,
  )
  assert_arr_close(
    @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(pf, x_poly_in)).2,
    [1.0, 1.0, 10.0, 1.0, 10.0, 100.0, 1.0, 2.0, 20.0, 4.0, 40.0, 400.0],
    1.0e-9,
  )

  let x_var = @ml_spec.matrix_from_rows([
    [0.0, 1.0, 2.0],
    [0.0, 2.0, 2.0],
    [0.0, 3.0, 2.0],
  ])
  let vt = @ml_spec.Transformer::fit(@moonft.VarianceThreshold::new(), x_var)
  assert_arr_close(
    @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(vt, x_var)).2,
    [1.0, 2.0, 3.0],
    1.0e-9,
  )

  let x_cat = @ml_spec.matrix_from_rows([[0.0], [1.0], [0.0], [2.0]])
  let ohe = @ml_spec.Transformer::fit(@moonft.OneHotEncoder::new(), x_cat)
  assert_arr_close(
    @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(ohe, x_cat)).2,
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    1.0e-9,
  )
}

///|
test "encoders, iterative imputer, dfs and selectors" {
  // Target, WOE, CatBoost, Hashing
  let te = @moonft.TargetEncoder::new(smoothing=1.0).fit(["a", "a", "b"], [
    1.0, 0.0, 1.0,
  ])
  let te_out = te.transform(["a", "b", "c"])
  assert_eq(te_out.length(), 3)

  let woe = @moonft.WoeEncoder::new().fit(["a", "a", "b", "b"], [1, 0, 1, 1])
  assert_true(woe.information_value() >= 0.0)

  let cb = @moonft.CatBoostEncoder::new().fit_transform_ordered(
    ["x", "x", "y"],
    [1.0, 0.0, 1.0],
  )
  assert_eq(cb.length(), 3)

  let he = @moonft.HashingEncoder::new(n_components=4)
  assert_eq(he.transform_strings(["alpha"]).length(), 1)

  // IterativeImputer
  let nan = 0.0 / 0.0
  let x_it = @ml_spec.matrix_from_rows([
    [1.0, 2.0],
    [2.0, 4.0],
    [3.0, nan],
    [4.0, 8.0],
  ])
  let it = @ml_spec.Transformer::fit(@moonft.IterativeImputer::new(), x_it)
  let it_out = @ml_spec.to_flat_2d(@ml_spec.Transformer::transform(it, x_it)).2
  assert_true((it_out[5] - 6.0).abs() < 0.2)

  // Deep Feature Synthesis
  let users = @col.DataFrame::new([@col.Series::from_i64("user_id", [1L, 2L])]) catch {
    _ => abort("users frame failed")
  }
  let txns = @col.DataFrame::new([
    @col.Series::from_i64("txn_id", [10L, 11L, 12L]),
    @col.Series::from_i64("uid", [1L, 1L, 2L]),
    @col.Series::from_f64("amount", [20.0, 40.0, 15.0]),
  ]) catch {
    _ => abort("txns frame failed")
  }
  let es = @moonft.EntitySet::new()
  es.add_entity(name="users", index_col="user_id", df=users)
  es.add_entity(name="txns", index_col="txn_id", df=txns)
  es.add_relationship(
    parent="users",
    parent_col="user_id",
    child="txns",
    child_col="uid",
  )
  let dfs_df = es.dfs(target_entity="users")
  assert_eq(dfs_df.height(), 2)
  assert_true(dfs_df.width() >= 4)

  // Selectors
  let xs = @ml_spec.matrix_from_rows([
    [1.0, 0.0, 10.0],
    [2.0, 0.0, 20.0],
    [3.0, 0.0, 30.0],
    [4.0, 0.0, 40.0],
  ])
  let ys = [2.0, 4.0, 6.0, 8.0]
  let mi = @moonft.MutualInfoSelector::new(k=2).fit(xs, ys)
  assert_eq(mi.selected().length(), 2)
  let l1 = @moonft.L1Selector::new(alpha=0.05).fit(xs, ys)
  assert_true(l1.selected().length() >= 1)
  let rfe = @moonft.RfeSelector::new(n_features_to_select=1).fit(xs, ys)
  assert_eq(rfe.selected().length(), 1)
}
