///|
fn assert_near(got : Double, want : Double, tol : Double) -> Unit {
  if (got - want).abs() > tol {
    abort("expected \{want}, got \{got}")
  }
}

///|
test "specimen chain: mean impute, target encode, standard scale" {
  let nan = 0.0 / 0.0
  let x = @ml_spec.matrix_from_rows([
    [31.0, 84.0],
    [nan, nan],
    [44.0, 120.0],
    [29.0, 61.0],
    [nan, 98.0],
  ])
  let imputer = @ml_spec.Transformer::fit(@moonft.SimpleImputer::new(), x)
  let imputed = @ml_spec.Transformer::transform(imputer, x)
  let (_, _, rows) = @ml_spec.to_flat_2d(imputed)
  assert_near(rows[2], 104.0 / 3.0, 1.0e-12)
  assert_near(rows[3], 90.75, 1.0e-12)
  assert_near(rows[8], 104.0 / 3.0, 1.0e-12)

  let cities = ["berlin", "paris", "berlin", "lyon", "paris"]
  let churn = [0.0, 1.0, 0.0, 1.0, 0.0]
  let encoder = @moonft.TargetEncoder::new(smoothing=1.0).fit(cities, churn)
  let encoded = encoder.transform(cities)
  assert_near(encoded[0], 0.13333333333333333, 1.0e-12)
  assert_near(encoded[1], 0.4666666666666667, 1.0e-12)
  assert_near(encoded[3], 0.7, 1.0e-12)

  let scale_in = @ml_spec.matrix_from_rows([
    [rows[0], encoded[0], rows[1]],
    [rows[2], encoded[1], rows[3]],
    [rows[4], encoded[2], rows[5]],
    [rows[6], encoded[3], rows[7]],
    [rows[8], encoded[4], rows[9]],
  ])
  let scaler = @ml_spec.Transformer::fit(
    @moonft.StandardScaler::new(),
    scale_in,
  )
  let scaled = @ml_spec.to_flat_2d(
      @ml_spec.Transformer::transform(scaler, scale_in),
    ).2
  assert_near(scaled[0], -0.711828748719934, 1.0e-12)
  assert_near(scaled[1], -1.1279649075719307, 1.0e-12)
  assert_near(scaled[2], -0.35198765505823104, 1.0e-12)
}

///|
test "fitted pipeline keeps training statistics on unseen rows" {
  let train = @moonft.from_rows([[0.0], [10.0]])
  let pipe = @moonft.FeaturePipeline::new([
    @moonft.stage(@moonft.MinMaxScaler::new()),
  ])
  let fitted = @moonft.Transformer::fit(pipe, train)
  let out = @moonft.Transformer::transform(
    fitted,
    @moonft.from_rows([[5.0], [15.0]]),
  )
  let (n, m, rows) = @moonft.to_rows(out)
  assert_eq((n, m), (2, 1))
  assert_near(rows[0][0], 0.5, 1.0e-12)
  assert_near(rows[1][0], 1.5, 1.0e-12)

  let empty_pipe = @moonft.FeaturePipeline::new([])
  let identity = @moonft.Transformer::transform(
    @ml_spec.Transformer::fit(empty_pipe, train),
    train,
  )
  assert_eq(@moonft.to_rows(identity).2, [[0.0], [10.0]])
}

///|
test "dataframe frame transformer fills gaps and expands categories" {
  let df = @col.DataFrame::new([
    @col.Series::from_f64("age", [1.0, 0.0 / 0.0, 3.0]),
    @col.Series::from_str("city", ["berlin", "paris", "berlin"]),
  ]) catch {
    _ => abort("frame construction failed")
  }
  let imputer = @moonft.SimpleImputer::new(strategy=@impute.Mean)
  let filled = imputer.fill_df(df, ["age"]) catch {
    _ => abort("fill_df failed")
  }
  let age = filled.column("age") catch { _ => abort("missing age") }
  match age.get(1).as_f64() {
    Some(v) => assert_near(v, 2.0, 1.0e-12)
    None => abort("age cell is not numeric")
  }

  let onehot = @moonft.OneHotEncoder::new()
  let fitted = @moonft.FrameTransformer::fit_df(onehot, df, ["city"]) catch {
    _ => abort("fit_df failed")
  }
  let encoded = @moonft.FrameTransformer::transform_df(fitted, df) catch {
    _ => abort("transform_df failed")
  }
  assert_eq(encoded.width(), 4)
  let berlin = encoded.column("city_berlin") catch {
    _ => abort("missing city_berlin")
  }
  match berlin.get(1).as_f64() {
    Some(v) => assert_near(v, 0.0, 1.0e-12)
    None => abort("encoded cell is not numeric")
  }
}

///|
test "guards reject unfitted transforms and bad shapes" {
  let x = @moonft.from_rows([[1.0, 2.0]])
  let unfitted = @moonft.StandardScaler::new()
  let res : Result[Unit, @ml_spec.Refused] = try {
    let _ = @ml_spec.Transformer::transform(unfitted, x)
    Ok(())
  } catch {
    @ml_spec.NotFitted(_) => Err(@ml_spec.NotFitted("expected"))
    _ => Ok(())
  }
  assert_true(res is Err(_))

  let fitted = @ml_spec.Transformer::fit(@moonft.SimpleImputer::new(), x)
  let bad_shape : Result[Unit, @ml_spec.Refused] = try {
    let _ = @ml_spec.Transformer::transform(
      fitted,
      @moonft.from_rows([[1.0, 2.0, 3.0]]),
    )
    Ok(())
  } catch {
    @ml_spec.Shape(_) => Err(@ml_spec.Shape("expected"))
    _ => Ok(())
  }
  assert_true(bad_shape is Err(_))

  let bad_knn : Result[Unit, @ml_spec.Refused] = try {
    let _ = @moonft.KnnImputer::new(n_neighbors=0)
    Ok(())
  } catch {
    @ml_spec.Param(_) => Err(@ml_spec.Param("expected"))
    _ => Ok(())
  }
  assert_true(bad_knn is Err(_))
}
