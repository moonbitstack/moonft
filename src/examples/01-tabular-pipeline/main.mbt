///|
fn main {
  try {
    let nan = 0.0 / 0.0
    let x = @ml_spec.matrix_from_rows([
      [1.0, 10.0],
      [2.0, nan],
      [3.0, 30.0],
      [4.0, 40.0],
    ])
    let y = [2.0, 4.0, 6.0, 8.0]
    let pipe = @moonft.FeaturePipeline::new([
      @moonft.stage(@moonft.SimpleImputer::new()),
      @moonft.stage(@moonft.StandardScaler::new()),
    ])
    let ml_pipe = @ml_spec.Pipeline::new(pipe, @linear.Ridge::new(alpha=0.1))
    let fitted = ml_pipe.fit(x, y)
    let preds = fitted.predict(x)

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
    let tables : Map[String, @col.DataFrame] = Map([
      ("users", users),
      ("txns", txns),
    ])
    let edge = @dataset.RelationEdge::new("users", "user_id", "txns", "uid")
    let rel = @dataset.RelationalDataset::new(tables, [edge]) catch {
      _ => abort("rel failed")
    }
    let dfs_res = @moonft.DeepFeatureSynthesis::new(max_depth=1).run(
      rel,
      target_table="users",
    )
    println(
      "01-tabular-pipeline OK: preds[0]=\{preds[0]}, dfs_cols=\{dfs_res.frame().width()}",
    )
  } catch {
    _ => abort("example failed")
  }
}
