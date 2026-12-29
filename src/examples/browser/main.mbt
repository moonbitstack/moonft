///|
#derive(FromJson)
priv struct SpecimenPayload {
  ages : Array[@json.Json]
  cities : Array[String]
  spends : Array[@json.Json]
  churn : Array[Double]
  imputer : String?
  scaler : String?
  selector : String?
}

///|
fn decode_opt(j : @json.Json) -> Double? {
  match j {
    @json.Number(x, ..) => Some(x)
    _ => None
  }
}

///|
fn decode_column(col : Array[@json.Json]) -> Array[Double?] {
  let out : Array[Double?] = []
  for j in col {
    out.push(decode_opt(j))
  }
  out
}

///|
fn nan_of(v : Double?) -> Double {
  match v {
    Some(x) => x
    None => 0.0 / 0.0
  }
}

///|
fn json_num_or_null(v : Double?) -> @json.Json {
  match v {
    Some(x) => @json.Json::number(x)
    None => @json.Json::null()
  }
}

///|
fn json_num(x : Double) -> @json.Json {
  @json.Json::number(x)
}

///|
fn json_str_arr(xs : Array[String]) -> @json.Json {
  let out : Array[@json.Json] = []
  for s in xs {
    out.push(@json.Json::string(s))
  }
  @json.Json::array(out)
}

///|
fn json_bool_arr(xs : Array[Bool]) -> @json.Json {
  let out : Array[@json.Json] = []
  for b in xs {
    out.push(@json.Json::boolean(b))
  }
  @json.Json::array(out)
}

///|
fn json_int_arr(xs : Array[Int32]) -> @json.Json {
  let out : Array[@json.Json] = []
  for x in xs {
    out.push(@json.Json::number(x.to_double()))
  }
  @json.Json::array(out)
}

///|
fn object_of(pairs : Array[(String, @json.Json)]) -> @json.Json {
  let m : Map[String, @json.Json] = Map([])
  for pair in pairs {
    m[pair.0] = pair.1
  }
  @json.Json::object(m)
}

///|
fn matrix_to_json(rows : Array[Array[Double]]) -> @json.Json {
  let out : Array[@json.Json] = []
  for row in rows {
    let cols : Array[@json.Json] = []
    for v in row {
      cols.push(json_num(v))
    }
    out.push(@json.Json::array(cols))
  }
  @json.Json::array(out)
}

///|
fn contains_col(xs : Array[Int32], target : Int32) -> Bool {
  for x in xs {
    if x == target {
      return true
    }
  }
  false
}

///|
fn render_specimen(
  data : SpecimenPayload,
  view : String,
) -> String raise @ml_spec.Refused {
  let ages = decode_column(data.ages)
  let spends = decode_column(data.spends)
  let n = ages.length()
  let imp_kind = data.imputer.unwrap_or("mean")
  let scl_kind = data.scaler.unwrap_or("standard")
  let sel_kind = data.selector.unwrap_or("corr")

  let raw_rows : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    raw_rows.push([nan_of(ages[i]), nan_of(spends[i])])
  }
  let raw_x = @moonft.from_rows(raw_rows)
  let mut note = ""
  let mut stage_label = "RAW"
  let mut headers : Array[String] = []
  let mut rows_json : Array[@json.Json] = []
  let mut dropped : Array[String] = []
  let highlights : Array[@json.Json] = []
  let mut out_cols = 0

  match view {
    "raw" => {
      headers = ["age", "city", "spend", "churn"]
      out_cols = 4
      let list : Array[@json.Json] = []
      let mut gaps = 0
      for i = 0; i < n; i = i + 1 {
        if ages[i] is None {
          gaps = gaps + 1
        }
        if spends[i] is None {
          gaps = gaps + 1
        }
        list.push(
          @json.Json::array([
            json_num_or_null(ages[i]),
            @json.Json::string(data.cities[i]),
            json_num_or_null(spends[i]),
            json_num(data.churn[i]),
          ]),
        )
        highlights.push(json_bool_arr([false, false, false, false]))
      }
      rows_json = list
      stage_label = "RAW"
      note = "Raw table · " +
        gaps.to_string() +
        " missing cells marked with hairline gaps"
    }
    _ => {
      // 01 impute
      let imp_rows = match imp_kind {
        "median" => {
          let f = @ml_spec.Transformer::fit(
            @imp.SimpleImputer::new(strategy=@imp.Median),
            raw_x,
          )
          let (_, _, r) = @moonft.to_rows(
            @ml_spec.Transformer::transform(f, raw_x),
          )
          r
        }
        "knn" => {
          let f = @ml_spec.Transformer::fit(
            @imp.KnnImputer::new(n_neighbors=2),
            raw_x,
          )
          let (_, _, r) = @moonft.to_rows(
            @ml_spec.Transformer::transform(f, raw_x),
          )
          r
        }
        _ => {
          let f = @ml_spec.Transformer::fit(
            @imp.SimpleImputer::new(strategy=@imp.Mean),
            raw_x,
          )
          let (_, _, r) = @moonft.to_rows(
            @ml_spec.Transformer::transform(f, raw_x),
          )
          r
        }
      }

      // 02 encode
      let te = @enc.TargetEncoder::new(smoothing=1.0).fit(
        data.cities,
        data.churn,
      )
      let city_enc = te.transform(data.cities)

      // 03 scale
      let scale_rows : Array[Array[Double]] = []
      for i = 0; i < n; i = i + 1 {
        scale_rows.push([imp_rows[i][0], city_enc[i], imp_rows[i][1]])
      }
      let scale_x = @moonft.from_rows(scale_rows)
      let scaled_x = match scl_kind {
        "minmax" => {
          let f = @ml_spec.Transformer::fit(@scl.MinMaxScaler::new(), scale_x)
          @ml_spec.Transformer::transform(f, scale_x)
        }
        _ => {
          let f = @ml_spec.Transformer::fit(@scl.StandardScaler::new(), scale_x)
          @ml_spec.Transformer::transform(f, scale_x)
        }
      }
      let (_, _, scaled_rows) = @moonft.to_rows(scaled_x)

      // 04 synthesize: degree-2 polynomial expansion over the 3 scaled features
      let poly_fit = @ml_spec.Transformer::fit(
        @syn.PolynomialFeatures::new(degree=2, include_bias=false),
        scaled_x,
      )
      let poly_x = @ml_spec.Transformer::transform(poly_fit, scaled_x)
      let (_, poly_cols, poly_rows) = @moonft.to_rows(poly_x)
      let synth_names = [
        "age", "city", "spend", "age²", "age·city", "age·spend", "city²", "city·spend",
        "spend²",
      ]

      if view == "impute" {
        headers = ["age", "city", "spend", "churn"]
        out_cols = 4
        let list : Array[@json.Json] = []
        for i = 0; i < n; i = i + 1 {
          list.push(
            @json.Json::array([
              json_num(imp_rows[i][0]),
              @json.Json::string(data.cities[i]),
              json_num(imp_rows[i][1]),
              json_num(data.churn[i]),
            ]),
          )
          highlights.push(
            json_bool_arr([ages[i] is None, false, spends[i] is None, false]),
          )
        }
        rows_json = list
        stage_label = "01 IMPUTE"
        note = match imp_kind {
          "median" => "SimpleImputer(Median) filled missing age and spend"
          "knn" => "KnnImputer(k = 2) filled missing cells from nearest rows"
          _ => "SimpleImputer(Mean) filled missing age and spend"
        }
      } else if view == "encode" {
        headers = ["age", "city", "spend", "churn"]
        out_cols = 4
        let list : Array[@json.Json] = []
        for i = 0; i < n; i = i + 1 {
          list.push(
            @json.Json::array([
              json_num(imp_rows[i][0]),
              json_num(city_enc[i]),
              json_num(imp_rows[i][1]),
              json_num(data.churn[i]),
            ]),
          )
          highlights.push(json_bool_arr([false, true, false, false]))
        }
        rows_json = list
        stage_label = "02 ENCODE"
        note = "TargetEncoder(smoothing = 1.0) mapped city categories to numeric rates"
      } else if view == "scale" {
        headers = ["age", "city", "spend", "churn"]
        out_cols = 4
        let list : Array[@json.Json] = []
        for i = 0; i < n; i = i + 1 {
          list.push(
            @json.Json::array([
              json_num(scaled_rows[i][0]),
              json_num(scaled_rows[i][1]),
              json_num(scaled_rows[i][2]),
              json_num(data.churn[i]),
            ]),
          )
          highlights.push(json_bool_arr([true, true, true, false]))
        }
        rows_json = list
        stage_label = "03 SCALE"
        note = match scl_kind {
          "minmax" => "MinMaxScaler normalized age, city and spend into [0, 1]"
          _ => "StandardScaler centered age, city and spend to unit variance"
        }
      } else if view == "synth" {
        headers = synth_names
        out_cols = poly_cols.to_int()
        let list : Array[@json.Json] = []
        for i = 0; i < n; i = i + 1 {
          let cols : Array[@json.Json] = []
          let hls : Array[Bool] = []
          for j = 0; j < out_cols; j = j + 1 {
            cols.push(json_num(poly_rows[i][j]))
            hls.push(j >= 3)
          }
          list.push(@json.Json::array(cols))
          highlights.push(json_bool_arr(hls))
        }
        rows_json = list
        stage_label = "04 SYNTHESIZE"
        note = "PolynomialFeatures(degree = 2) expanded 3 columns into " +
          out_cols.to_string() +
          " features"
      } else if view == "select" {
        let kept_idx : Array[Int32] = match sel_kind {
          "var" => {
            let sel = @ml_spec.Transformer::fit(
              @sel.VarianceThreshold::new(threshold=0.25),
              poly_x,
            )
            sel.keep
          }
          _ => {
            let sel = @ml_spec.Transformer::fit(
              @sel.CorrelationFilter::new(threshold=0.85),
              poly_x,
            )
            sel.keep
          }
        }
        let sel_headers : Array[String] = []
        let dropped_names : Array[String] = []
        for j = 0; j < synth_names.length(); j = j + 1 {
          if contains_col(kept_idx, j.to_int()) {
            sel_headers.push(synth_names[j])
          } else {
            dropped_names.push(synth_names[j])
          }
        }
        let sel_rows : Array[Array[Double]] = []
        for i = 0; i < n; i = i + 1 {
          let r : Array[Double] = []
          let hls : Array[Bool] = []
          for idx in kept_idx {
            let ji = idx.to_int()
            r.push(poly_rows[i][ji])
            hls.push(ji >= 3)
          }
          sel_rows.push(r)
          highlights.push(json_bool_arr(hls))
        }
        headers = sel_headers
        dropped = dropped_names
        out_cols = sel_headers.length()
        rows_json = match matrix_to_json(sel_rows) {
          @json.Array(a) => a
          _ => []
        }
        stage_label = "05 SELECT"
        note = match sel_kind {
          "var" =>
            "VarianceThreshold(0.25) kept " +
            out_cols.to_string() +
            " of " +
            poly_cols.to_string() +
            " columns"
          _ =>
            "CorrelationFilter(0.85) kept " +
            out_cols.to_string() +
            " of " +
            poly_cols.to_string() +
            " columns"
        }
      } else {
        raise @ml_spec.Param("unknown specimen view")
      }
    }
  }

  let kept_counts = json_int_arr([n.to_int(), out_cols.to_int()])
  object_of([
    ("stage", @json.Json::string(stage_label)),
    ("headers", json_str_arr(headers)),
    ("rows", @json.Json::array(rows_json)),
    ("highlights", @json.Json::array(highlights)),
    ("dropped", json_str_arr(dropped)),
    ("shape", kept_counts),
    ("note", @json.Json::string(note)),
  ]).stringify()
}

///|
/// Run one view ("raw", "impute", "encode", "scale", "synth" or "select") of
/// the sample table through the MoonBit feature pipeline and return JSON.
#export_name("moonft_specimen")
pub fn moonft_specimen(payload : String, view : String) -> String {
  let result : Result[String, String] = try {
    let data : SpecimenPayload = @json.from_json(@json.parse(payload))
    Ok(render_specimen(data, view))
  } catch {
    e => Err(e.to_string())
  }
  match result {
    Ok(s) => s
    Err(msg) => object_of([("error", @json.Json::string(msg))]).stringify()
  }
}
