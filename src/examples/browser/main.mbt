///|
#derive(FromJson)
priv struct SpecimenPayload {
  ages : Array[@json.Json]
  cities : Array[String]
  spends : Array[@json.Json]
  churn : Array[Double]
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
fn object_of(pairs : Array[(String, @json.Json)]) -> @json.Json {
  let m : Map[String, @json.Json] = Map([])
  for pair in pairs {
    m[pair.0] = pair.1
  }
  @json.Json::object(m)
}

///|
fn render_specimen(
  data : SpecimenPayload,
  view : String,
) -> String raise @ml_spec.Refused {
  let ages = decode_column(data.ages)
  let spends = decode_column(data.spends)
  let n = ages.length()
  let raw_rows : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    raw_rows.push([nan_of(ages[i]), nan_of(spends[i])])
  }
  let raw_x = @moonft.from_rows(raw_rows)
  let rows_json : Array[@json.Json] = []
  let mut note = ""
  match view {
    "raw" => {
      for i = 0; i < n; i = i + 1 {
        rows_json.push(
          @json.Json::array([
            json_num_or_null(ages[i]),
            @json.Json::string(data.cities[i]),
            json_num_or_null(spends[i]),
            json_num(data.churn[i]),
          ]),
        )
      }
      note = "Two missing cells · hairlines mark gaps"
    }
    _ => {
      // 01 impute: column means through SimpleImputer
      let imputer = @ml_spec.Transformer::fit(@imp.SimpleImputer::new(), raw_x)
      let imputed_x = @ml_spec.Transformer::transform(imputer, raw_x)
      let (_, _, imp_rows) = @moonft.to_rows(imputed_x)
      // 02 encode: smoothed target encoding for the city column
      let te = @enc.TargetEncoder::new(smoothing=1.0).fit(
        data.cities,
        data.churn,
      )
      let city_enc = te.transform(data.cities)
      // 03 scale: standardise imputed numeric columns plus encoded city
      let scale_rows : Array[Array[Double]] = []
      for i = 0; i < n; i = i + 1 {
        scale_rows.push([imp_rows[i][0], city_enc[i], imp_rows[i][1]])
      }
      let scale_x = @moonft.from_rows(scale_rows)
      let scaler = @ml_spec.Transformer::fit(
        @scl.StandardScaler::new(),
        scale_x,
      )
      let scaled_x = @ml_spec.Transformer::transform(scaler, scale_x)
      let (_, _, scaled_rows) = @moonft.to_rows(scaled_x)
      if view == "impute" {
        for i = 0; i < n; i = i + 1 {
          rows_json.push(
            @json.Json::array([
              json_num(imp_rows[i][0]),
              @json.Json::string(data.cities[i]),
              json_num(imp_rows[i][1]),
              json_num(data.churn[i]),
            ]),
          )
        }
        note = "Impute · SimpleImputer(Mean) fills age and spend"
      } else if view == "encode" {
        for i = 0; i < n; i = i + 1 {
          rows_json.push(
            @json.Json::array([
              json_num(imp_rows[i][0]),
              json_num(city_enc[i]),
              json_num(imp_rows[i][1]),
              json_num(data.churn[i]),
            ]),
          )
        }
        note = "Encode · TargetEncoder(smoothing = 1.0) maps city"
      } else if view == "scale" {
        for i = 0; i < n; i = i + 1 {
          rows_json.push(
            @json.Json::array([
              json_num(scaled_rows[i][0]),
              json_num(scaled_rows[i][1]),
              json_num(scaled_rows[i][2]),
              json_num(data.churn[i]),
            ]),
          )
        }
        note = "Scale · StandardScaler over imputed and encoded columns"
      } else {
        raise @ml_spec.Param("unknown specimen view")
      }
    }
  }
  object_of([
    ("rows", @json.Json::array(rows_json)),
    ("note", @json.Json::string(note)),
  ]).stringify()
}

///|
/// Run one view ("raw", "impute", "encode" or "scale") of the sample table
/// through the MoonBit feature pipeline and return a JSON payload.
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
    Err(msg) => {
      let escaped = msg
      object_of([("error", @json.Json::string(escaped))]).stringify()
    }
  }
}
