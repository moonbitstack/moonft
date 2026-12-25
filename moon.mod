name = "moonbitstack/moonft"

version = "0.3.1"

readme = "README.md"

repository = "https://github.com/moonbitstack/moonft"

license = "Apache-2.0"

keywords = [
  "feature-engineering",
  "feature-engine",
  "featuretools",
  "category-encoders",
  "optbinning",
  "tsfresh",
  "imputation",
  "encoding",
  "scorecard",
  "woe",
  "mrmr",
  "boruta",
  "deep-feature-synthesis",
  "tabular",
  "tfidf",
]

description = "Relational, risk scorecard (OptBin/PDO), temporal spectral, and supervised tabular feature engineering: MICE, OOF/Ordered/WOE encoding, DFS with cutoff_time, tsfresh, mRMR, Boruta, NullImp, and pure AOT emit."

import {
  "moonbitstack/moondata@0.3.3",
  "moonbitstack/moongraph@0.4.1",
  "moonbitstack/moonml@0.3.1",
  "moonbitstack/moonrand@0.3.1",
  "moonbitstack/moonstat@0.2.3",
  "moonbitstack/moonvec@0.2.6",
}

source = "src"
