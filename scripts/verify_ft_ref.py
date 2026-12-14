"""Independent scikit-learn 1.8.0 + pandas 3.0.2 oracle for moonft."""

import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    MinMaxScaler,
    RobustScaler,
    PowerTransformer,
    KBinsDiscretizer,
    OneHotEncoder,
    PolynomialFeatures,
)
from sklearn.feature_selection import VarianceThreshold


def main() -> None:
    x_nan = np.array([[1.0, 2.0], [np.nan, 3.0], [7.0, 6.0]], dtype=np.float64)
    print("simple_mean=", SimpleImputer(strategy="mean").fit_transform(x_nan).reshape(-1).tolist())
    print("knn_unif=", KNNImputer(n_neighbors=2, weights="uniform").fit_transform(x_nan).reshape(-1).tolist())

    x_num = np.array([[1.0, 10.0], [2.0, 20.0], [4.0, 30.0], [8.0, 40.0]], dtype=np.float64)
    print("minmax=", MinMaxScaler().fit_transform(x_num).reshape(-1).tolist())
    print("robust=", RobustScaler().fit_transform(x_num).reshape(-1).tolist())
    pt = PowerTransformer(method="yeo-johnson")
    print("yj=", pt.fit_transform(x_num).reshape(-1).tolist())
    print("yj_lambdas=", pt.lambdas_.tolist())
    print(
        "kbins_unif=",
        KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform")
        .fit_transform(x_num)
        .reshape(-1)
        .tolist(),
    )
    print("poly2=", PolynomialFeatures(degree=2).fit_transform(x_num[:2]).reshape(-1).tolist())
    x_var = np.array([[0.0, 1.0, 2.0], [0.0, 2.0, 2.0], [0.0, 3.0, 2.0]], dtype=np.float64)
    print("var_thresh=", VarianceThreshold(threshold=0.0).fit_transform(x_var).reshape(-1).tolist())
    x_cat = np.array([[0.0], [1.0], [0.0], [2.0]], dtype=np.float64)
    print("onehot=", OneHotEncoder(sparse_output=False).fit_transform(x_cat).reshape(-1).tolist())


if __name__ == "__main__":
    main()
