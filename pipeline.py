
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import Lasso
from sklearn.ensemble import GradientBoostingRegressor


BASE = [
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "temp",
    "hum",
    "windspeed"
]

ENGINEERED = [
    "hr_sin",
    "hr_cos",
    "temp_hum",
    "rush_hour"
]

CAT = ["season", "weathersit"]
INPUTS = BASE + CAT

ALPHA = 0.10943342660062642

PARAMS = {
    "learning_rate": 0.11655589386532593,
    "max_depth": 6,
    "min_samples_leaf": 2,
    "n_estimators": 443,
    "subsample": 0.9329770563201687
}

def add_features(X):
    X = X.copy()
    X["weathersit"] = X["weathersit"].replace(4, 3)

    for column in ["hum", "windspeed"]:
        X[column] = X[column].replace(0, np.nan)

    X["hr_sin"] = np.sin(2 * np.pi * X["hr"] / 24)
    X["hr_cos"] = np.cos(2 * np.pi * X["hr"] / 24)

    X["temp_hum"] = X["temp"] * X["hum"]

    is_peak_hour = X["hr"].isin([7, 8, 17, 18])
    is_working_day = X["workingday"] == 1

    X["rush_hour"] = (
        is_peak_hour & is_working_day
    ).astype(int)

    return X


def make_pipeline(engineered=True, selection=True, tuned=True):
    numerical_features = BASE.copy()

    if engineered:
        numerical_features += ENGINEERED

    numerical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("standardize", StandardScaler())
    ])
    categorical_encoder = OneHotEncoder(
        handle_unknown="ignore"
    )
    preprocessing = ColumnTransformer([
        (
            "num",
            numerical_pipeline,
            numerical_features
        ),
        (
            "cat",
            categorical_encoder,
            CAT
        )
    ])
    
    if selection:
        feature_selector = SelectFromModel(
            Lasso(alpha=ALPHA)
        )
    else:
        feature_selector = "passthrough"

    if tuned:
        model = GradientBoostingRegressor(
            random_state=42,
            **PARAMS
        )
    else:
        model = GradientBoostingRegressor(
            random_state=42
        )

    pipeline = Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocessing", preprocessing),
        ("selector", feature_selector),
        ("model", model)
    ])

    return pipeline


def names(pipe):
    preprocessing = pipe.named_steps["preprocessing"]
    selector = pipe.named_steps["selector"]

    feature_names = preprocessing.get_feature_names_out()

    if not isinstance(selector, str):
        selected_mask = selector.get_support()
        feature_names = feature_names[selected_mask]

    clean_names = [
        name.split("__", 1)[1]
        for name in feature_names
    ]

    return clean_names
