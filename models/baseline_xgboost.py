"""
XGBoost baseline model — the recommended first ML model before
anything more complex (LSTM/transformer). Tabular + engineered
features tends to outperform sequence models here while being far
less prone to overfitting on limited financial data.

This is a stub for the training loop; wire in walk-forward CV via
backtest/engine.py rather than a single train/test split.
"""
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

FEATURE_COLUMNS = [
    "ret_1d", "ret_5d", "ret_21d", "ret_63d",
    "sma_20_50_cross", "rsi_14", "vol_21d",
    # add "sentiment_mean", "sentiment_volume" once sentiment is joined
]


def train_baseline(train_df: pd.DataFrame) -> XGBClassifier:
    """
    train_df must already contain FEATURE_COLUMNS and 'target_up'
    (see features/technical.py::add_target_labels).
    """
    X = train_df[FEATURE_COLUMNS].dropna()
    y = train_df.loc[X.index, "target_up"]

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,          # shallow trees — less overfitting on limited data
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
    )
    model.fit(X, y)
    return model


def evaluate(model: XGBClassifier, test_df: pd.DataFrame) -> None:
    X = test_df[FEATURE_COLUMNS].dropna()
    y = test_df.loc[X.index, "target_up"]
    preds = model.predict(X)
    print(classification_report(y, preds))
