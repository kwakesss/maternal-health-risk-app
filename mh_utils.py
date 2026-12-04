"""Shared helpers for the Maternal Health Risk project (used by the notebook AND the Streamlit app).

Keeping these in a separate module means the saved model pipeline can be re-loaded by the app.
"""
import numpy as np
import pandas as pd

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
CLASSES = ["low risk", "mid risk", "high risk"]   # ordinal order: 0 < 1 < 2
HIGH = 2                                           # index of the "high risk" class


def flag_impossible_values(X):
    """Cleaning step: a resting heart rate below 40 bpm is not physiologically plausible for
    a conscious pregnant woman (the dataset contains HeartRate = 7, a data-entry error).
    Such values are turned into NaN so the imputer can replace them with the training median."""
    X = pd.DataFrame(X, columns=FEATURES).copy()
    X.loc[X["HeartRate"] < 40, "HeartRate"] = np.nan
    return X
