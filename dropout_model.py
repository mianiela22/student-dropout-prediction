"""Data loading, feature groups and model training for the dropout predictor.

Kept separate from app.py so the logic can be tested without Streamlit.
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "data.csv"
MACRO_COLUMNS = ["Unemployment rate", "Inflation rate", "GDP"]
EARLY_WARNING = "Early Warning (Semester 1)"
FULL_MODEL = "Full Model (All Semesters)"


def load_data(path=DATA_PATH):
    """Load the UCI data, drop students still enrolled, and make Target 1 = dropout, 0 = graduate."""
    df = pd.read_csv(path, sep=";")
    df = df[df["Target"] != "Enrolled"].copy()
    df["Target"] = (df["Target"] == "Dropout").astype(int)
    return df


def feature_groups(columns):
    """Split the feature columns by when the information becomes available."""
    columns = list(columns)
    sem1 = [c for c in columns if "1st sem" in c]
    sem2 = [c for c in columns if "2nd sem" in c]
    macro = [c for c in columns if c in MACRO_COLUMNS]
    enrollment = [c for c in columns if c not in sem1 + sem2 + macro]
    return {"enrollment": enrollment, "sem1": sem1, "sem2": sem2, "macro": macro}


def scenario_features(columns):
    """Features each model may use. The early-warning model only sees what is known after semester 1."""
    groups = feature_groups(columns)
    return {
        EARLY_WARNING: groups["enrollment"] + groups["sem1"],
        FULL_MODEL: list(columns),
    }


def split(df, test_size=0.2, random_state=42):
    X = df.drop(columns=["Target"])
    y = df["Target"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_models(X_train, y_train):
    """Fit a scaled, class-balanced logistic regression for each scenario."""
    models = {}
    for name, cols in scenario_features(X_train.columns).items():
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train[cols])
        model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        model.fit(X_scaled, y_train)
        models[name] = {"model": model, "scaler": scaler, "features": cols, "X_train_scaled": X_scaled}
    return models


def predict_dropout(entry, rows):
    """Dropout probability for each row of a DataFrame, using one trained scenario."""
    scaled = entry["scaler"].transform(rows[entry["features"]])
    return entry["model"].predict_proba(scaled)[:, 1]


def risk_band(probability):
    """The app's three risk levels."""
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "moderate"
    return "low"
