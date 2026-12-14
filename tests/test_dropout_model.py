"""Tests for the data preparation, leakage rules and models behind the dropout predictor."""
import pytest
from sklearn.metrics import recall_score, roc_auc_score

from dropout_model import (
    EARLY_WARNING,
    FULL_MODEL,
    feature_groups,
    load_data,
    predict_dropout,
    risk_band,
    scenario_features,
    split,
    train_models,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def trained(data):
    X_train, X_test, y_train, y_test = split(data)
    return train_models(X_train, y_train), X_test, y_test


# Data preparation

def test_enrolled_students_are_dropped(data):
    # 4,424 records minus 794 students still enrolled, whose outcome is unknown
    assert len(data) == 3630


def test_target_is_binary_dropout_flag(data):
    assert set(data["Target"].unique()) == {0, 1}
    assert data["Target"].sum() == 1421  # dropouts; the other 2,209 graduated


def test_no_missing_values(data):
    assert not data.isna().any().any()


# Leakage: the early-warning model must only use information known after semester 1

def test_early_warning_uses_no_second_semester_data(data):
    features = scenario_features(data.drop(columns=["Target"]).columns)[EARLY_WARNING]
    assert not [c for c in features if "2nd sem" in c]


def test_early_warning_uses_no_macroeconomic_data(data):
    features = scenario_features(data.drop(columns=["Target"]).columns)[EARLY_WARNING]
    assert not {"Unemployment rate", "Inflation rate", "GDP"} & set(features)


def test_target_is_never_a_feature(data):
    for features in scenario_features(data.drop(columns=["Target"]).columns).values():
        assert "Target" not in features


def test_feature_groups_cover_every_column_once(data):
    columns = list(data.drop(columns=["Target"]).columns)
    groups = feature_groups(columns)
    combined = [c for group in groups.values() for c in group]
    assert sorted(combined) == sorted(columns)


# Split

def test_split_is_stratified_and_reproducible(data):
    _, X_test_a, y_train, y_test = split(data)
    _, X_test_b, _, _ = split(data)
    assert list(X_test_a.index) == list(X_test_b.index)
    assert len(y_test) == 726
    assert abs(y_train.mean() - y_test.mean()) < 0.01


# Model quality, matching the results reported in the README

def test_early_warning_auc(trained):
    models, X_test, y_test = trained
    assert roc_auc_score(y_test, predict_dropout(models[EARLY_WARNING], X_test)) == pytest.approx(0.948, abs=0.005)


def test_early_warning_catches_most_dropouts(trained):
    models, X_test, y_test = trained
    predicted = predict_dropout(models[EARLY_WARNING], X_test) >= 0.5
    assert recall_score(y_test, predicted) >= 0.88


def test_full_model_auc(trained):
    models, X_test, y_test = trained
    assert roc_auc_score(y_test, predict_dropout(models[FULL_MODEL], X_test)) == pytest.approx(0.973, abs=0.005)


def test_probabilities_are_valid(trained):
    models, X_test, _ = trained
    for entry in models.values():
        probabilities = predict_dropout(entry, X_test)
        assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_passing_more_courses_lowers_risk(trained):
    models, X_test, _ = trained
    student = X_test.iloc[[0]].copy()
    student["Curricular units 1st sem (enrolled)"] = 6
    student["Curricular units 1st sem (approved)"] = 0
    struggling = predict_dropout(models[EARLY_WARNING], student)[0]
    student["Curricular units 1st sem (approved)"] = 6
    passing = predict_dropout(models[EARLY_WARNING], student)[0]
    assert passing < struggling


# Risk bands shown in the app

@pytest.mark.parametrize("probability, band", [
    (0.0, "low"), (0.39, "low"), (0.4, "moderate"), (0.69, "moderate"), (0.7, "high"), (1.0, "high"),
])
def test_risk_bands(probability, band):
    assert risk_band(probability) == band
