import random

import pytest
from sklearn.model_selection import GridSearchCV, cross_val_score

from mlkit import models, plots


def test_large_forest(big):
    X_train, X_test, y_train, y_test = big
    model = models.train_forest(X_train, y_train, trees=300)
    assert models.accuracy(model, X_test, y_test) > 0.8


def test_large_boosting(big):
    X_train, X_test, y_train, y_test = big
    model = models.train_boosting(X_train, y_train, estimators=200)
    assert models.accuracy(model, X_test, y_test) > 0.8


def test_cross_validation(big):
    X_train, _, y_train, _ = big
    scores = cross_val_score(models.train_forest(X_train, y_train, trees=10), X_train, y_train, cv=5)
    assert scores.mean() > 0.75


def test_grid_search(big):
    X_train, _, y_train, _ = big
    search = GridSearchCV(
        models.train_forest(X_train[:1500], y_train[:1500], trees=10),
        {"n_estimators": [20, 60], "max_depth": [5, None]},
        cv=3,
    )
    search.fit(X_train[:1500], y_train[:1500])
    assert search.best_score_ > 0.7


def test_models_reach_similar_accuracy(big):
    X_train, X_test, y_train, y_test = big
    forest = models.accuracy(models.train_forest(X_train, y_train, trees=100), X_test, y_test)
    boosting = models.accuracy(models.train_boosting(X_train, y_train, 100), X_test, y_test)
    assert abs(forest - boosting) < 0.15


def test_pipeline_with_plots(big, tmp_path):
    X_train, X_test, y_train, y_test = big
    model = models.train_forest(X_train, y_train, trees=100)
    plots.confusion_figure(y_test, model.predict(X_test), tmp_path / "confusion.png")
    assert (tmp_path / "confusion.png").exists()


def test_logistic_baseline(big):
    X_train, X_test, y_train, y_test = big
    assert models.accuracy(models.train_logistic(X_train, y_train), X_test, y_test) > 0.7


def test_simulated_random_failure():
    """Fails in about 10% of all runs. Same probability in every pipeline variant."""
    if random.random() < 0.10:
        pytest.fail("Simulated random failure (10% probability)")
