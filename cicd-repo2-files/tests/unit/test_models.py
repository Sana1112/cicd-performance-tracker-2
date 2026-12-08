import pytest

from mlkit import data, models


@pytest.fixture(scope="module")
def small():
    X, y = data.make_dataset(n_samples=6000)
    return data.split(X, y)


def test_logistic_learns(small):
    X_train, X_test, y_train, y_test = small
    assert models.accuracy(models.train_logistic(X_train, y_train), X_test, y_test) > 0.7


def test_forest_learns(small):
    X_train, X_test, y_train, y_test = small
    assert models.accuracy(models.train_forest(X_train, y_train, trees=250), X_test, y_test) > 0.7


def test_boosting_learns(small):
    X_train, X_test, y_train, y_test = small
    model = models.train_boosting(X_train, y_train, estimators=150)
    assert models.accuracy(model, X_test, y_test) > 0.7


def test_accuracy_is_between_zero_and_one(small):
    X_train, X_test, y_train, y_test = small
    assert 0.0 <= models.accuracy(models.train_logistic(X_train, y_train), X_test, y_test) <= 1.0
