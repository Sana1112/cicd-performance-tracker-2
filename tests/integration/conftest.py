import pytest

from mlkit import data


@pytest.fixture(scope="module")
def big():
    X, y = data.make_dataset(n_samples=8000, n_features=30, seed=1)
    return data.split(X, y)
