"""Data helpers based on scikit-learn."""
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def make_dataset(n_samples=2000, n_features=20, seed=0):
    return make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=min(10, n_features // 2), random_state=seed
    )


def split(X, y, test_size=0.25, seed=0):
    return train_test_split(X, y, test_size=test_size, random_state=seed)
