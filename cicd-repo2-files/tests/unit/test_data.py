from mlkit import data


def test_dataset_shape():
    X, y = data.make_dataset(n_samples=200, n_features=10)
    assert X.shape == (200, 10) and len(y) == 200


def test_dataset_is_reproducible():
    X1, _ = data.make_dataset(n_samples=50, seed=3)
    X2, _ = data.make_dataset(n_samples=50, seed=3)
    assert (X1 == X2).all()


def test_split_sizes():
    X, y = data.make_dataset(n_samples=200)
    X_train, X_test, _, _ = data.split(X, y, test_size=0.25)
    assert len(X_train) == 150 and len(X_test) == 50


def test_split_keeps_labels_aligned():
    X, y = data.make_dataset(n_samples=100)
    X_train, _, y_train, _ = data.split(X, y)
    assert len(X_train) == len(y_train)
