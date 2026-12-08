"""Model helpers based on scikit-learn."""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_logistic(X, y):
    return LogisticRegression(max_iter=500).fit(X, y)


def train_forest(X, y, trees=100, seed=0):
    return RandomForestClassifier(n_estimators=trees, random_state=seed, n_jobs=1).fit(X, y)


def train_boosting(X, y, estimators=100, seed=0):
    return GradientBoostingClassifier(n_estimators=estimators, random_state=seed).fit(X, y)


def accuracy(model, X, y):
    return float(accuracy_score(y, model.predict(X)))
