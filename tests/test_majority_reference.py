"""Synthetic reference checks for the fixed majority-class evaluation."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, recall_score


def test_majority_reference_can_have_high_accuracy_and_zero_recall():
    X_train = np.arange(10).reshape(-1, 1)
    y_train = np.array([0] * 8 + [1] * 2)
    X_test = np.arange(10, 30).reshape(-1, 1)
    y_test = np.array([0] * 19 + [1])
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    predictions = baseline.predict(X_test)
    scores = baseline.predict_proba(X_test)[:, list(baseline.classes_).index(1)]
    assert np.isclose(baseline.score(X_test, y_test), 0.95)
    assert recall_score(y_test, predictions) == 0
    assert np.isclose(average_precision_score(y_test, scores), y_test.mean())


def test_reference_majority_is_learned_from_training_not_test():
    X_train = np.arange(5).reshape(-1, 1)
    y_train = np.array([1, 1, 1, 0, 0])
    X_test = np.arange(5, 10).reshape(-1, 1)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    np.testing.assert_array_equal(baseline.predict(X_test), np.ones(5))
    scores = baseline.predict_proba(X_test)[:, list(baseline.classes_).index(1)]
    np.testing.assert_array_equal(scores, np.ones(5))
