import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_baselines(x_train, y_train, x_test):
    if len(np.unique(y_train)) < 2:
        raise ValueError("The training split needs correct and incorrect answers.")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(x_train, y_train)
    majority = float(np.mean(y_train) >= .5)
    predictions = {
        "majority_class": np.full(len(x_test), majority),
        "historical_accuracy": x_test[:, 0],
        "logistic_regression": model.predict_proba(x_test)[:, 1],
    }
    return model, predictions