"""Model 2: Logistic Regression."""

from sklearn.linear_model import LogisticRegression
from common import RANDOM_STATE, evaluate_and_save

if __name__ == "__main__":
    evaluate_and_save(
        "model_2_logistic_regression",
        "Logistic Regression",
        lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    )
