"""Model 5: Gradient Boosting."""

from sklearn.ensemble import GradientBoostingClassifier
from common import RANDOM_STATE, evaluate_and_save

if __name__ == "__main__":
    evaluate_and_save(
        "model_5_gradient_boosting",
        "Gradient Boosting",
        lambda: GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE
        ),
    )
