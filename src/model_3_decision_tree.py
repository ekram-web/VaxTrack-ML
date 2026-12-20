"""Model 3: Decision Tree."""

from sklearn.tree import DecisionTreeClassifier
from common import RANDOM_STATE, evaluate_and_save

if __name__ == "__main__":
    evaluate_and_save(
        "model_3_decision_tree",
        "Decision Tree",
        lambda: DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE
        ),
    )
