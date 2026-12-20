"""Model 4: Random Forest."""

from sklearn.ensemble import RandomForestClassifier
from common import RANDOM_STATE, evaluate_and_save

if __name__ == "__main__":
    evaluate_and_save(
        "model_4_random_forest",
        "Random Forest",
        lambda: RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
    )
