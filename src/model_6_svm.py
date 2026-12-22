"""Model 6: Support Vector Machine (RBF)."""

from sklearn.svm import SVC
from common import RANDOM_STATE, evaluate_and_save

if __name__ == "__main__":
    evaluate_and_save(
        "model_6_svm",
        "SVM (RBF)",
        lambda: SVC(
            kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=RANDOM_STATE
        ),
    )
