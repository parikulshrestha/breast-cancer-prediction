"""Fit the five candidate models on one shared training split."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .preprocess import RANDOM_STATE, make_preprocessing_pipeline, split_dataset


def build_model_candidates():
    """Return complete model pipelines, including scaling where needed."""
    return {
        "Logistic Regression": make_preprocessing_pipeline(
            LogisticRegression(max_iter=3000), scale_features=True
        ),
        "Decision Tree": make_preprocessing_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE), scale_features=False
        ),
        "Random Forest": make_preprocessing_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            scale_features=False,
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=make_preprocessing_pipeline(
                SVC(random_state=RANDOM_STATE), scale_features=True
            ),
            method="sigmoid",
            cv=5,
        ),
        "K-Nearest Neighbors": make_preprocessing_pipeline(
            KNeighborsClassifier(n_neighbors=5), scale_features=True
        ),
    }


def train_candidates():
    """Fit all candidates without using the held-out test rows."""
    X_train, X_test, y_train, y_test = split_dataset()
    fitted_models = {}
    for name, pipeline in build_model_candidates().items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
    return fitted_models, X_train, X_test, y_train, y_test


def main():
    models, X_train, X_test, y_train, y_test = train_candidates()
    print(f"Training rows: {len(X_train)}")
    print(f"Held-out rows reserved for Phase 5: {len(X_test)}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Models fitted: {', '.join(models)}")
    print("No test-set scores were calculated or saved in this phase.")


if __name__ == "__main__":
    main()
