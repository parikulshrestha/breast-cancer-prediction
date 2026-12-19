"""Load the prepared dataset, check its schema, split it, and build safe pipelines."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "breast_cancer.csv"
TARGET_COLUMN = "diagnosis"
CLASS_NAMES = ("Benign", "Malignant")
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_dataset(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Read and validate the 30 numeric inputs and diagnosis label."""
    dataset = pd.read_csv(path)
    if TARGET_COLUMN not in dataset.columns:
        raise ValueError(f"Dataset must include a {TARGET_COLUMN!r} column.")

    features = dataset.drop(columns=[TARGET_COLUMN])
    target = dataset[TARGET_COLUMN]
    if features.shape[1] != 30:
        raise ValueError(f"Expected 30 input features; found {features.shape[1]}.")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All model input features must be numeric.")
    unknown_labels = set(target.dropna().unique()) - set(CLASS_NAMES)
    if unknown_labels:
        raise ValueError(f"Unexpected diagnosis labels: {sorted(unknown_labels)}")
    if target.isna().any():
        raise ValueError("Diagnosis labels cannot be missing.")
    if set(target.unique()) != set(CLASS_NAMES):
        raise ValueError("Dataset must contain both Benign and Malignant rows.")

    return features, target


def split_dataset(
    path: Path = DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Create one reproducible stratified split shared by all candidate models."""
    features, target = load_dataset(path)
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def make_preprocessing_pipeline(estimator, scale_features: bool) -> Pipeline:
    """Fit imputation/scaling only on training rows, then fit the classifier."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_features:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)
