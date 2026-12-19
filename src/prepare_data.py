"""Export and inspect scikit-learn's Wisconsin Breast Cancer dataset."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "breast_cancer.csv"


def prepare_dataset() -> pd.DataFrame:
    """Save the 569-row dataset with readable class labels and report its shape."""
    source = load_breast_cancer(as_frame=True)
    dataset = source.data.copy()
    target_labels = dict(enumerate(source.target_names))
    dataset["diagnosis"] = source.target.map(target_labels).str.title()

    if len(dataset) != 569 or dataset.shape[1] != 31:
        raise ValueError(
            f"Expected 569 rows and 31 CSV columns (30 features + diagnosis); "
            f"got {dataset.shape[0]} rows and {dataset.shape[1]} columns."
        )

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(DATA_PATH, index=False)

    print(f"Saved: {DATA_PATH}")
    print(f"Rows: {len(dataset)}")
    print(f"Input features: {dataset.shape[1] - 1}")
    print(f"Missing cells: {int(dataset.isna().sum().sum())}")
    print(f"Duplicate rows: {int(dataset.duplicated().sum())}")
    print("Class counts:")
    print(dataset["diagnosis"].value_counts().reindex(["Benign", "Malignant"], fill_value=0).to_string())
    return dataset


if __name__ == "__main__":
    prepare_dataset()
