# Dataset notes

`breast_cancer.csv` is exported locally from `sklearn.datasets.load_breast_cancer`, the Wisconsin Breast Cancer Diagnostic dataset distributed by scikit-learn. The original dataset has 569 observations, 30 numeric input features, and two classes: benign and malignant. The CSV uses a readable `diagnosis` label and has no ID column.

The scikit-learn documentation identifies its copy as the UCI Machine Learning Repository's Breast Cancer Wisconsin (Diagnostic) dataset. Source: <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>. Dataset loader documentation: <https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html>.

The measurements are included for a machine-learning research project. They are not medical advice or a clinical diagnostic tool.

To recreate the CSV after dependencies are installed, run this command from the project root:

```powershell
python -m src.prepare_data
```
