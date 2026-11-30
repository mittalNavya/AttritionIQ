# Employee Attrition Prediction

A logistic regression model that predicts whether an employee is likely to leave a company, built on the **IBM HR Analytics Employee Attrition & Performance** dataset. The project covers the full pipeline: data cleaning, handling class imbalance with SMOTE, model training, evaluation, and interpretation of the key drivers behind attrition.

## Dataset

- **Source:** IBM HR Analytics Employee Attrition & Performance
- **File:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`
- **Size:** 1,470 employees, 35 original features
- **Target:** `Attrition` (Yes / No) — highly imbalanced at ~84% "No" vs ~16% "Yes"

## Project Workflow

1. **Load and Explore Data** — inspect shape, class distribution, and visualize attrition counts.
2. **Clean and Prepare Data** — drop non-predictive columns (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`), encode the target as binary, and one-hot encode categorical features.
3. **Train/Test Split** — 80/20 split, stratified on the target to preserve class ratio.
4. **Handle Class Imbalance** — apply SMOTE oversampling to the training set only, keeping the test set untouched for a realistic evaluation.
5. **Train Logistic Regression** — fit a logistic regression classifier on the balanced training data.
6. **Evaluate the Model** — confusion matrix, classification report, ROC curve, and ROC-AUC score.
7. **Interpret the Model** — rank feature coefficients to identify the top factors that increase or decrease attrition risk.

## Tech Stack

- Python 3.13
- `pandas`
- `matplotlib`
- `scikit-learn`
- `imbalanced-learn` (SMOTE)

## Installation

```bash
pip install pandas matplotlib scikit-learn imbalanced-learn
```

## Usage

Place `WA_Fn-UseC_-HR-Employee-Attrition.csv` in the project directory, then run:

```bash
python home.py
```

The script will print evaluation metrics to the console and display three plots: attrition class distribution, the ROC curve, and the top features driving attrition.

## Results

| Metric | Value |
|---|---|
| Shape after cleaning | 1,470 rows × 52 columns |
| ROC-AUC Score | 0.754 |
| Accuracy | 0.82 |
| Precision (Quit) | 0.44 |
| Recall (Quit) | 0.53 |
| F1-score (Quit) | 0.48 |

**Confusion Matrix**

| | Predicted: Stayed | Predicted: Quit |
|---|---|---|
| **Actual: Stayed** | 215 | 32 |
| **Actual: Quit** | 22 | 25 |

### Top factors that increase attrition risk
1. Performance Rating
2. Percent Salary Hike
3. OverTime = Yes
4. Years at Company
5. Number of Companies Worked

### Top factors that decrease attrition risk
1. OverTime = No
2. Stock Option Level
3. Environment Satisfaction
4. Marital Status = Married
5. Job Satisfaction

## Notes

- SMOTE is applied only to the training set to avoid data leakage and keep the test set representative of real-world class imbalance.
- `max_iter=1000` is used for the logistic regression solver; feature scaling could further improve convergence and performance.
- The model favors recall for the minority class over raw accuracy, since correctly identifying at-risk employees is the primary business goal.

## Future Improvements

- Scale numerical features (e.g., `StandardScaler`) to improve solver convergence.
- Experiment with alternative models (Random Forest, XGBoost) for comparison.
- Tune the classification threshold to balance precision/recall for the minority class.
- Add cross-validation for more robust performance estimates.

## License

This project is for educational purposes, using a publicly available IBM sample dataset.
