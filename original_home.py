# ------------------------------------------------------------
# Employee Attrition Prediction - Logistic Regression
# Dataset: IBM HR Analytics Employee Attrition & Performance
# ------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, roc_auc_score
)
from imblearn.over_sampling import SMOTE

# -----------------------------
# Step 1: Load and Explore Data
# -----------------------------
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
print("Dataset shape:", df.shape)
print("\nAttrition distribution (%):\n", df['Attrition'].value_counts(normalize=True) * 100)

df['Attrition'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
plt.title("Employee Attrition Count")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.show()

# -----------------------------
# Step 2: Clean and Prepare Data
# -----------------------------
# Drop columns that are constant or just an ID - no predictive value
df = df.drop(columns=['EmployeeCount', 'StandardHours', 'Over18', 'EmployeeNumber'])

# Encode target: Yes -> 1, No -> 0
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

# One-hot encode remaining text columns (drop_first=False keeps every
# category as its own labeled column - easier to interpret later)
categorical_cols = df.select_dtypes(include='object').columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

print("\nShape after cleaning:", df.shape)

# -----------------------------
# Step 3: Train/Test Split
# -----------------------------
X = df.drop(columns=['Attrition'])
y = df['Attrition']

# stratify=y keeps the same Yes/No ratio in both train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Step 4: Handle Class Imbalance (SMOTE)
# -----------------------------
# Only applied to training data - test set stays untouched so it reflects
# the real-world imbalance for honest evaluation
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
print("\nTraining class balance after SMOTE:\n", y_train_balanced.value_counts())

# -----------------------------
# Step 5: Train Logistic Regression
# -----------------------------
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_balanced, y_train_balanced)
y_pred = model.predict(X_test)

# -----------------------------
# Step 6: Evaluate the Model
# -----------------------------
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=['Stayed', 'Quit']))

y_prob = model.predict_proba(X_test)[:, 1]
auc_score = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC Score: {auc_score:.3f}")

fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc_score:.3f})", color='darkorange')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guessing')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve - Employee Attrition Prediction")
plt.legend()
plt.show()

# -----------------------------
# Step 7: Interpret the Model
# -----------------------------
coef_df = pd.DataFrame({
    'Feature': X_train_balanced.columns,
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

print("\nTop 10 factors that INCREASE attrition risk:\n", coef_df.head(10))
print("\nTop 10 factors that DECREASE attrition risk:\n", coef_df.tail(10).iloc[::-1])

top_and_bottom = pd.concat([coef_df.head(10), coef_df.tail(10)])
colors = ['salmon' if c > 0 else 'skyblue' for c in top_and_bottom['Coefficient']]

plt.figure(figsize=(8, 8))
plt.barh(top_and_bottom['Feature'], top_and_bottom['Coefficient'], color=colors)
plt.xlabel("Coefficient (positive = increases quit risk, negative = decreases it)")
plt.title("Top Factors Driving Employee Attrition")
plt.axvline(x=0, color='black', linewidth=0.8)
plt.tight_layout()
plt.show()