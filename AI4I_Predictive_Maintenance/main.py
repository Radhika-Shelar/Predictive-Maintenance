#!/usr/bin/env python3
# AI4I 2020 Predictive Maintenance - End-to-end ML script
# Author: Radhika Shelar
# Notes:
# 1) Download ai4i2020.csv from UCI or Kaggle (links in README).
# 2) Place ai4i2020.csv beside this script, then run:  python main.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ---------------------------
# 1) Load dataset
# ---------------------------
CSV_CANDIDATES = ["ai4i2020.csv", "AI4I_2020.csv", "Ai4i2020.csv"]

csv_path = None
for cand in CSV_CANDIDATES:
    if os.path.exists(cand):
        csv_path = cand
        break

if csv_path is None:
    raise FileNotFoundError(
        "Could not find ai4i2020.csv. Please download it and place it next to this script.\n"
        "Links are in README.md (UCI or Kaggle)."
    )

df = pd.read_csv(csv_path)
print("✅ Loaded:", csv_path, "| shape:", df.shape)

# ---------------------------
# 2) Clean / standardize columns
# ---------------------------
# Standard names across UCI/Kaggle variants
rename_map = {
    "Air temperature [K]": "AirTempK",
    "Process temperature [K]": "ProcessTempK",
    "Rotational speed [rpm]": "RotSpeedRPM",
    "Torque [Nm]": "TorqueNm",
    "Tool wear [min]": "ToolWearMin",
    "Machine failure": "MachineFailure",
    "Failure Type": "FailureType",
    "UDI": "UDI",
    "Product ID": "ProductID",
    "TWF": "TWF",
    "HDF": "HDF",
    "PWF": "PWF",
    "OSF": "OSF",
    "RNF": "RNF",
    "Type": "Type",
    "Target": "MachineFailure"  # some mirrors use 'Target' instead of 'Machine failure'
}
df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

# Ensure target exists
target_col = "MachineFailure"
if target_col not in df.columns:
    raise KeyError(f"Expected target column '{target_col}' not found. Columns: {list(df.columns)}")

# Drop ID-like / leakage columns if present
drop_cols = [c for c in ["UDI", "ProductID", "FailureType"] if c in df.columns]
X = df.drop(columns=[target_col] + drop_cols)

# One-hot encode 'Type' if present
if "Type" in X.columns:
    X = pd.get_dummies(X, columns=["Type"], drop_first=True)

y = df[target_col].astype(int)

print("🧹 After preprocessing -> X shape:", X.shape, "| y shape:", y.shape)

# ---------------------------
# 3) Train / test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# 4) Models: RandomForest and Logistic Regression
# ---------------------------
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)
print(f"\n🌲 RandomForest Accuracy: {rf_acc:.4f}")
print("\nRandomForest Classification Report:\n", classification_report(y_test, rf_pred))

# Logistic Regression (scaled)
scaler = StandardScaler(with_mean=False)  # with_mean=False preserves sparse input if any after get_dummies
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=2000, n_jobs=1)
logreg.fit(X_train_scaled, y_train)
lg_pred = logreg.predict(X_test_scaled)

lg_acc = accuracy_score(y_test, lg_pred)
print(f"\n📈 Logistic Regression Accuracy: {lg_acc:.4f}")
print("\nLogistic Regression Classification Report:\n", classification_report(y_test, lg_pred))

# ---------------------------
# 5) Confusion matrices (saved as PNGs)
# ---------------------------
def plot_conf_mat(cm, title, fname):
    fig = plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()
    # annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center")
    plt.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)

rf_cm = confusion_matrix(y_test, rf_pred)
lg_cm = confusion_matrix(y_test, lg_pred)
plot_conf_mat(rf_cm, "RandomForest - Confusion Matrix", "rf_confusion_matrix.png")
plot_conf_mat(lg_cm, "Logistic Regression - Confusion Matrix", "logreg_confusion_matrix.png")

# ---------------------------
# 6) Feature importance (RandomForest)
# ---------------------------
importances = rf.feature_importances_
fi = pd.Series(importances, index=X.columns).sort_values(ascending=False)
fi_df = fi.reset_index()
fi_df.columns = ["Feature", "Importance"]
fi_df.to_csv("feature_importance.csv", index=False)

fig = plt.figure(figsize=(8,6))
topn = min(15, len(fi_df))
plt.barh(fi_df["Feature"][:topn][::-1], fi_df["Importance"][:topn][::-1])
plt.title("Top Feature Importances (RandomForest)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
fig.savefig("feature_importance.png", dpi=150)
plt.close(fig)

print("\n✅ Saved: rf_confusion_matrix.png, logreg_confusion_matrix.png, feature_importance.png, feature_importance.csv")
print("Tip: Open feature_importance.csv to see all feature rankings.")
