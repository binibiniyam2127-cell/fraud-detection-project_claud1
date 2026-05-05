"""
╔══════════════════════════════════════════════════════════╗
║   FRAUD DETECTION — PROFESSIONAL ML PIPELINE            ║
║   Dataset: expert_messy_bank_data.csv                   ║
║   20,200 transactions · 13 columns                      ║
╚══════════════════════════════════════════════════════════╝
"""

# ── IMPORTS ────────────────────────────────────────────────
import warnings, os, joblib, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    f1_score, accuracy_score, precision_score, recall_score
)
from sklearn.feature_selection import VarianceThreshold
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

# ── Plotting style ─────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d2e",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "#e0e0e0",
    "text.color":       "#e0e0e0",
    "xtick.color":      "#aaa",
    "ytick.color":      "#aaa",
    "grid.color":       "#2a2d3e",
    "grid.linestyle":   "--",
    "figure.dpi":       130,
    "font.size":        11,
})
PALETTE    = ["#00d4ff", "#ff4c4c", "#a78bfa", "#34d399", "#fbbf24"]
OUTPUT_DIR = "fraud_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def savefig(name):
    path = f"{OUTPUT_DIR}/{name}.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight",
                facecolor=plt.rcParams["figure.facecolor"])
    plt.close()
    print(f"  ✔ Saved → {path}")

def banner(step, title):
    print(f"\n{'═'*60}\n  {step} · {title}\n{'═'*60}")


# ══════════════════════════════════════════════════════════
#  STEP 1 · LOAD DATA
# ══════════════════════════════════════════════════════════
banner("STEP 1", "LOAD DATA")

df = pd.read_csv(r'C:\Users\HP\Downloads\fraud_detection\expert_messy_bank_data (1).csv')
print(f"  Loaded  : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  Columns : {df.columns.tolist()}")
print(df.head(3).to_string())


# ══════════════════════════════════════════════════════════
#  STEP 2 · DATA CLEANING & PREPARATION
# ══════════════════════════════════════════════════════════
banner("STEP 2", "DATA CLEANING & PREPARATION")

# 2a · Drop 100 % empty column
df.drop(columns=["Notes_Field"], inplace=True)
print("  Dropped 'Notes_Field' (100 % empty)")

# 2b · Drop identifier columns (no predictive signal)
df.drop(columns=["Transaction_ID", "Card_Number"], inplace=True)
print("  Dropped 'Transaction_ID', 'Card_Number' (identifiers)")

# 2c · Fix target: 0/False → 0, 1/True → 1
df["Is_Fraud"] = df["Is_Fraud"].map(
    {"0": 0, "False": 0, "1": 1, "True": 1}
).astype(int)
print(f"  Normalised Is_Fraud: {df['Is_Fraud'].value_counts().to_dict()}")

# 2d · Clean Amount: remove '$' and commas → float
df["Amount"] = (
    df["Amount"]
    .astype(str)
    .str.replace(r"[\$,]", "", regex=True)
    .replace("nan", np.nan)
    .astype(float)
)
# Impute missing Amount with median per Category
df["Amount"] = df.groupby("Category")["Amount"].transform(
    lambda x: x.fillna(x.median())
)
print(f"  Cleaned Amount — missing after impute: {df['Amount'].isna().sum()}")

# 2e · Normalise Location (fix typos)
location_map = {
    "lon-don":        "London, UK",
    "N.Y.C":          "New York, NY",
}
df["Location"] = df["Location"].replace(location_map)
print(f"  Fixed Location typos. Unique locations: {df['Location'].nunique()}")

# 2f · Duplicates
dups = df.duplicated().sum()
df.drop_duplicates(inplace=True)
print(f"  Removed {dups} duplicate rows")

print(f"\n  Clean dataset shape: {df.shape}")
print(df.dtypes)


# ══════════════════════════════════════════════════════════
#  STEP 3 · EDA & VISUALIZATIONS (BEFORE TRAINING)
# ══════════════════════════════════════════════════════════
banner("STEP 3", "EDA & VISUALIZATIONS (BEFORE TRAINING)")

# 3a · Class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Target Class Distribution", fontsize=14, fontweight="bold")
counts = df["Is_Fraud"].value_counts().sort_index()
labels = ["Legitimate", "Fraud"]
axes[0].bar(labels, counts.values, color=[PALETTE[0], PALETTE[1]],
            edgecolor="#fff", linewidth=0.5)
axes[0].set_title("Count"); axes[0].set_ylabel("Transactions")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 100, f"{v:,}\n({v/len(df)*100:.1f}%)",
                 ha="center", fontweight="bold", fontsize=10)
axes[1].pie(counts.values, labels=labels, colors=[PALETTE[0], PALETTE[1]],
            autopct="%1.2f%%", startangle=90,
            wedgeprops={"edgecolor":"#0f1117","linewidth":2})
axes[1].set_title("Proportion")
savefig("01_class_distribution")

# 3b · Amount distribution by class
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Transaction Amount — Fraud vs Legitimate", fontsize=13, fontweight="bold")
for ax, log in zip(axes, [False, True]):
    data = np.log1p(df["Amount"]) if log else df["Amount"]
    ax.hist(data[df["Is_Fraud"]==0], bins=50, alpha=0.7,
            color=PALETTE[0], label="Legitimate", density=True)
    ax.hist(data[df["Is_Fraud"]==1], bins=50, alpha=0.7,
            color=PALETTE[1], label="Fraud", density=True)
    ax.set_title("Log(Amount+1)" if log else "Raw Amount")
    ax.legend()
savefig("02_amount_distribution")

# 3c · Fraud rate by Category
cat_fraud = df.groupby("Category")["Is_Fraud"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(cat_fraud.index, cat_fraud.values * 100,
              color=plt.cm.plasma(np.linspace(0.2, 0.9, len(cat_fraud))))
ax.set_ylabel("Fraud Rate (%)"); ax.set_xlabel("Category")
ax.set_title("Fraud Rate by Transaction Category", fontsize=13, fontweight="bold")
plt.xticks(rotation=35, ha="right")
for bar, v in zip(bars, cat_fraud.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f"{v*100:.1f}%", ha="center", fontsize=8)
savefig("03_fraud_rate_by_category")

# 3d · Fraud rate by Entry Mode
em_fraud = df.groupby("Entry_Mode")["Is_Fraud"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(em_fraud.index, em_fraud.values * 100,
       color=[PALETTE[0], PALETTE[2], PALETTE[3]])
ax.set_ylabel("Fraud Rate (%)"); ax.set_title("Fraud Rate by Entry Mode",
    fontsize=13, fontweight="bold")
for i, v in enumerate(em_fraud.values):
    ax.text(i, v*100+0.1, f"{v*100:.1f}%", ha="center", fontweight="bold")
savefig("04_fraud_rate_by_entry_mode")

# 3e · Fraud rate by Card Type
ct_fraud = df.groupby("Card_Type")["Is_Fraud"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(ct_fraud.index, ct_fraud.values * 100,
       color=[PALETTE[0], PALETTE[2], PALETTE[4]])
ax.set_ylabel("Fraud Rate (%)"); ax.set_title("Fraud Rate by Card Type",
    fontsize=13, fontweight="bold")
for i, v in enumerate(ct_fraud.values):
    ax.text(i, v*100+0.1, f"{v*100:.1f}%", ha="center", fontweight="bold")
savefig("05_fraud_rate_by_card_type")

# 3f · Fraud rate by Location
loc_fraud = df.groupby("Location")["Is_Fraud"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(loc_fraud.index, loc_fraud.values * 100,
       color=plt.cm.coolwarm(np.linspace(0.2, 0.9, len(loc_fraud))))
ax.set_ylabel("Fraud Rate (%)"); ax.set_title("Fraud Rate by Location",
    fontsize=13, fontweight="bold")
plt.xticks(rotation=30, ha="right")
for i, v in enumerate(loc_fraud.values):
    ax.text(i, v*100+0.1, f"{v*100:.1f}%", ha="center", fontsize=9)
savefig("06_fraud_rate_by_location")

# 3g · Customer Risk Score vs Fraud
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Customer Risk Score Analysis", fontsize=13, fontweight="bold")
axes[0].hist(df["Customer_Risk_Score"][df["Is_Fraud"]==0], bins=40,
             alpha=0.7, color=PALETTE[0], label="Legitimate", density=True)
axes[0].hist(df["Customer_Risk_Score"][df["Is_Fraud"]==1], bins=40,
             alpha=0.7, color=PALETTE[1], label="Fraud", density=True)
axes[0].set_xlabel("Customer Risk Score"); axes[0].legend()
axes[0].set_title("Distribution by Class")
frame = pd.DataFrame({
    "Risk Score": df["Customer_Risk_Score"],
    "Class": df["Is_Fraud"].map({0:"Legitimate", 1:"Fraud"})
})
sns.boxplot(data=frame, x="Class", y="Risk Score", ax=axes[1],
            palette={"Legitimate": PALETTE[0], "Fraud": PALETTE[1]})
axes[1].set_title("Boxplot by Class")
savefig("07_risk_score_analysis")

# 3h · Correlation heatmap (numeric cols)
fig, ax = plt.subplots(figsize=(8, 6))
num_df = df[["Amount", "Age_of_Account_Days", "Customer_Risk_Score", "Is_Fraud"]]
corr = num_df.corr()
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm",
            center=0, ax=ax, linewidths=1, annot_kws={"size": 12})
ax.set_title("Correlation Matrix", fontsize=13, fontweight="bold")
savefig("08_correlation_heatmap")

print("  EDA visualizations saved ✔")


# ══════════════════════════════════════════════════════════
#  STEP 4 · FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════
banner("STEP 4", "FEATURE ENGINEERING")

fe = df.copy()

# 4a · Parse Timestamp → time features
fe["Timestamp"] = pd.to_datetime(fe["Timestamp"])
fe["hour"]      = fe["Timestamp"].dt.hour
fe["day_of_week"] = fe["Timestamp"].dt.dayofweek
fe["month"]     = fe["Timestamp"].dt.month
fe["is_weekend"] = (fe["day_of_week"] >= 5).astype(int)
fe["is_night"]   = ((fe["hour"] < 6) | (fe["hour"] >= 22)).astype(int)
fe.drop(columns=["Timestamp"], inplace=True)
print("  Created time features: hour, day_of_week, month, is_weekend, is_night ✔")

# 4b · Log-transform Amount
fe["log_amount"] = np.log1p(fe["Amount"])
print("  Created log_amount ✔")

# 4c · Risk × Amount interaction
fe["risk_x_amount"] = fe["Customer_Risk_Score"] * fe["Amount"]
fe["risk_x_log_amount"] = fe["Customer_Risk_Score"] * fe["log_amount"]
print("  Created risk_x_amount, risk_x_log_amount ✔")

# 4d · Account age bins
fe["account_age_bin"] = pd.cut(
    fe["Age_of_Account_Days"],
    bins=[-1, 180, 365, 730, 1825, np.inf], # Changed start to -1 to include 0
    labels=[0, 1, 2, 3, 4]
).fillna(0).astype(int)
print("  Created account_age_bin ✔")

# 4e · High risk flag
fe["is_high_risk"] = (fe["Customer_Risk_Score"] >= 75).astype(int)
fe["is_manual_entry"] = (fe["Entry_Mode"] == "Manual Entry").astype(int)
print("  Created is_high_risk, is_manual_entry ✔")

# 4f · Encode categoricals
cat_cols = ["Merchant_Name", "Category", "Card_Type", "Location", "Entry_Mode"]
fe = pd.get_dummies(fe, columns=cat_cols, drop_first=True)
print(f"  One-hot encoded {cat_cols}")
print(f"  Feature matrix shape after engineering: {fe.drop(columns=['Is_Fraud']).shape}")


# ══════════════════════════════════════════════════════════
#  STEP 5 · TRAIN / VAL / TEST SPLIT
# ══════════════════════════════════════════════════════════
banner("STEP 5", "TRAIN / VAL / TEST SPLIT  (70 / 15 / 15)")

X = fe.drop(columns=["Is_Fraud"])
y = fe["Is_Fraud"]
FEATURE_NAMES = X.columns.tolist()

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp)

print(f"  Train : {len(X_train):>6,}  |  fraud: {y_train.sum():,}")
print(f"  Val   : {len(X_val):>6,}  |  fraud: {y_val.sum():,}")
print(f"  Test  : {len(X_test):>6,}  |  fraud: {y_test.sum():,}")


# ══════════════════════════════════════════════════════════
#  STEP 6 · SCALE + SMOTE
# ══════════════════════════════════════════════════════════
banner("STEP 6", "SCALING + SMOTE (CLASS IMBALANCE)")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_res, y_train_res = smote.fit_resample(X_train_s, y_train)
print(f"  Before SMOTE: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"  After  SMOTE: {dict(zip(*np.unique(y_train_res, return_counts=True)))}")

# Visualise
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Class Imbalance Correction — SMOTE", fontsize=13, fontweight="bold")
for ax, counts, title in zip(axes,
        [np.bincount(y_train), np.bincount(y_train_res)],
        ["Before SMOTE", "After SMOTE (Balanced)"]):
    ax.bar(["Legitimate", "Fraud"], counts, color=[PALETTE[0], PALETTE[1]],
           edgecolor="#fff", linewidth=0.5)
    ax.set_title(title, fontweight="bold")
    for i, v in enumerate(counts):
        ax.text(i, v + max(counts)*0.01, f"{v:,}", ha="center", fontweight="bold")
savefig("09_smote_balance")


# ══════════════════════════════════════════════════════════
#  STEP 7 · TRAIN MULTIPLE MODELS
# ══════════════════════════════════════════════════════════
banner("STEP 7", "TRAIN MULTIPLE MODELS")

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", C=0.1, random_state=42),
    "Random Forest":       RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    "XGBoost":             XGBClassifier(
        use_label_encoder=False, eval_metric="logloss",
        scale_pos_weight=pos_weight, random_state=42, n_jobs=-1),
    "LightGBM":            LGBMClassifier(
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1),
    "Gradient Boosting":   GradientBoostingClassifier(
        n_estimators=200, random_state=42),
}

val_results = {}
for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred  = model.predict(X_val_s)
    y_proba = model.predict_proba(X_val_s)[:, 1]
    val_results[name] = {
        "Accuracy":  accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, zero_division=0),
        "Recall":    recall_score(y_val, y_pred, zero_division=0),
        "F1-Score":  f1_score(y_val, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_val, y_proba),
        "Avg-Prec":  average_precision_score(y_val, y_proba),
    }
    r = val_results[name]
    print(f"  {name:<25} | F1: {r['F1-Score']:.4f}  "
          f"AUC: {r['ROC-AUC']:.4f}  Recall: {r['Recall']:.4f}")

results_df = pd.DataFrame(val_results).T.sort_values("F1-Score", ascending=False)
print(f"\n  Validation Leaderboard:\n{results_df.round(4).to_string()}")


# ══════════════════════════════════════════════════════════
#  STEP 8 · HYPERPARAMETER TUNING — XGBoost
# ══════════════════════════════════════════════════════════
banner("STEP 8", "HYPERPARAMETER TUNING — XGBoost (RandomizedSearchCV, 5-Fold)")

param_dist = {
    "n_estimators":     [100, 200, 300, 500],
    "max_depth":        [3, 4, 5, 6, 8],
    "learning_rate":    [0.01, 0.05, 0.1, 0.2],
    "subsample":        [0.6, 0.7, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
    "gamma":            [0, 0.1, 0.3, 0.5],
    "reg_alpha":        [0, 0.01, 0.1, 1],
    "reg_lambda":       [1, 1.5, 2, 3],
}

xgb_base = XGBClassifier(
    use_label_encoder=False, eval_metric="logloss",
    scale_pos_weight=pos_weight, random_state=42, n_jobs=-1)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    xgb_base, param_dist, n_iter=50, scoring="f1",
    cv=cv, verbose=1, random_state=42, n_jobs=-1)
search.fit(X_train_res, y_train_res)

best_model = search.best_estimator_
print(f"\n  Best params : {search.best_params_}")
print(f"  Best CV F1  : {search.best_score_:.4f}")


# ══════════════════════════════════════════════════════════
#  STEP 9 · FINAL EVALUATION ON TEST SET
# ══════════════════════════════════════════════════════════
banner("STEP 9", "FINAL TEST SET EVALUATION")

y_pred  = best_model.predict(X_test_s)
y_proba = best_model.predict_proba(X_test_s)[:, 1]

print("\n  Classification Report:\n")
print(classification_report(y_test, y_pred,
      target_names=["Legitimate", "Fraud"]))

test_metrics = {
    "Accuracy":  accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall":    recall_score(y_test, y_pred, zero_division=0),
    "F1-Score":  f1_score(y_test, y_pred, zero_division=0),
    "ROC-AUC":   roc_auc_score(y_test, y_proba),
    "Avg-Prec":  average_precision_score(y_test, y_proba),
}
print("  ┌─────────────────┬──────────┐")
print("  │ Metric          │  Score   │")
print("  ├─────────────────┼──────────┤")
for k, v in test_metrics.items():
    print(f"  │ {k:<15}  │  {v:.4f}  │")
print("  └─────────────────┴──────────┘")


# ══════════════════════════════════════════════════════════
#  STEP 10 · POST-TRAINING VISUALIZATIONS
# ══════════════════════════════════════════════════════════
banner("STEP 10", "POST-TRAINING VISUALIZATIONS")

# 10a · Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Legitimate","Fraud"],
            yticklabels=["Legitimate","Fraud"],
            linewidths=1, linecolor="#555", annot_kws={"size": 14})
tn, fp, fn, tp = cm.ravel()
ax.set_xlabel("Predicted", fontsize=12); ax.set_ylabel("Actual", fontsize=12)
ax.set_title(f"Confusion Matrix — Test Set\n"
             f"TP={tp}  FP={fp}  TN={tn}  FN={fn}",
             fontsize=12, fontweight="bold")
savefig("10_confusion_matrix")

# 10b · ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color=PALETTE[0], lw=2.5,
        label=f"Best XGBoost  (AUC = {test_metrics['ROC-AUC']:.4f})")
# Add val models for comparison
for name, model in list(models.items())[:3]:
    p = model.predict_proba(X_test_s)[:, 1]
    f2, t2, _ = roc_curve(y_test, p)
    ax.plot(f2, t2, lw=1.2, alpha=0.6,
            label=f"{name}  (AUC={roc_auc_score(y_test,p):.4f})")
ax.plot([0,1],[0,1], "k--", lw=1, label="Random")
ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE[0])
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — All Models", fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
savefig("11_roc_curve")

# 10c · Precision–Recall Curve
prec, rec, thresholds = precision_recall_curve(y_test, y_proba)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(rec, prec, color=PALETTE[2], lw=2.5,
             label=f"XGBoost (AP = {test_metrics['Avg-Prec']:.4f})")
axes[0].fill_between(rec, prec, alpha=0.15, color=PALETTE[2])
axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
axes[0].set_title("Precision–Recall Curve", fontweight="bold"); axes[0].legend()

f1_scores = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
best_thresh_idx = np.argmax(f1_scores)
best_thresh = thresholds[best_thresh_idx]
axes[1].plot(thresholds, prec[:-1], color=PALETTE[0], lw=2, label="Precision")
axes[1].plot(thresholds, rec[:-1],  color=PALETTE[1], lw=2, label="Recall")
axes[1].plot(thresholds, f1_scores, color=PALETTE[2], lw=2, label="F1")
axes[1].axvline(best_thresh, color="#fbbf24", linestyle="--", lw=1.5,
                label=f"Best threshold = {best_thresh:.3f}")
axes[1].set_xlabel("Threshold"); axes[1].set_title("Threshold Tuning", fontweight="bold")
axes[1].legend()
fig.suptitle("Precision–Recall Analysis", fontsize=13, fontweight="bold")
savefig("12_precision_recall_threshold")
print(f"  Optimal threshold: {best_thresh:.3f} → "
      f"F1={f1_scores[best_thresh_idx]:.4f}")

# 10d · Model Comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metrics_to_compare = ["F1-Score", "ROC-AUC", "Recall"]
colors = sns.color_palette("husl", len(results_df))
for ax, metric in zip(axes, metrics_to_compare):
    sorted_df = results_df.sort_values(metric)
    bars = ax.barh(sorted_df.index, sorted_df[metric],
                   color=colors, edgecolor="#fff", linewidth=0.4)
    ax.set_xlabel(metric); ax.set_title(f"{metric}", fontweight="bold")
    ax.set_xlim(0, 1.05)
    for bar, val in zip(bars, sorted_df[metric]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)
fig.suptitle("Model Comparison — Validation Set", fontsize=14, fontweight="bold")
savefig("13_model_comparison")

# 10e · Feature Importance (Top 25)
importances = pd.Series(best_model.feature_importances_, index=FEATURE_NAMES)
top25 = importances.nlargest(25).sort_values()
fig, ax = plt.subplots(figsize=(10, 9))
colors_feat = plt.cm.plasma(np.linspace(0.2, 0.9, 25))
ax.barh(top25.index, top25.values, color=colors_feat)
ax.set_xlabel("Importance Score")
ax.set_title("Top 25 Feature Importances — XGBoost", fontsize=13, fontweight="bold")
savefig("14_feature_importance")

# 10f · Fraud Probability Score Distribution
fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(y_proba[y_test == 0], bins=60, alpha=0.7,
        color=PALETTE[0], label="Legitimate", density=True)
ax.hist(y_proba[y_test == 1], bins=60, alpha=0.7,
        color=PALETTE[1], label="Fraud",      density=True)
ax.axvline(0.5,          color="#fbbf24", linestyle="--", lw=1.5, label="Default 0.5")
ax.axvline(best_thresh,  color="#a78bfa", linestyle="--", lw=1.5,
           label=f"Optimal {best_thresh:.3f}")
ax.set_xlabel("Predicted Fraud Probability"); ax.set_ylabel("Density")
ax.set_title("Fraud Score Distribution by Class", fontsize=13, fontweight="bold")
ax.legend()
savefig("15_score_distribution")

print("  All post-training visualizations saved ✔")


# ══════════════════════════════════════════════════════════
#  STEP 11 · SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════
banner("STEP 11", "SHAP EXPLAINABILITY")

explainer   = shap.TreeExplainer(best_model)
sample_size = min(500, X_test_s.shape[0])
X_shap      = pd.DataFrame(X_test_s[:sample_size], columns=FEATURE_NAMES)
shap_values = explainer.shap_values(X_shap)

plt.figure()
shap.summary_plot(shap_values, X_shap, plot_type="bar",
                  show=False, max_display=20, color=PALETTE[0])
plt.title("SHAP — Feature Importance (Mean |SHAP|)", fontsize=12, fontweight="bold")
savefig("16_shap_bar")

plt.figure()
shap.summary_plot(shap_values, X_shap, show=False, max_display=20)
plt.title("SHAP Beeswarm Plot", fontsize=12, fontweight="bold")
savefig("17_shap_beeswarm")
print("  SHAP plots saved ✔")


# ══════════════════════════════════════════════════════════
#  STEP 12 · SAVE MODEL & ARTEFACTS
# ══════════════════════════════════════════════════════════
banner("STEP 12", "SAVE MODEL & ARTEFACTS")

joblib.dump(best_model, f"{OUTPUT_DIR}/fraud_model.pkl")
joblib.dump(scaler,     f"{OUTPUT_DIR}/scaler.pkl")
joblib.dump(FEATURE_NAMES, f"{OUTPUT_DIR}/feature_names.pkl")

metadata = {
    "target_column":     "Is_Fraud",
    "features":          FEATURE_NAMES,
    "n_features":        len(FEATURE_NAMES),
    "best_params":       search.best_params_,
    "best_cv_f1":        round(search.best_score_, 4),
    "test_metrics":      {k: round(v, 4) for k, v in test_metrics.items()},
    "optimal_threshold": round(float(best_thresh), 4),
    "model_class":       "XGBClassifier",
    "train_samples":     int(len(X_train)),
    "smote_applied":     True,
}
with open(f"{OUTPUT_DIR}/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n  Model      → {OUTPUT_DIR}/fraud_model.pkl")
print(f"  Scaler     → {OUTPUT_DIR}/scaler.pkl")
print(f"  Features   → {OUTPUT_DIR}/feature_names.pkl")
print(f"  Metadata   → {OUTPUT_DIR}/model_metadata.json")

print("\n" + "═"*60)
print("  ✅  PIPELINE COMPLETE!")
print(f"  📊  {len(os.listdir(OUTPUT_DIR)) - 4} visualizations saved")
print(f"  🎯  Final Test F1-Score : {test_metrics['F1-Score']:.4f}")
print(f"  🎯  Final Test ROC-AUC  : {test_metrics['ROC-AUC']:.4f}")
print(f"  🎯  Final Test Recall   : {test_metrics['Recall']:.4f}")
print(f"  🎯  Optimal threshold   : {best_thresh:.4f}")
print("═"*60)
