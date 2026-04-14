# -*- coding: utf-8 -*-
# =============================================================================
# TASK 6: DATA CLEANING & PREPROCESSING
# AI & ML Internship | Telecom Churn Dataset
# =============================================================================
# Tools: Pandas, NumPy, Scikit-learn, Seaborn, Matplotlib
# =============================================================================

# Fix for Windows terminals (cp1252) that can't print Unicode/emoji characters
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# %%
# ─────────────────────────────────────────────────────────────
# CELL 1 | Import Libraries
# ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from scipy import stats

warnings.filterwarnings("ignore")

# Global plot styling
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"

print("✅ All libraries imported successfully.")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 2 | Generate Mock Telecom Churn Dataset
# ─────────────────────────────────────────────────────────────
np.random.seed(42)
N = 1000  # number of records

# ---------- Numeric features ----------
tenure          = np.random.randint(1, 73, N).astype(float)
monthly_charges = np.round(np.random.uniform(18, 120, N), 2)
total_charges   = np.round(monthly_charges * tenure + np.random.normal(0, 50, N), 2)
num_services    = np.random.randint(1, 9, N).astype(float)

# Introduce right-skew in 'support_calls' (log-transform candidate later)
support_calls   = np.round(np.random.exponential(scale=2, size=N), 2)

# ---------- Categorical features ----------
gender          = np.random.choice(["Male", "Female"], N)
contract        = np.random.choice(["Month-to-month", "One year", "Two year"], N,
                                   p=[0.55, 0.25, 0.20])
payment_method  = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N
)
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.40, 0.45, 0.15])

# ---------- Target ----------
churn           = np.random.choice(["Yes", "No"], N, p=[0.27, 0.73])

# ---------- Assemble DataFrame ----------
df = pd.DataFrame({
    "CustomerID"      : [f"CUST{str(i).zfill(4)}" for i in range(N)],
    "Gender"          : gender,
    "Tenure"          : tenure,
    "MonthlyCharges"  : monthly_charges,
    "TotalCharges"    : total_charges,
    "NumServices"     : num_services,
    "SupportCalls"    : support_calls,
    "Contract"        : contract,
    "PaymentMethod"   : payment_method,
    "InternetService" : internet_service,
    "Churn"           : churn,
})

# ---------- Inject synthetic missing values ----------
for col in ["Tenure", "MonthlyCharges", "TotalCharges", "NumServices", "SupportCalls"]:
    mask = np.random.choice([True, False], N, p=[0.07, 0.93])
    df.loc[mask, col] = np.nan

for col in ["Gender", "Contract", "PaymentMethod"]:
    mask = np.random.choice([True, False], N, p=[0.04, 0.96])
    df.loc[mask, col] = np.nan

# ---------- Inject synthetic duplicates ----------
dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

print(f"✅ Mock dataset created  →  Shape: {df.shape}")
print(df.head(3).to_string())


# %%
# ─────────────────────────────────────────────────────────────
# CELL 3 | Step 1 – Initial Data Inspection
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 1: INITIAL DATA INSPECTION")
print("=" * 60)

# --- Basic info ---
print("\n🔷 Dataset Shape:", df.shape)
print("\n🔷 Data Types:\n", df.dtypes)
print("\n🔷 Statistical Summary:")
print(df.describe(include="all").T.to_string())

# --- Duplicate check ---
n_dupes = df.duplicated().sum()
print(f"\n🔷 Duplicate Rows Detected : {n_dupes}")

# --- Missing value heatmap ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Missing value counts
missing = df.isnull().sum().sort_values(ascending=False)
missing = missing[missing > 0]
axes[0].bar(missing.index, missing.values, color=sns.color_palette("muted"))
axes[0].set_title("Missing Value Counts per Column")
axes[0].set_xlabel("Column")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=30)

# Heatmap of nulls
sns.heatmap(df.isnull(), cbar=False, cmap="viridis", ax=axes[1], yticklabels=False)
axes[1].set_title("Missing Value Heatmap (Yellow = Missing)")

plt.tight_layout()
plt.savefig("01_missing_values.png", dpi=150)
plt.show()
print("📊 Plot saved → 01_missing_values.png")

# --- Churn class distribution ---
plt.figure(figsize=(6, 4))
df["Churn"].value_counts().plot(kind="bar", color=["#4C72B0", "#DD8452"], edgecolor="white")
plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("02_churn_distribution.png", dpi=150)
plt.show()
print("📊 Plot saved → 02_churn_distribution.png")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 4 | Step 2 – Handle Duplicates
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 2: HANDLE DUPLICATES")
print("=" * 60)

df_before = df.shape[0]
df = df.drop_duplicates()
df_after  = df.shape[0]

print(f"  Rows before : {df_before}")
print(f"  Rows after  : {df_after}")
print(f"  Removed     : {df_before - df_after} duplicate rows")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 5 | Step 3 – Handle Missing Data with KNNImputer
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 3: MISSING DATA IMPUTATION (KNNImputer + Mode)")
print("=" * 60)

# ---------- Numeric columns → KNNImputer ----------
num_cols = ["Tenure", "MonthlyCharges", "TotalCharges", "NumServices", "SupportCalls"]

print(f"\n🔷 Numeric missing before imputation:\n{df[num_cols].isnull().sum()}")

imputer = KNNImputer(n_neighbors=5)
df[num_cols] = imputer.fit_transform(df[num_cols])

print(f"\n✅ Numeric missing after KNN imputation:\n{df[num_cols].isnull().sum()}")

# ---------- Categorical columns → Mode imputation ----------
cat_cols_with_na = ["Gender", "Contract", "PaymentMethod"]

for col in cat_cols_with_na:
    mode_val = df[col].mode()[0]
    missing_count = df[col].isnull().sum()
    df[col].fillna(mode_val, inplace=True)
    print(f"  '{col}' → filled {missing_count} NaN values with mode: '{mode_val}'")

print(f"\n✅ Missing values remaining: {df.isnull().sum().sum()}")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 6 | Step 4 – Detect & Treat Outliers (IQR Method)
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 4: OUTLIER DETECTION & TREATMENT (IQR Method)")
print("=" * 60)

outlier_cols = ["MonthlyCharges", "TotalCharges", "SupportCalls", "Tenure"]

# ---------- Before: Boxplots ----------
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(outlier_cols):
    axes[i].boxplot(df[col], patch_artist=True,
                    boxprops=dict(facecolor="#4C72B0", color="navy"),
                    medianprops=dict(color="gold", linewidth=2))
    axes[i].set_title(f"BEFORE: {col}")
    axes[i].set_xlabel(col)

# ---------- IQR Capping (Winsorizing) ----------
def cap_outliers_iqr(series: pd.Series) -> pd.Series:
    """Cap outliers at 1.5×IQR boundaries (Winsorize)."""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_outliers = ((series < lower) | (series > upper)).sum()
    print(f"  '{series.name}': Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f} → "
          f"bounds [{lower:.2f}, {upper:.2f}] | outliers capped: {n_outliers}")
    return series.clip(lower=lower, upper=upper)

for col in outlier_cols:
    df[col] = cap_outliers_iqr(df[col])

# ---------- After: Boxplots ----------
for i, col in enumerate(outlier_cols):
    axes[i + 4].boxplot(df[col], patch_artist=True,
                        boxprops=dict(facecolor="#DD8452", color="maroon"),
                        medianprops=dict(color="gold", linewidth=2))
    axes[i + 4].set_title(f"AFTER: {col}")
    axes[i + 4].set_xlabel(col)

plt.suptitle("Outlier Treatment: Before vs After (IQR Capping)", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("03_outlier_treatment.png", dpi=150)
plt.show()
print("📊 Plot saved → 03_outlier_treatment.png")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 7 | Step 5 – Feature Transformation (Log Transform)
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 5: FEATURE TRANSFORMATION (Log Transform for Skewed Data)")
print("=" * 60)

# ---------- Skewness check ----------
skew_df = df[num_cols].skew().sort_values(ascending=False)
print("\n🔷 Skewness of numeric features:")
print(skew_df.to_string())

# Threshold: |skew| > 0.75 → apply log1p
skewed_cols = skew_df[skew_df.abs() > 0.75].index.tolist()
print(f"\n  Columns selected for log transform (|skew| > 0.75): {skewed_cols}")

# ---------- Before/After distribution plots ----------
fig, axes = plt.subplots(2, len(skewed_cols), figsize=(14, 8))
if len(skewed_cols) == 1:
    axes = axes.reshape(2, 1)

for i, col in enumerate(skewed_cols):
    axes[0, i].hist(df[col], bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[0, i].set_title(f"BEFORE: {col}\nSkew={df[col].skew():.3f}")

    df[f"{col}_log"] = np.log1p(df[col])

    axes[1, i].hist(df[f"{col}_log"], bins=40, color="#55A868", edgecolor="white", alpha=0.85)
    axes[1, i].set_title(f"AFTER log1p: {col}_log\nSkew={df[f'{col}_log'].skew():.3f}")

plt.suptitle("Log Transform: Before vs After", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("04_log_transform.png", dpi=150)
plt.show()
print("📊 Plot saved → 04_log_transform.png")

# Optionally replace original columns with log-transformed versions
for col in skewed_cols:
    df[col] = df[f"{col}_log"]
    df.drop(columns=[f"{col}_log"], inplace=True)

print(f"\n✅ Replaced original skewed columns with log-transformed versions.")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 8 | Step 6 – Encode Categorical Variables (One-Hot)
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 6: CATEGORICAL ENCODING (One-Hot Encoding)")
print("=" * 60)

# Columns to encode (exclude CustomerID and target)
cat_encode_cols = ["Gender", "Contract", "PaymentMethod", "InternetService"]

print(f"\n🔷 Columns to encode: {cat_encode_cols}")
print("🔷 Unique values per column:")
for col in cat_encode_cols:
    print(f"   {col}: {df[col].unique().tolist()}")

# pd.get_dummies with drop_first=True → avoids dummy variable trap
df = pd.get_dummies(df, columns=cat_encode_cols, drop_first=True, dtype=int)

print(f"\n✅ Shape after One-Hot Encoding: {df.shape}")
print("🔷 New columns added:")
new_cols = [c for c in df.columns if any(c.startswith(orig) for orig in cat_encode_cols)]
print("   ", new_cols)


# %%
# ─────────────────────────────────────────────────────────────
# CELL 9 | Step 7 – Scale Numerical Features (StandardScaler)
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 7: FEATURE SCALING (StandardScaler)")
print("=" * 60)

# Identify current numeric (float/int) columns — excluding ID and target
non_scale = ["CustomerID", "Churn"]
scale_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in non_scale]

print(f"\n🔷 Columns to scale ({len(scale_cols)}):\n   {scale_cols}")

# ---------- Before stats ----------
print("\n🔷 Stats BEFORE scaling (first 4 columns):")
print(df[scale_cols[:4]].describe().loc[["mean", "std"]].to_string())

scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# ---------- After stats ----------
print("\n✅ Stats AFTER StandardScaler (first 4 columns):")
print(df[scale_cols[:4]].describe().loc[["mean", "std"]].round(4).to_string())

# ---------- Distribution comparison plot ----------
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
sample_cols = scale_cols[:4]
for i, col in enumerate(sample_cols):
    axes[i].hist(df[col], bins=35, color="#C44E52", edgecolor="white", alpha=0.8)
    axes[i].axvline(df[col].mean(), color="gold", linestyle="--", linewidth=1.5, label="Mean")
    axes[i].set_title(f"{col}\n(Scaled)")
    axes[i].legend(fontsize=8)

plt.suptitle("Feature Distributions After StandardScaler", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("05_scaled_features.png", dpi=150)
plt.show()
print("📊 Plot saved → 05_scaled_features.png")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 10 | Step 8 – Finalize & Correlation Heatmap
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 8: FINALIZE CLEANED DATASET")
print("=" * 60)

# Encode target variable: Churn → binary
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Drop CustomerID (non-informative identifier)
df.drop(columns=["CustomerID"], inplace=True)

print(f"\n✅ Final cleaned dataset shape: {df.shape}")
print(f"✅ Data types:\n{df.dtypes.value_counts().to_string()}")
print(f"✅ Missing values remaining: {df.isnull().sum().sum()}")
print(f"\n🔷 First 3 rows of cleaned data:")
print(df.head(3).to_string())

# ---------- Correlation Heatmap ----------
plt.figure(figsize=(16, 12))
corr_matrix = df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    linecolor="gray",
    vmin=-1, vmax=1,
    annot_kws={"size": 7},
)
plt.title("Correlation Heatmap of Cleaned Telecom Churn Features", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("06_correlation_heatmap.png", dpi=150)
plt.show()
print("📊 Plot saved → 06_correlation_heatmap.png")


# %%
# ─────────────────────────────────────────────────────────────
# CELL 11 | Step 9 – Save Cleaned Dataset
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 9: SAVE CLEANED DATASET")
print("=" * 60)

output_path = "cleaned_telecom_churn.csv"
df.to_csv(output_path, index=False)

print(f"\n✅ Cleaned dataset saved to → '{output_path}'")
print(f"   Shape  : {df.shape}")
print(f"   Columns: {list(df.columns)}")
print("\n🎉 Task 6: Data Cleaning & Preprocessing — COMPLETE!")
