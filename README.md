# 📡 Task 6: Data Cleaning & Preprocessing — Telecom Churn Dataset

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat-square&logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat-square)

---

## 📌 Description

This project implements a complete **Data Cleaning & Preprocessing** pipeline on a **Telecom Customer Churn Dataset** as part of an AI & ML Internship (Task 6). A mock dataset is generated programmatically, so no external files are needed to run the code.

The pipeline covers every production-grade preprocessing step: missing value imputation, outlier treatment, categorical encoding, feature scaling, and log transformation — resulting in a clean, model-ready dataset saved as `cleaned_telecom_churn.csv`.

---

## 🛠️ Tools & Libraries Used

| Library | Version | Purpose |
|---|---|---|
| Python | 3.9+ | Core language |
| Pandas | 2.x | Data manipulation & encoding |
| NumPy | 1.x | Numerical operations & log transform |
| Scikit-learn | 1.x | KNNImputer, StandardScaler |
| Seaborn | 0.x | Statistical visualizations |
| Matplotlib | 3.x | Plotting & figure export |
| SciPy | 1.x | Statistical utilities |

---

## 🔢 Steps Performed

| # | Step | Technique Used |
|---|---|---|
| 1 | **Load Dataset & Initial Check** | `df.info()`, `df.isnull()`, `df.duplicated()`, missing value heatmap |
| 2 | **Handle Duplicates** | `df.drop_duplicates()` |
| 3 | **Handle Missing Data** | `KNNImputer` (numeric) + Mode imputation (categorical) |
| 4 | **Detect & Treat Outliers** | IQR method → Winsorizing / Capping |
| 5 | **Feature Transformation** | `np.log1p()` for skewed columns (skew > 0.75) |
| 6 | **Encode Categorical Variables** | `pd.get_dummies(drop_first=True)` — avoids dummy variable trap |
| 7 | **Scale Numerical Features** | `StandardScaler` → mean=0, std=1 |
| 8 | **Finalize Dataset** | Correlation heatmap, encode target variable |
| 9 | **Save Cleaned Dataset** | `df.to_csv("cleaned_telecom_churn.csv")` |

---

## 📂 Project Structure

```
Data Cleaning & Preprocessing/
│
├── task6_data_cleaning.py          # 🐍 Main Python script (cell-structured)
├── cleaned_telecom_churn.csv       # ✅ Output: cleaned dataset
├── README.md                       # 📖 This file
│
├── 01_missing_values.png           # 📊 Missing value bar chart & heatmap
├── 02_churn_distribution.png       # 📊 Target variable distribution
├── 03_outlier_treatment.png        # 📊 Before/After boxplots (IQR)
├── 04_log_transform.png            # 📊 Skew distributions before/after log
├── 05_scaled_features.png          # 📊 Feature distributions after scaling
└── 06_correlation_heatmap.png      # 📊 Full correlation heatmap
```

---

## ▶️ How to Run

### Prerequisites

Install all required libraries with a single command:

```bash
pip install pandas numpy scikit-learn seaborn matplotlib scipy
```

### Run the Script

```bash
# Navigate to the project folder
cd "Data Cleaning & Preprocessing"

# Run the script
python task6_data_cleaning.py
```

### In VS Code

1. Open `task6_data_cleaning.py` in VS Code
2. Each section starting with `# %%` is a **Jupyter-style cell**
3. Install the **Jupyter** extension from the VS Code Marketplace
4. Click **"Run Cell"** above any `# %%` marker, or press `Shift+Enter`

### Expected Outputs

After running, you will find:
- `cleaned_telecom_churn.csv` — final preprocessed dataset
- 6 PNG plot files saved in the project directory
- Console logs confirming each step ✅

---

## 📈 Key Results

- **Dataset Shape**: 1,000 rows × 11 columns (before cleaning)
- **Duplicates Removed**: 15 rows
- **Columns Imputed**: 8 (5 numeric via KNN, 3 categorical via Mode)
- **Outliers Treated**: IQR capping applied to 4 numeric columns
- **Log Transform**: Applied to right-skewed column(s) with |skew| > 0.75
- **Final Shape**: ~985 rows × 16+ columns (after one-hot encoding)
- **Output**: Fully numeric, scaled, model-ready CSV

---

## 💡 Key Concepts Covered

- **KNN Imputation** vs simple mean imputation
- **IQR-based outlier capping** (Winsorizing)
- **Dummy Variable Trap** and how `drop_first=True` solves it
- **Normalization vs Standardization**
- **Feature Engineering vs Feature Preprocessing**

---

## 👨‍💻 Author

**Sumit**
AI & ML Internship — Task 6
*Data Cleaning & Preprocessing*

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
