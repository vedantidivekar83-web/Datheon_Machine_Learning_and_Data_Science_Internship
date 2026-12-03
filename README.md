# Datheon Machine Learning & Data Science Internship

**Author:** Vedanti Divekar ([@vedantidivekar83-web](https://github.com/vedantidivekar83-web))  
**Program:** Datheon Machine Learning & Data Science Internship  
**Repository:** `Datheon_Machine_Learning_and_Data_Science_Internship`  

---

## 📌 Internship Portfolio Overview

This repository represents the consolidated, production-grade portfolio of machine learning systems, statistical analyses, and predictive modeling pipelines completed during the **Datheon Machine Learning & Data Science Internship**.

The portfolio covers three foundational domains of applied machine learning:
1. **Multiclass Morphometric Classification** (Supervised Classification on Fisher's Iris Dataset)
2. **Real Estate Econometric Price Prediction** (Regularized Linear, Ridge, and Lasso Regression on California Housing Data)
3. **Predictive Customer Churn Classification** (Cost-Sensitive Ensemble Modeling using XGBoost and Random Forest on Telecom Data)

Each task is engineered as a standalone, production-ready module featuring strict leakage prevention, exploratory data analysis (EDA), domain-specific feature engineering, systematic cross-validation, comprehensive error and residual diagnostics, and serialized pipeline artifacts.

---

## 📁 Repository Structure

```text
Datheon_Machine_Learning_and_Data_Science_Internship/
│
├── Task-1-Iris-Flower-Classification/
│   ├── data/
│   │   └── iris.csv                               # Fisher's Iris dataset (150 samples x 5 features)
│   ├── outputs/                                   # High-resolution EDA and evaluation plots
│   │   ├── iris_boxplots.png
│   │   ├── iris_confusion_matrices.png
│   │   ├── iris_correlation_heatmap.png
│   │   ├── iris_histograms.png
│   │   └── iris_pairplot.png
│   ├── Iris_Classification.ipynb                  # Fully executed Jupyter Notebook
│   ├── README.md                                  # Complete Task 1 project documentation
│   ├── requirements.txt                           # Task 1 Python dependencies
│   └── .gitignore
│
├── Task-2-Real-Estate-House-Price-Prediction/
│   ├── data/
│   │   └── housing.csv                            # California Housing dataset (20,640 records x 10 features)
│   ├── models/
│   │   └── best_ridge_pipeline.joblib             # Serialized Ridge regression pipeline
│   ├── outputs/                                   # 23 diagnostic, residual, and performance plots
│   │   ├── actual_vs_predicted_ridge_baseline.png
│   │   ├── actual_vs_predicted_ridge_tuned.png
│   │   ├── correlation_matrix_heatmap.png
│   │   ├── final_model_comparison_metrics.png
│   │   ├── lasso_alpha_vs_cv_r2.png
│   │   ├── lasso_alpha_vs_cv_rmse.png
│   │   ├── mae_by_ocean_proximity.png
│   │   ├── model_coefficient_comparison.png
│   │   ├── residual_diagnostic_panel.png
│   │   ├── residual_qq_plot.png
│   │   ├── vif_scores_barchart.png
│   │   └── ... (additional diagnostic charts)
│   ├── Real_Estate_Price_Prediction.ipynb         # Fully executed Jupyter Notebook
│   ├── README.md                                  # Detailed Task 2 project documentation
│   ├── requirements.txt                           # Task 2 Python dependencies
│   └── .gitignore
│
├── Task-3-Customer-Churn-Classification/
│   ├── data/
│   │   └── raw/
│   │       └── Telco-Customer-Churn.csv           # Immutable raw dataset (7,043 rows x 21 features)
│   ├── models/
│   │   └── best_churn_pipeline.joblib             # Serialized winning XGBoost pipeline
│   ├── notebooks/
│   │   └── Customer_Churn_Classification.ipynb     # Primary executed Jupyter Notebook
│   ├── outputs/                                   # 14 diagnostic figures and 3 analytical CSVs
│   │   ├── 01_churn_distribution.png
│   │   ├── 08_model_cv_comparison.png
│   │   ├── 09_roc_curve.png
│   │   ├── 10_confusion_matrix.png
│   │   ├── 11_precision_recall_curve.png
│   │   ├── 12_classification_metrics.png
│   │   ├── 13_prediction_probability_distribution.png
│   │   ├── 14_feature_importance.png
│   │   ├── final_evaluation_metrics.csv
│   │   ├── model_comparison_results.csv
│   │   └── test_predictions.csv
│   ├── Customer_Churn_Classification.ipynb        # Root-level synchronized notebook
│   ├── README.md                                  # Detailed Task 3 project documentation
│   ├── requirements.txt                           # Task 3 Python dependencies
│   └── .gitignore
│
├── .gitignore                                     # Root repository gitignore
└── README.md                                      # Consolidated portfolio master documentation
```

---

## 🏆 Project Summaries & Methodologies

| Task | Domain | Primary Algorithm | Best Performance Metric | Artifact Path | Individual Repository Link |
|:---|:---|:---|:---:|:---|:---|
| **Task 1** | Botanical Classification | Logistic Regression / Decision Tree | **93.33% Accuracy** (0.9333 Weighted F1) | [`Task-1-Iris-Flower-Classification/`](Task-1-Iris-Flower-Classification/) | *(Local Portfolio Deliverable)* |
| **Task 2** | Real Estate Valuation | Ridge Regression ($\\alpha=1.0$) | **Test RMSE: $66,632.95** ($R^2$: 0.6593) | [`models/best_ridge_pipeline.joblib`](Task-2-Real-Estate-House-Price-Prediction/models/best_ridge_pipeline.joblib) | [GitHub: Task 2 Repository](https://github.com/vedantidivekar83-web/Datheon-Real-Estate-House-Price-Prediction) |
| **Task 3** | Customer Churn Retention | XGBoost Classifier (`scale_pos_weight=2.77`) | **Holdout ROC-AUC: 0.8451** (80.48% Recall) | [`models/best_churn_pipeline.joblib`](Task-3-Customer-Churn-Classification/models/best_churn_pipeline.joblib) | [GitHub: Task 3 Repository](https://github.com/vedantidivekar83-web/Datheon-Predictive-Customer-Churn-Classifier) |

---

### Task 1: Iris Flower Classification
- **Objective:** Build a robust multiclass classification system to distinguish between three species of the Iris genus (*Iris setosa*, *Iris versicolor*, and *Iris virginica*) based on four morphological measurements (sepal length, sepal width, petal length, petal width).
- **Dataset:** Fisher's classic 1936 Iris dataset consisting of 150 balanced botanical records (50 per species) with 0 missing values.
- **Methodology:**
  - 80/20 stratified partitioning (`random_state=42`, `stratify=y`) yielding 120 training and 30 test records.
  - Leak-free feature scaling using Scikit-Learn `StandardScaler` fitted strictly on training observations ($X_{\\text{train}}$).
  - Parallel training and comparison of **Multinomial Logistic Regression** (L-BFGS solver) and **Decision Tree Classifier** (Gini impurity criterion).
- **Key Measured Results:**
  - Both Logistic Regression and Decision Tree achieved **93.33% Test Accuracy** (28/30 correct predictions).
  - *Iris setosa:* 10/10 correct (**100% Precision, 100% Recall, 1.00 F1-score**), confirming linear separability.
  - *Iris versicolor:* 9/10 correct (90% Precision, 90% Recall, 0.90 F1-score).
  - *Iris virginica:* 9/10 correct (90% Precision, 90% Recall, 0.90 F1-score).
- **Diagnostic Artifacts:** 5 publication-ready visualizations saved in `Task-1-Iris-Flower-Classification/outputs/` (pairplot, boxplots, histograms, correlation heatmap, confusion matrices).

---

### Task 2: Real Estate House Price Prediction
- **Objective:** Construct an econometric regression pipeline to estimate continuous residential `median_house_value` across California census block groups while controlling for multicollinearity, spatial autocorrelation, and distribution skewness.
- **Dataset:** 1990 California Housing Dataset (20,640 records $\\times$ 10 attributes), compiled by Pace & Barry from the 1990 U.S. Census.
- **Methodology:**
  - Income-stratified 80/20 train-test partitioning (16,512 train / 4,128 test) across 5 income tiers.
  - Median missing value imputation on `total_bedrooms` (207 values; 1.003%) fitted solely on training splits.
  - Feature engineering of 4 socio-demographic ratios (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`, `income_age_interaction`) and 5 geographic-income interactions, expanding the feature space to 22 engineered predictors.
  - Multicollinearity audit using Variance Inflation Factor (VIF), diagnosing severe collinearity between spatial coordinates (`latitude` VIF=22.86, `longitude` VIF=20.48) and block volumes.
  - Systematic 5-fold cross-validation grid search comparing Ordinary Least Squares (OLS), Ridge Regression ($L_2$), and Lasso Regression ($L_1$).
- **Key Measured Results:**
  - **Top Performing Model:** **Baseline Ridge Regression ($\\alpha=1.0$)** achieving:
    - **Test RMSE:** **$66,632.95**
    - **Test MAE:** **$48,789.40**
    - **Test $R^2$:** **0.6593** (explaining ~66% of target variance)
  - **Most Parsimonious Model:** **Tuned Lasso Regression ($\\alpha=100$)**, driving 4 collinear indicators to exact zero with minimal error trade-off (Test RMSE: $66,785.82).
- **Diagnostic Artifacts:** 23 visual plots saved in `Task-2-Real-Estate-House-Price-Prediction/outputs/`, including residual Q-Q plots, sub-market ocean proximity error breakdowns, and coefficient regularization path curves. Serialized model artifact saved at `models/best_ridge_pipeline.joblib`.
- **Individual Project Repository:** [vedantidivekar83-web/Datheon-Real-Estate-House-Price-Prediction](https://github.com/vedantidivekar83-web/Datheon-Real-Estate-House-Price-Prediction)

---

### Task 3: Predictive Customer Churn Classification
- **Objective:** Develop an enterprise customer churn classification system on the IBM Telco Customer Churn dataset to identify subscribers at risk of leaving, diagnose empirical attrition drivers, and inform targeted retention campaigns.
- **Dataset:** 7,043 customer accounts $\\times$ 21 attributes; class distribution: 5,174 retained (73.46%) vs. 1,869 churned (26.54%).
- **Methodology:**
  - Preserved raw dataset immutability; handled 11 blank `TotalCharges` records using verified zero-tenure domain logic ($tenure = 0 \\rightarrow TotalCharges = \$0.00$).
  - Stratified 80/20 split (`random_state=42`, `stratify=y`) yielding 5,634 training and 1,409 holdout test records.
  - Scikit-Learn `ColumnTransformer` pipeline fitted exclusively on training data (StandardScaler for 9 numerical features; OneHotEncoder for 16 categorical features), producing 54 transformed features.
  - Engineered 5 domain features: `TotalServices`, `AvgMonthlyCharges`, `MonthlyChargeDelta`, `TenureCohort`, `HasFamily`, and `Is_MonthToMonth`.
  - 5-fold cross-validation hyperparameter search benchmarking Random Forest (`class_weight='balanced'`, SMOTE) and XGBoost (`scale_pos_weight=2.77`, SMOTE).
- **Key Measured Results:**
  - **Winning Architecture:** **XGBoost Classifier with `scale_pos_weight = 2.77`**:
    - **5-Fold CV ROC-AUC:** **0.8478 $\\pm$ 0.0109** (Tuning time: 10.8s)
    - **Holdout Test ROC-AUC:** **0.8451** (Generalization delta: -0.0027, within 0.25 CV std dev)
    - **Recall (Sensitivity):** **80.48%** (Flagged **301 out of 374** actual defecting customers)
    - **Precision:** **51.54%** (301 TP vs. 283 FP; 1.94x lift over baseline)
    - **Specificity:** **72.66%** (752 of 1,035 retained correctly identified)
    - **F1-Score:** **0.6284**
    - **PR-AUC (Average Precision):** **0.6613** (+149% lift over the 0.2654 random baseline)
  - **Top Empirical Drivers:** Month-to-month contracts drive 50.91% of tree gain; lack of Tech Support (41.6% churn) and Online Security (41.8% churn) represent the primary operational friction vectors.
- **Diagnostic Artifacts:** 14 high-resolution plots, `model_comparison_results.csv`, `final_evaluation_metrics.csv`, and `test_predictions.csv` (1,409 holdout predictions). Serialized model artifact saved at `models/best_churn_pipeline.joblib`.
- **Individual Project Repository:** [vedantidivekar83-web/Datheon-Predictive-Customer-Churn-Classifier](https://github.com/vedantidivekar83-web/Datheon-Predictive-Customer-Churn-Classifier)

---

## 🛠️ Unified Technology Stack

| Domain | Technology / Library | Version Baseline | Purpose |
|:---|:---|:---:|:---|
| **Core Environment** | Python | `>=3.11.0` | Base programming runtime |
| **Data Manipulation** | `pandas` | `>=2.0.0` | Tabular data structures, cleaning, and aggregation |
| **Numerical Computing** | `numpy` | `>=1.24.0` | Matrix operations, vectorized math, and transformations |
| **Machine Learning** | `scikit-learn` | `>=1.3.0` | Preprocessing, OLS/Ridge/Lasso, Random Forest, metrics |
| **Gradient Boosting** | `xgboost` | `>=2.0.0` | Extreme gradient boosting tree ensembles |
| **Class Imbalance** | `imbalanced-learn`| `>=0.11.0` | Synthetic Minority Oversampling Technique (SMOTE) |
| **Data Visualization** | `matplotlib` | `>=3.7.0` | 2D publication-quality plotting and figures |
| **Statistical Graphics** | `seaborn` | `>=0.12.0` | Advanced statistical distributions, KDEs, and heatmaps |
| **Model Serialization**| `joblib` | `>=1.3.0` | Pipeline artifact serialization and persistence |
| **Interactive Research**| `jupyter` / `ipykernel`| `>=1.0.0` | Executable interactive notebooks with verified outputs |

---

## 🚀 Getting Started & Local Execution

### 1. Clone the Portfolio Repository
```bash
git clone https://github.com/vedantidivekar83-web/Datheon_Machine_Learning_and_Data_Science_Internship.git
cd Datheon_Machine_Learning_and_Data_Science_Internship
```

### 2. Create and Activate Virtual Environment
```bash
# On Linux / macOS:
python3 -m venv venv
source venv/bin/activate

# On Windows (PowerShell):
python -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install Master Dependencies
Each task maintains its own self-contained `requirements.txt`. To run all three tasks seamlessly:
```bash
pip install -r Task-1-Iris-Flower-Classification/requirements.txt
pip install -r Task-2-Real-Estate-House-Price-Prediction/requirements.txt
pip install -r Task-3-Customer-Churn-Classification/requirements.txt
```

### 4. Running Individual Project Notebooks
Launch Jupyter Notebook to inspect and run each project:
```bash
jupyter notebook
```
- **Task 1:** Navigate to `Task-1-Iris-Flower-Classification/Iris_Classification.ipynb`
- **Task 2:** Navigate to `Task-2-Real-Estate-House-Price-Prediction/Real_Estate_Price_Prediction.ipynb`
- **Task 3:** Navigate to `Task-3-Customer-Churn-Classification/notebooks/Customer_Churn_Classification.ipynb`

---

## ⚖️ Engineering Integrity & Methodological Standards

Across all three projects, strict machine learning engineering standards were upheld:
1. **Data Leakage Prevention:** Preprocessing transformers (imputers, standard scalers, one-hot encoders, and SMOTE oversamplers) were fitted exclusively on training splits ($X_{\\text{train}}$) and applied downstream to test sets via `.transform()`.
2. **Deterministic Reproducibility:** Stratified splits, cross-validation folds, and stochastic estimators were seeded with fixed random states (`random_state=42`).
3. **Objective Evaluation:** Real evaluation metrics were preserved without selective omissions or cosmetic adjustments.
4. **Causality & Calibration Disclosures:** Model outputs are explicitly identified as uncalibrated tree ranking scores or linear conditional expectations, and feature importances represent observational associations rather than mathematical causation.

---

## 📬 Contact & Portfolio Links

- **GitHub Profile:** [vedantidivekar83-web](https://github.com/vedantidivekar83-web)
- **Task 2 Dedicated Repository:** [Datheon-Real-Estate-House-Price-Prediction](https://github.com/vedantidivekar83-web/Datheon-Real-Estate-House-Price-Prediction)
- **Task 3 Dedicated Repository:** [Datheon-Predictive-Customer-Churn-Classifier](https://github.com/vedantidivekar83-web/Datheon-Predictive-Customer-Churn-Classifier)
