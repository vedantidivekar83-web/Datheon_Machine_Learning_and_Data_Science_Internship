# Datheon – Predictive Customer Churn Classifier

An end-to-end enterprise Machine Learning project to predict telecom customer churn using ensemble classification algorithms.

---

## 📌 Project Overview
Customer churn is a critical metric for telecommunications service providers. Acquiring new customers is substantially more expensive than retaining existing ones. This project develops an ensemble machine learning system that accurately identifies customers at risk of leaving the service, uncovering key risk factors and behavioral drivers to inform targeted retention strategies.

### 🎯 Problem Statement
In the competitive telecommunications industry, customer defection directly impairs annual recurring revenue. Without predictive intelligence, retention teams rely on broad, untargeted discounting or reactive outreach after a customer has already initiated cancellation. The objective of this project is to construct, validate, and interpret an enterprise-grade binary classification pipeline that:
1. Predicts individual customer churn probability with high sensitivity (capturing >80% of churners).
2. Uncovers empirical behavioral patterns and service friction points across contract, billing, and support dimensions.
3. Provides actionable, threshold-calibrated guidance for targeted customer retention campaigns.

### 📊 Dataset Information
- **Source:** [IBM Telco Customer Churn Dataset (GitHub)](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Dimensions:** 7,043 customer records $\times$ 21 original attributes (20 predictor features + 1 target variable).
- **Target Variable:** `Churn` (Binary: `Yes` = 1, `No` = 0).
- **Class Balance:** Retained = 5,174 (73.46%), Churned = 1,869 (26.54%) (moderate class imbalance ratio of ~2.77 : 1).
- **Predictor Dimensions:** Customer demographics, enrolled telephone/internet services, account information, contract length, payment method, monthly charges, and total charges.

### 🛠️ Technologies Used
- **Programming Language:** Python 3.11+
- **Data Manipulation & Analysis:** `pandas` (>=2.0.0), `numpy` (>=1.24.0)
- **Machine Learning & Pipelines:** `scikit-learn` (>=1.3.0), `xgboost` (>=2.0.0), `imbalanced-learn` (>=0.11.0)
- **Data Visualization:** `matplotlib` (>=3.7.0), `seaborn` (>=0.12.0)
- **Model Serialization:** `joblib` (>=1.3.0)
- **Interactive Development:** `jupyter`, `ipykernel`

---

## 📁 Repository Structure
```text
Datheon-Predictive-Customer-Churn-Classifier/
│
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv       # Original immutable raw dataset (7,043 rows x 21 cols)
│
├── models/                                # Trained model artifacts
│   └── best_churn_pipeline.joblib         # Refitted, serialized complete XGBoost pipeline
│
├── notebooks/
│   └── Customer_Churn_Classification.ipynb # Primary Jupyter Notebook (Steps 1, 2, 3, 4 & 5 complete)
│
├── outputs/                               # Saved visualizations and analytical reports
│   ├── 01_churn_distribution.png
│   ├── 02_numeric_distributions.png
│   ├── 03_categorical_distributions.png
│   ├── 04_bivariate_contract_payment_internet.png
│   ├── 05_bivariate_numeric_boxplots.png
│   ├── 06_bivariate_tech_security_services.png
│   ├── 07_correlation_heatmap.png
│   ├── 08_model_cv_comparison.png         # 5-fold CV ROC-AUC comparison chart
│   ├── 09_roc_curve.png                   # Receiver Operating Characteristic Curve (AUC = 0.8451)
│   ├── 10_confusion_matrix.png            # Annotated confusion matrix heatmap (Threshold = 0.50)
│   ├── 11_precision_recall_curve.png      # Precision-Recall curve (PR-AUC / AP = 0.6613)
│   ├── 12_classification_metrics.png     # Comprehensive holdout metric comparison bar chart
│   ├── 13_prediction_probability_distribution.png # Predicted probability density by class
│   ├── 14_feature_importance.png          # Top 15 predictors by XGBoost Gain
│   ├── final_evaluation_metrics.csv       # Measured holdout test evaluation metrics
│   ├── model_comparison_results.csv       # Cross-validation model comparison results
│   └── test_predictions.csv              # Holdout test set predictions (1,409 rows)
│
├── .gitignore                             # Ignored files and directories
├── Customer_Churn_Classification.ipynb    # Root copy for convenient notebook access
├── README.md                              # Comprehensive project documentation
└── requirements.txt                       # Python dependencies
```

---

## 🚀 Getting Started

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/vedantidivekar83-web/Datheon-Predictive-Customer-Churn-Classifier.git
cd Datheon-Predictive-Customer-Churn-Classifier

# Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Launch Jupyter Notebook
```bash
jupyter notebook notebooks/Customer_Churn_Classification.ipynb
```

---

## 📋 Project Roadmap
- [x] **Step 1: Project Setup & Dataset Inspection**
- [x] **Step 2: Exploratory Data Analysis (EDA) & Insights**
- [x] **Step 3: Data Preprocessing & Feature Engineering**
- [x] **Step 4: Model Training, Hyperparameter Tuning & Ensembling**
- [x] **Step 5: Model Evaluation, Explainability & Business Recommendations**

---

## 📊 Step 2: Exploratory Data Analysis (EDA) Highlights

### 1. Data Cleaning & Preparation
- **Raw Immutability:** Raw data in `data/raw/Telco-Customer-Churn.csv` remains strictly untouched.
- **Handling `TotalCharges`:** 11 records contained blank whitespace strings (`' '`). All 11 records correspond to new customers with `tenure == 0` and `Churn == 'No'`. These were converted to numeric and imputed with `$0.00`, leaving 0 missing values in the EDA copy.

### 2. Saved Visualizations (`outputs/`)
All plots are rendered with clear axes, high DPI (300), and accessible color styling:
1. `01_churn_distribution.png`: Target variable distribution (73.46% retained vs. 26.54% churned).
2. `02_numeric_distributions.png`: Continuous distributions (tenure, monthly charges, total charges).
3. `03_categorical_distributions.png`: Frequency charts for contract terms, payment methods, and internet technologies.
4. `04_bivariate_contract_payment_internet.png`: Churn proportions across contract types, payment methods, and internet services.
5. `05_bivariate_numeric_boxplots.png`: Comparative boxplots of tenure and billing variables across churn status.
6. `06_bivariate_tech_security_services.png`: Churn rates stratified by support/security add-ons, senior status, and paperless billing.
7. `07_correlation_heatmap.png`: Pearson correlation matrix among continuous features and binary churn.

### 3. Key Analytical Insights
- **Contract Type is the Dominant Factor:** Month-to-month contracts experience a **42.71% churn rate** (accounting for 88.6% of all churners), compared to **11.27%** for one-year and **2.83%** for two-year contracts.
- **First-Year Customer Fragility:** Churned customers have a median tenure of only **10.0 months** (mean: 18.0 months), versus **38.0 months** (mean: 37.6 months) for retained customers. Over 50% of churn occurs within the first 10 months.
- **Fiber Optic Attrition:** Fiber optic internet subscribers exhibit a **41.89% churn rate** compared to **18.96%** for DSL, and churned customers pay +21.5% higher average monthly charges ($74.44 vs $61.27).
- **Payment Method Friction:** Customers paying via **Electronic check** churn at **45.29%**, compared to **~15-17%** for automated credit card or bank transfer methods.
- **Support & Security as Retention Anchors:** Customers without Tech Support (41.64%) or Online Security (41.77%) churn at nearly **3x the rate** of those who subscribe to these services (~15%).
- **Senior Citizens:** Exhibit elevated churn (**41.68%** vs. 23.61% for non-seniors).

---

## ⚙️ Step 3: Data Preprocessing & Feature Engineering

### 1. Feature Engineering
Grounded in empirical EDA findings, 5 defensible predictor features were engineered:
- **`TotalServices`:** Integer count of active subscriptions across phone lines, internet, tech support, online security, backup, protection, and streaming services (0 to 9 scale measuring account stickiness).
- **`AvgMonthlyCharges`:** Approximate historical average monthly expenditure: `TotalCharges / tenure` (falling back to `MonthlyCharges` if `tenure == 0`).
- **`MonthlyChargeDelta`:** Discrepancy between current bill and historical average: `MonthlyCharges - AvgMonthlyCharges` (detecting promotional expiration or price increases).
- **`TenureCohort`:** Binned lifecycle categories (`0-12m`, `13-24m`, `25-48m`, `49-72m`).
- **`HasFamily`:** Binary indicator of household commitment (`Partner == 'Yes'` or `Dependents == 'Yes'`).
- **`Is_MonthToMonth`:** Direct indicator of month-to-month contractual commitment.

### 2. Train-Test Partitioning
- **Split Ratio:** 80% Train (`5,634` observations) / 20% Test (`1,409` observations).
- **Stratification:** Strict target stratification (`stratify=y`, `random_state=42`) preserving 73.46% (0) vs. 26.54% (1) balance in both partitions.
- **Disjoint Sets:** 0 overlapping indices between training and testing sets. Test set is strictly held out.

### 3. Scikit-Learn Preprocessing Architecture
A leak-free `ColumnTransformer` is fitted **exclusively on `X_train`**:
- **Numerical Pipeline (9 features):** `SimpleImputer(strategy='median')` followed by `StandardScaler()`.
- **Categorical Pipeline (16 features):** `SimpleImputer(strategy='most_frequent')` followed by `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
- **Transformed Dimension:** Exactly **54 encoded features** with zero remaining missing values.

---

## 🤖 Step 4: Model Training, Cross-Validation & Hyperparameter Tuning

### 1. Methodology & Leakage Prevention
- **End-to-End Encapsulation:** Preprocessing (`ColumnTransformer`) and optional oversampling (`SMOTE`) are embedded directly inside the pipeline. Imputers, scalers, and encoders are refitted independently on the training fold of each CV split.
- **Validation Scheme:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Primary Optimization Metric:** `scoring='roc_auc'` (measuring class separation across all decision thresholds).
- **Holdout Test Set Policy:** The holdout test set (`X_test`, `y_test`) remained completely untouched throughout model training, cross-validation, and selection.

### 2. 5-Fold Cross-Validation Performance Comparison

| Model Name | Imbalance Mitigation | Best Hyperparameters | Mean CV ROC-AUC | CV Std Dev | Training Duration (s) |
|:---|:---|:---|:---:|:---:|:---:|
| **XGBoost** | **scale_pos_weight = 2.77** | `n_estimators: 200, max_depth: 3, learning_rate: 0.03, subsample: 1.0, colsample_bytree: 1.0` | **0.8478** | **0.0109** | **10.8s** |
| **XGBoost** | SMOTE Oversampling | `n_estimators: 200, max_depth: 3, learning_rate: 0.03, subsample: 1.0, colsample_bytree: 1.0` | 0.8457 | 0.0109 | 18.9s |
| **Random Forest** | class_weight = 'balanced' | `n_estimators: 300, max_depth: 10, min_samples_split: 5, min_samples_leaf: 1` | 0.8441 | 0.0090 | 41.4s |
| **Random Forest** | SMOTE Oversampling | `n_estimators: 300, max_depth: 10, min_samples_split: 2, min_samples_leaf: 2` | 0.8412 | 0.0074 | 160.3s |

### 3. Empirical Selection & Justification
- **Winning Model:** **XGBoost with training-derived `scale_pos_weight=2.77`**.
- **Discrimination Superiority:** Achieved the highest cross-validated ROC-AUC (**0.8478**).
- **Computational Efficiency:** Completed hyperparameter tuning in **10.8 seconds**, outperforming Random Forest (41.4s) and SMOTE pipelines (160.3s).
- **Algorithmic Weighting vs. SMOTE:** Directly adjusting class weights inside tree split objective functions consistently outperformed synthetic minority oversampling (SMOTE) across both Random Forest and XGBoost. In tabular datasets with many one-hot encoded binary variables, synthetic interpolation can create noisy, unrepresentative samples that blur decision boundaries.

### 4. Serialized Model Artifact
The winning complete pipeline (incorporating the preprocessor and tuned `XGBClassifier`) was refitted on the complete training split (`X_train`, `y_train`) and saved to:
- **Artifact Path:** [`models/best_churn_pipeline.joblib`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/models/best_churn_pipeline.joblib)
- **Artifact Size:** `244.24 KB`
- **Verification:** Successfully reloaded and confirmed to produce valid probabilities via `.predict_proba()` on un-preprocessed input DataFrames.

---

## 📈 Step 5: Final Model Evaluation, Explainability & Business Insights

In Step 5, the serialized production candidate pipeline (`models/best_churn_pipeline.joblib`) was evaluated on the completely untouched holdout test partition (`X_test`, `y_test`: 1,409 customers; 1,035 retained, 374 churned).

### 1. Final Holdout Evaluation Metrics (Threshold = 0.50)

| Metric | Score | Formula / Definition | Strategic Business Interpretation |
|:---|:---:|:---|:---|
| **Accuracy** | **74.73%** | $(TP + TN) / Total$ | 1,053 of 1,409 customers correctly classified. (Secondary metric due to 26.5% base churn rate). |
| **Precision** | **51.54%** | $TP / (TP + FP)$ | Out of 584 customers flagged by the model, 301 actually churn. Over half of flagged customers are confirmed flight risks. |
| **Recall (Sensitivity)** | **80.48%** | $TP / (TP + FN)$ | **Core metric:** The model successfully identifies and flags 301 of 374 actual churners, leaving 73 missed churners. |
| **Specificity** | **72.66%** | $TN / (TN + FP)$ | 752 of 1,035 retained customers correctly identified without incurring unnecessary retention marketing costs. |
| **F1-Score** | **0.6284** | $2 \cdot (Prec \cdot Rec) / (Prec + Rec)$ | Balanced harmonic mean reflecting high recall and solid precision under class imbalance. |
| **ROC-AUC** | **0.8451** | Area under ROC Curve | **Consistent Generalization:** Close agreement with 5-fold CV score (**0.8478 ± 0.0109**) (delta = -0.0027, within 1 CV standard deviation). While this consistency suggests minimal overfitting under the evaluated protocol, it does not mathematically prove absolute absence of leakage or overfitting. |
| **PR-AUC (Avg Precision)** | **0.6613** | Area under Precision-Recall Curve | **+149% lift** over the random no-skill baseline (0.2654 base churn rate). |

> **Note on Model Output Probabilities:** The probabilities produced by the pipeline represent raw tree ensemble ranking scores. They are **not calibrated probabilities** and should not be interpreted as absolute real-world defect probabilities without prior calibration (e.g., via Platt scaling or isotonic regression).

#### Holdout Confusion Matrix Breakdown (n = 1,409):
- **True Negatives (TN):** `752` retained customers correctly classified (no intervention needed).
- **False Positives (FP):** `283` retained customers flagged (acceptable operational retention outreach cost).
- **False Negatives (FN):** `73` churners missed (19.5% unflagged churners).
- **True Positives (TP):** `301` churners successfully flagged for retention outreach.

---

### 2. Diagnostic Visualizations Generated (`outputs/`)

All figures are rendered in high resolution (300 DPI) and saved directly in `outputs/`:
1. [`09_roc_curve.png`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/09_roc_curve.png): ROC curve showing strong convex discrimination across all decision thresholds (AUC = 0.8451 vs 0.5000 baseline).
2. [`10_confusion_matrix.png`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/10_confusion_matrix.png): Heatmap with count and percentage annotations detailing the 2x2 confusion matrix.
3. [`11_precision_recall_curve.png`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/11_precision_recall_curve.png): Precision-Recall trajectory demonstrating sustained high precision even at elevated recall levels (AP = 0.6613).
4. [`12_classification_metrics.png`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/12_classification_metrics.png): Bar chart comparing Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, and PR-AUC.
5. [`13_prediction_probability_distribution.png`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/13_prediction_probability_distribution.png): Overlaid KDE density curves showing clear bimodal probability separation between retained and churned cohorts.
6. [`14_feature_importance.png`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/14_feature_importance.png): Ranked horizontal bar chart of the Top 15 predictors of churn risk based on XGBoost Gain.

---

### 3. Feature Importance & Model Explainability

#### Top 15 Predictors of Customer Churn (XGBoost Gain):
| Rank | Feature | Importance (Gain) | Domain Interpretation |
|:---:|:---|:---:|:---|
| 1 | `Is_MonthToMonth` | **0.5091** | Over 50.9% of tree split improvement is driven by absence of long-term contract commitment. |
| 2 | `OnlineSecurity_No` | **0.0710** | Unprotected internet users churn at 41.8% vs 14.6% for secured accounts. |
| 3 | `TechSupport_No` | **0.0695** | Lack of dedicated technical support drives rapid customer dissatisfaction (41.6% churn). |
| 4 | `InternetService_Fiber optic` | **0.0678** | Premium priced technology with highest churn rate (41.9%), signaling price-to-service gap. |
| 5 | `PaymentMethod_Electronic check` | **0.0305** | Friction-heavy manual billing method associated with 45.3% churn. |
| 6 | `StreamingMovies_Yes` | **0.0285** | Entertainment service adoption and associated bandwidth/cost expectations. |
| 7 | `Contract_Two year` | **0.0257** | Long-term contract anchor offering near-total churn immunity (2.8% churn rate). |
| 8 | `Contract_One year` | **0.0242** | Intermediate contract commitment significantly dampening attrition (11.3% churn). |
| 9 | `tenure` | **0.0221** | Early customer lifecycle vulnerability (median churner tenure is 10 months). |
| 10 | `PaperlessBilling_No` | **0.0153** | Traditional mail billing correlated with older, lower-churn demographic segments. |
| 11 | `MonthlyCharges` | **0.0127** | Continuous billing burden driving sensitivity in price-conscious customer tiers. |
| 12 | `StreamingTV_No` | **0.0117** | Single-service vs multi-service account stickiness. |
| 13 | `AvgMonthlyCharges` | **0.0114** | Historical expenditure rate baseline. |
| 14 | `OnlineBackup_No` | **0.0110** | Absence of digital data continuity add-on. |
| 15 | `TotalCharges` | **0.0105** | Cumulative customer lifetime revenue. |

#### Grouped Importance by Business Domain:
- **Contractual & Commitment Features:** **60.3%**
- **Support & Security Services:** **17.2%**
- **Internet & Entertainment Technologies:** **12.1%**
- **Billing & Payment Methods:** **7.8%**
- **Demographics & Household Structure:** **2.6%**

> **Important Methodological Note on Interpretability & Causation:** Feature importance scores reflect the relative reduction in loss (gain) contributed by each feature across tree splits. They measure **predictive association within this observational dataset, not mathematical causation**. For example, while lack of tech support strongly associates with churn, this does not prove that providing tech support will causally prevent churn for every subscriber without controlled testing.

---

### 4. Operational Decision Threshold Sensitivity Analysis

To support operational planning and campaign budgeting, model performance was evaluated across alternative classification thresholds:

| Decision Threshold | Accuracy | Precision | Recall | F1-Score | Targeted Customers | Targeting Rate (%) | Recommended Operational Use Case |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **0.30** | 65.29% | 42.86% | **92.25%** | 0.5852 | 805 / 1,409 | 57.13% | **Aggressive Early-Warning:** Low-cost automated digital communications, mass onboarding education, zero-cost retention surveys (identifying >92% of churners). |
| **0.40** | 70.76% | 47.19% | **85.29%** | 0.6076 | 676 / 1,409 | 47.98% | **Broad Retention Coverage:** Email drip campaigns, loyalty reward invitations, digital feature adoption guides (identifying >85% of churners). |
| **0.45** | 72.96% | 49.44% | **83.16%** | 0.6201 | 629 / 1,409 | 44.64% | **Balanced Marketing Outreach:** Standard promotional renewal discounts, automated account check-in notifications. |
| **0.50 (Default)** | **74.73%** | **51.54%** | **80.48%** | **0.6284** | **584 / 1,409** | **41.45%** | **Primary Operations:** Optimal balance of intervention capacity, flagging 4 out of 5 churners with >51% precision. |
| **0.55** | 76.15% | 53.54% | 76.74% | 0.6308 | 536 / 1,409 | 38.04% | **Controlled Campaign:** Targeted discount offers, inbound retention rep priority queueing. |
| **0.60** | 78.64% | 57.92% | 71.39% | **0.6395** | 461 / 1,409 | 32.72% | **High-Value Interventions:** Outbound call center outreach, dedicated customer success specialist assignment. |
| **0.70** | **80.34%** | **65.20%** | 55.61% | 0.6003 | 319 / 1,409 | 22.64% | **Capital-Intensive Interventions:** Expensive hardware upgrades, major billing credits, executive relationship outreach. |

---

### 5. Actionable Business Retention Recommendations

1. **Structured Contract Migration Incentives (Month-to-Month $\rightarrow$ Annual):**
   - *Finding:* Month-to-month contracts drive 50.9% of model decision power and have a 42.7% churn rate.
   - *Action:* Offer a tiered annual migration incentive (e.g., "$10/month bill credit for 6 months" or "one free month of service" in exchange for signing a 12-month contract). Targeting month-to-month users within their first 6 months will collapse attrition.

2. **Early-Tenure Onboarding & "First-90-Days" Success Program:**
   - *Finding:* Median tenure of churned customers is only 10.0 months; over 50% leave during the first year.
   - *Action:* Establish an automated 90-day onboarding journey with milestone check-ins at Day 14, 30, and 60. Proactively identify setup friction and ensure the customer has activated digital account management.

3. **Mandatory Default Bundling of Tech Support & Cybersecurity:**
   - *Finding:* Absence of Online Security and Tech Support ranks as the #2 and #3 churn driver; accounts without them churn at 41.6% vs ~15% for subscribers.
   - *Action:* Re-package premium fiber tiers to include Tech Support and Online Security as standard baseline features rather than unbundled optional add-ons. The minimal incremental service cost is vastly offset by the +26% retention gain.

4. **Incentivized Migration from Electronic Checks to Automated Billing:**
   - *Finding:* Electronic check users churn at 45.3% (vs 15-17% for automated credit card or bank debits).
   - *Action:* Introduce a $5/month recurring autopay discount for linking a bank account or credit card. Removing the monthly manual payment decision friction eliminates a recurring cancellation trigger.

5. **Fiber Optic Service Quality & Price-to-Value Audits:**
   - *Finding:* Fiber optic customers churn at 41.9% despite paying the highest monthly rates ($74.44 avg).
   - *Action:* Deploy proactive network diagnostics to identify intermittent speed drops or service tickets among fiber accounts. Offer complimentary speed audits or VIP support access to high-value accounts experiencing bill increases (`MonthlyChargeDelta > 0`).

---

### 6. Summary of Saved Artifacts

| Category | Path | Description |
|:---|:---|:---|
| **Model Pipeline** | [`models/best_churn_pipeline.joblib`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/models/best_churn_pipeline.joblib) | Serialized end-to-end XGBoost pipeline with ColumnTransformer |
| **Model Comparison** | [`outputs/model_comparison_results.csv`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/model_comparison_results.csv) | 5-Fold CV benchmark table across Random Forest & XGBoost |
| **Holdout Metrics** | [`outputs/final_evaluation_metrics.csv`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/final_evaluation_metrics.csv) | Final holdout test evaluation scores (ROC-AUC, Recall, Precision, F1) |
| **Predictions** | [`outputs/test_predictions.csv`](file:///c:/Users/piyush%20divekrar/OneDrive/Desktop/Datheon-Predictive-Customer-Churn-Classifier/outputs/test_predictions.csv) | Holdout test set predictions (Actual, Predicted, Probability - 1,409 rows) |
| **Diagnostic Plots** | `outputs/01_*.png` to `outputs/14_*.png` | 14 high-resolution diagnostic charts covering EDA, CV, and Final Evaluation |

---

### 7. Important Project Limitations

1. **Uncalibrated Output Probabilities:**  
   The prediction probabilities produced by the pipeline reflect raw gradient boosted tree ranking margins. While the discrimination capacity is high (ROC-AUC 0.8451, PR-AUC 0.6613), these values are **not calibrated Bayesian probabilities**. Applications requiring true expected-value calculations should incorporate post-hoc calibration (e.g., Platt scaling or isotonic regression) before operational deployment.

2. **Observational Association vs. Mathematical Causation:**  
   Feature importances reflect the contribution of features to reduction in training split objective loss. They indicate statistical and predictive associations within this historical observational dataset. They do not demonstrate direct mathematical causation. For example, while lack of tech support is strongly associated with churn, this does not guarantee that granting tech support will causally prevent churn for every subscriber. Interventions should be validated through randomized controlled A/B trials.

3. **Operational Precision-Recall Trade-offs:**  
   At the primary decision threshold of 0.50, achieving an 80.48% recall entails 283 False Positives (Precision 51.54%). Organizations deploying high-cost retention interventions (e.g., outbound specialist calls or equipment upgrades) should adjust the operational decision threshold upward (e.g., 0.60–0.70) to optimize return on marketing spend.

4. **Cross-Sectional Dataset Scope:**  
   The dataset represents a single point-in-time snapshot of account and usage attributes without time-series event telemetry (e.g., network outage frequency, daily data consumption trends, or recent customer care call logs). Incorporating continuous behavioral time-series data would further enhance predictive precision.
