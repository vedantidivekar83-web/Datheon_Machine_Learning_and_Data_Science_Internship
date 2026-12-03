# Iris Flower Classification Using Machine Learning

**Datheon Machine Learning & Data Science Internship — Task 1**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

---

## 📌 Project Overview
The **Iris Flower Classification** project is a foundational supervised machine learning task centered on Ronald Fisher's classic 1936 Iris dataset. The objective is to design, train, and evaluate machine learning models capable of accurately predicting the species of an Iris flower based on its morphological measurements.

This repository establishes a complete, production-ready machine learning pipeline—from exploratory data analysis and leak-free feature preprocessing to multi-model training, comprehensive evaluation, and real-world sample inference.

---

## 🌸 Dataset Information
The dataset consists of **150 flower samples** distributed equally across three species of the *Iris* genus:
- ***Iris setosa*** (50 samples / 33.33%)
- ***Iris versicolor*** (50 samples / 33.33%)
- ***Iris virginica*** (50 samples / 33.33%)

Each observation is described by four continuous morphological features measured in centimeters:
1. **Sepal Length (cm)**
2. **Sepal Width (cm)**
3. **Petal Length (cm)**
4. **Petal Width (cm)**

- **Target Variable:** `species`
- **Data Hygiene:** 0 missing values, 1 natural biological duplicate pair (retained as valid measurement).

---

## 🛠️ Technologies Used
- **Programming Language:** Python 3.11
- **Data Manipulation & Analysis:** `pandas`, `numpy`
- **Machine Learning & Preprocessing:** `scikit-learn` (`StandardScaler`, `LogisticRegression`, `DecisionTreeClassifier`, `train_test_split`, `metrics`)
- **Data Visualization:** `matplotlib`, `seaborn`
- **Interactive Development:** `jupyter notebook`

---

## 🔄 Machine Learning Workflow

```text
[ Raw Iris Dataset (150 samples) ]
                │
                ▼
[ 1. Ingestion & Data Hygiene ] ─── 0 missing values, balanced (50/50/50)
                │
                ▼
[ 2. Exploratory Data Analysis ] ─── Pairplot, Histograms, Boxplots, Correlation
                │
                ▼
[ 3. Preprocessing & Partitioning ] 
   ├── 80/20 Stratified Split (random_state=42, stratify=y)
   │     ├── Training Set (120 samples: 40 setosa, 40 versicolor, 40 virginica)
   │     └── Testing Set (30 samples: 10 setosa, 10 versicolor, 10 virginica)
   └── StandardScaler Standardization (z = (x - μ) / σ)
         ├── Fit & Transform strictly on X_train (Zero Data Leakage)
         └── Transform only on X_test & Inference
                │
                ▼
[ 4. Model Training ] ─── Logistic Regression (max_iter=200) & Decision Tree
                │
                ▼
[ 5. Performance Evaluation ] ─── Accuracy, Precision, Recall, F1, Confusion Matrix
                │
                ▼
[ 6. Production Sample Inference ] ─── Pipeline prediction on unseen measurements
```

---

## 📊 Model Performance Results

Both models were evaluated on the independent hold-out test set ($N = 30$) using weighted multiclass metrics:

| Model | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Correct Predictions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **`93.33%` (0.9333)** | **`0.9333`** | **`0.9333`** | **`0.9333`** | **28 / 30** |
| **Decision Tree Classifier** | **`93.33%` (0.9333)** | **`0.9333`** | **`0.9333`** | **`0.9333`** | **28 / 30** |

### Per-Class Performance Breakdown
- ***Iris setosa:* 10/10 correct (100% Precision, 100% Recall, 1.00 F1-score)** — Flawless, linearly separable classification.
- ***Iris versicolor:* 9/10 correct (90% Precision, 90% Recall, 0.90 F1-score)** — 1 sample misclassified as *virginica*.
- ***Iris virginica:* 9/10 correct (90% Precision, 90% Recall, 0.90 F1-score)** — 1 sample misclassified as *versicolor*.

---

## 📈 Visualizations & Artifacts

All visual plots are saved at high resolution in the `outputs/` directory:

### 1. Pairwise Relationships (Pairplot)
Visualizing pairwise feature scatter plots colored by flower species with diagonal KDE curves:
![Pairwise Relationships](outputs/iris_pairplot.png)

### 2. Feature Distributions (Histograms)
Visualizing univariate feature distributions, frequency bins, and KDE density overlays:
![Feature Distributions](outputs/iris_histograms.png)

### 3. Outlier Inspection & Spread (Boxplots)
Five-number distribution summary ($Q_1, \text{median}, Q_3, \text{whiskers}$) with jittered sample overlays:
![Boxplots](outputs/iris_boxplots.png)

### 4. Correlation Heatmap
Pearson correlation matrix illustrating collinearity ($r = 0.96$ between `petal_length` and `petal_width`):
![Correlation Heatmap](outputs/iris_correlation_heatmap.png)

### 5. Confusion Matrix Comparison
Side-by-side confusion matrix heatmaps evaluating both models on the 30-sample hold-out test set:
![Confusion Matrices](outputs/iris_confusion_matrices.png)

---

## 🔮 Sample Prediction / Inference Pipeline

The trained pipeline was tested on an unseen sample measurement:
- **Input:** `sepal_length = 5.1 cm`, `sepal_width = 3.5 cm`, `petal_length = 1.4 cm`, `petal_width = 0.2 cm`
- **Standardized Vector:** `[-0.8857, 1.0112, -1.3457, -1.3233]` (transformed via pre-fitted scaler)
- **Predictions:**
  - **Logistic Regression:** `setosa` (Confidence: **98.08%**)
  - **Decision Tree:** `setosa`
- **Result:** Unanimous agreement with biological ground truth.

---

## 📁 Project Folder Structure
```text
Datheon-Iris-Flower-Classification/
├── data/
│   ├── .gitkeep
│   └── iris.csv                    # Dataset storage (150 observations)
├── models/
│   └── .gitkeep                    # Model storage directory
├── outputs/
│   ├── .gitkeep
│   ├── iris_pairplot.png           # Seaborn pairplot visualization
│   ├── iris_histograms.png         # Feature distribution histograms
│   ├── iris_boxplots.png           # Feature boxplots & outlier analysis
│   ├── iris_correlation_heatmap.png# Pearson correlation matrix heatmap
│   └── iris_confusion_matrices.png # Evaluated model confusion matrices
├── Iris_Classification.ipynb       # Main interactive Jupyter Notebook (71 cells)
├── requirements.txt                # Project dependencies
├── .gitignore                      # Git ignore configuration
└── README.md                       # Comprehensive project documentation
```

---

## 🚀 Setup & Installation Instructions

### 1. Clone the repository:
```powershell
git clone https://github.com/vedantidivekar83-web/Datheon-Iris-Flower-Classification.git
cd Datheon-Iris-Flower-Classification
```

### 2. Create and activate a virtual environment:
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 3. Install required dependencies:
```powershell
pip install -r requirements.txt
```

### 4. Launch the Jupyter Notebook:
```powershell
jupyter notebook Iris_Classification.ipynb
```

---

## 🔮 Future Improvements
1. **$K$-Fold Stratified Cross-Validation:** Assessing model variance across 5 or 10 cross-validation folds.
2. **Hyperparameter Tuning:** Fine-tuning regularization ($C$) for Logistic Regression and pruning parameters (`max_depth`, `min_samples_leaf`) for Decision Trees.
3. **Ensemble Modeling:** Benchmarking Random Forest, Extra Trees, and Gradient Boosting algorithms.
4. **Interactive Deployment:** Building an interactive REST API using **FastAPI** or a web UI with **Streamlit**.

---

## 📜 Internship Project Completion
**Datheon Machine Learning & Data Science Internship — Task 1**  
Author: [vedantidivekar83-web](https://github.com/vedantidivekar83-web)  
Status: **Completed & Verified**
