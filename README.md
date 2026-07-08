# SVM Breast Cancer Classification

A complete machine learning classification project using **Support Vector Machine (SVM)** to classify breast tumor samples as **Benign** or **Malignant**.

This project demonstrates the complete SVM workflow, including exploratory data analysis, feature scaling, kernel comparison, hyperparameter analysis, GridSearchCV tuning, model evaluation, ROC-AUC comparison, support vector analysis, and prediction on held-out test samples.

---

## Project Overview

Support Vector Machine is a powerful supervised machine learning algorithm commonly used for classification problems.

The main objective of this project is to build and evaluate an SVM classification model for breast cancer data and practically explore important SVM concepts such as:

- Feature Scaling
- Maximum-Margin Classification
- Linear and Non-Linear Kernels
- C Regularization Parameter
- Gamma Parameter
- Hyperparameter Tuning
- Support Vectors
- ROC-AUC Analysis

The project compares a baseline SVM model with a tuned RBF SVM model and evaluates their performance using multiple classification metrics.

---

## Problem Statement

The objective is to classify breast tumor samples into two categories:

- **Benign (B)**
- **Malignant (M)**

The model learns patterns from numerical diagnostic features and predicts the class of unseen tumor samples.

> **Disclaimer:** This project is developed for educational and machine learning analysis purposes only. It is not intended for real clinical diagnosis or medical decision-making.

---

## Dataset Information

The dataset contains:

| Dataset Property | Value |
|---|---:|
| Total Samples | 569 |
| Numerical Features | 30 |
| Benign Samples | 357 |
| Malignant Samples | 212 |
| Machine Learning Task | Binary Classification |

The dataset contains numerical measurements describing different characteristics of breast tumor samples.

Some important features explored during EDA include:

- Mean Radius
- Mean Texture
- Mean Area
- Mean Concavity
- Mean Concave Points
- Worst Radius
- Worst Area
- Worst Perimeter

---

## Project Workflow

The complete machine learning workflow followed in this project is:

```text
Dataset Loading
        ↓
Dataset Inspection
        ↓
Data Cleaning
        ↓
Target Distribution Analysis
        ↓
Descriptive Statistics
        ↓
Exploratory Data Analysis
        ↓
Feature and Target Separation
        ↓
Target Encoding
        ↓
Stratified Train-Test Split
        ↓
Feature Scaling
        ↓
Baseline SVM Training
        ↓
Baseline Evaluation
        ↓
Kernel Comparison
        ↓
C Parameter Experiment
        ↓
Gamma Parameter Experiment
        ↓
GridSearchCV Tuning
        ↓
Tuned Model Evaluation
        ↓
ROC Curve Comparison
        ↓
Support Vector Analysis
        ↓
Final Model Comparison
        ↓
Held-Out Sample Prediction
```

---

## Exploratory Data Analysis

Exploratory Data Analysis was performed to better understand:

- Target class distribution
- Numerical feature distributions
- Feature differences between Benign and Malignant classes
- Relationships between numerical features
- Visual separation between the target classes

### Target Class Distribution

The dataset contains more Benign observations than Malignant observations.

![Class Distribution](images/class_distribution.png)

The class distribution is:

- Benign: 357 samples
- Malignant: 212 samples

A stratified train-test split was used to preserve approximately the same class proportions in both training and testing sets.

---

## Feature Distribution Analysis

Histograms and KDE curves were used to explore selected numerical features.

The analysis showed that some features, such as:

- `x.area_mean`
- `x.concavity_mean`

have right-skewed distributions.

SVM does not require all features to follow a normal distribution. However, differences in feature scales are important because SVM is sensitive to feature magnitudes.

---

## Feature Comparison by Diagnosis

Boxplots were created to compare important numerical features between Benign and Malignant cases.

The analysis showed noticeable differences in features such as:

- Mean Radius
- Mean Area
- Mean Concavity
- Mean Concave Points

Malignant samples generally showed higher values for several of these measurements.

---

## Correlation Analysis

A correlation heatmap was used to examine relationships between the numerical features.

![Correlation Heatmap](images/correlation_heatmap.png)

Several features were found to be strongly correlated.

Examples include:

- Radius Mean and Perimeter Mean
- Radius Mean and Area Mean
- Concavity Mean and Concave Points Mean
- Radius Worst and Perimeter Worst
- Radius Worst and Area Worst

The baseline SVM model was trained using all 30 numerical features.

---

## Data Preprocessing

The preprocessing workflow included:

### 1. Removing Irrelevant Columns

The unnecessary index column:

```text
Unnamed: 0
```

was removed from the dataset.

### 2. Missing Value Check

The dataset was checked for missing values.

No missing values were found.

### 3. Duplicate Check

The dataset was checked for duplicate rows before model development.

### 4. Target Encoding

The target variable was encoded as:

```text
Benign (B)    → 0
Malignant (M) → 1
```

### 5. Train-Test Split

The data was divided into:

```text
80% Training Data
20% Testing Data
```

The split used stratification to preserve the class proportions.

### 6. Feature Scaling

StandardScaler was applied because SVM is sensitive to differences in feature scale.

The scaler was:

1. Fitted only on the training features
2. Used to transform the training features
3. Used again to transform the test features

This workflow avoids data leakage from the test set into model training.

---

## Baseline SVM Model

A baseline Support Vector Classification model was trained using the default RBF kernel configuration.

### Baseline Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 97.37% |
| Precision | 100.00% |
| Recall | 92.86% |
| F1 Score | 96.30% |
| ROC-AUC | 0.9947 |

The baseline model demonstrated strong performance on the independent test set.

---

## Baseline Confusion Matrix

The baseline model produced:

| Result | Count |
|---|---:|
| True Benign | 72 |
| False Positive | 0 |
| False Negative | 3 |
| True Malignant | 39 |

The model correctly classified all 72 Benign samples but missed 3 Malignant cases.

---

## SVM Kernel Comparison

Four SVM kernels were evaluated:

- Linear
- RBF
- Polynomial
- Sigmoid

### Kernel Performance Comparison

| Kernel | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Linear | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9914 |
| RBF | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9947 |
| Polynomial | 0.8860 | 1.0000 | 0.6905 | 0.8169 | 0.9967 |
| Sigmoid | 0.9474 | 0.9737 | 0.8810 | 0.9250 | 0.9954 |

The **RBF kernel** provided the strongest overall balance across Accuracy, Precision, Recall, and F1 Score.

---

## Effect of the C Parameter

Different values of the SVM regularization parameter `C` were tested using the RBF kernel.

Values tested:

```text
0.01
0.1
1
10
100
```

The experiment showed that very low C values caused excessive regularization, while moderate values provided much better performance.

The strongest balanced results were observed around:

```text
C = 1
C = 10
```

This experiment demonstrated the trade-off between margin flexibility and classification penalty.

---

## Effect of the Gamma Parameter

Different Gamma values were also evaluated using an RBF SVM with `C = 1`.

Values tested:

```text
0.001
0.01
0.1
1
10
```

The experiment demonstrated that:

- Very low Gamma values produced smoother decision boundaries.
- Moderate Gamma values provided useful classification performance.
- Very large Gamma values caused poor generalization and model collapse on the positive class.

This highlights the importance of carefully tuning Gamma in non-linear SVM models.

---

## Hyperparameter Tuning

GridSearchCV was used to tune the RBF SVM model.

The tuning process used:

- RBF Kernel
- Multiple C values
- Multiple Gamma values
- 5-Fold Stratified Cross-Validation
- Recall as the scoring metric

Recall was selected as the tuning metric because class `1` represented Malignant samples.

### Best Hyperparameters

```text
C = 10
Gamma = scale
Kernel = rbf
```

### Best Cross-Validation Recall

```text
95.88%
```

---

## Tuned SVM Model Performance

The tuned SVM model was evaluated on the independent test set.

| Metric | Score |
|---|---:|
| Accuracy | 97.37% |
| Precision | 100.00% |
| Recall | 92.86% |
| F1 Score | 96.30% |
| ROC-AUC | 0.9927 |

The tuned model achieved strong performance, although its hard classification metrics were identical to the baseline model.

---

## Tuned Model Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

The tuned model produced:

| Result | Count |
|---|---:|
| True Benign | 72 |
| False Positive | 0 |
| False Negative | 3 |
| True Malignant | 39 |

The model correctly classified:

- 72 Benign cases
- 39 Malignant cases

It produced:

- 0 False Positives
- 3 False Negatives

---

## ROC Curve Comparison

ROC curves were generated to compare the discrimination ability of the baseline and tuned models.

![ROC Curve Comparison](images/roc_curve.png)

### ROC-AUC Scores

| Model | ROC-AUC |
|---|---:|
| Baseline SVM | 0.9947 |
| Tuned SVM | 0.9927 |

Both models demonstrated excellent class discrimination.

The baseline model achieved a marginally higher ROC-AUC score on the test set.

---

## Support Vector Analysis

The number of support vectors used by the baseline and tuned models was also analyzed.

| Model | Total Support Vectors | Benign SV | Malignant SV |
|---|---:|---:|---:|
| Baseline SVM | 107 | 50 | 57 |
| Tuned SVM | 82 | 42 | 40 |

The tuned model used fewer support vectors than the baseline model.

This indicates that the tuned decision function depended on a smaller subset of the training data, while maintaining the same hard classification metrics on the test set.

---

## Final Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Support Vectors |
|---|---:|---:|---:|---:|---:|---:|
| Baseline SVM | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9947 | 107 |
| Tuned SVM | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9927 | 82 |

### Key Observation

The hyperparameter-tuned model did not improve the final hard classification metrics compared with the baseline model.

However, the tuned model used:

```text
82 Support Vectors
```

compared with:

```text
107 Support Vectors
```

for the baseline model.

---

## Held-Out Sample Prediction

The tuned model was demonstrated on 10 selected held-out samples from the test set.

The result was:

```text
Correct Predictions: 9
Incorrect Predictions: 1
```

The incorrect prediction was a False Negative:

```text
Actual Class: Malignant
Predicted Class: Benign
```

This observation is consistent with the overall confusion matrix, where the model produced 3 False Negative predictions across the complete test set.

---

## Key Findings

The main findings from this project are:

1. Feature scaling is essential when working with SVM models.
2. RBF provided the strongest balanced classification performance among the tested kernels.
3. Both C and Gamma significantly affected SVM behavior.
4. Very low C caused underfitting in this experiment.
5. Very large Gamma values produced poor generalization.
6. GridSearchCV identified `C=10` and `gamma='scale'` as the best configuration based on cross-validation Recall.
7. Baseline and tuned models achieved identical test-set hard classification metrics.
8. The tuned model used fewer support vectors than the baseline model.
9. Both models demonstrated excellent ROC-AUC performance.

---

## Technologies Used

The project uses:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab
- Jupyter Notebook

---

## Repository Structure

```text
SVM-Breast-Cancer-Classification/
│
├── svm_breast_cancer_classification.ipynb
├── README.md
├── requirements.txt
│
├── dataset/
│   └── hrca.csv
│
└── images/
    ├── class_distribution.png
    ├── correlation_heatmap.png
    ├── confusion_matrix.png
    └── roc_curve.png
```

---

## How to Run the Project

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Open the Project Directory

```bash
cd SVM-Breast-Cancer-Classification
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Open the Notebook

Open:

```text
svm_breast_cancer_classification.ipynb
```

using Jupyter Notebook, JupyterLab, VS Code, or Google Colab.

### 5. Run the Notebook

Run all notebook cells from top to bottom to reproduce:

- Data preprocessing
- EDA
- SVM model training
- Kernel experiments
- Hyperparameter tuning
- Model evaluation
- ROC-AUC analysis
- Support vector analysis
- Held-out predictions

---

## Limitations

Although the models achieved strong performance on this dataset, several limitations should be considered:

- The dataset is relatively small.
- Results are based on a single dataset.
- The model has not been externally validated on data from other populations or institutions.
- The project focuses on educational machine learning analysis rather than clinical implementation.
- Machine learning metrics alone are not sufficient for medical deployment.

---

## Disclaimer

This project is intended strictly for educational purposes and machine learning experimentation.

The model should not be used for real-world clinical diagnosis, treatment decisions, or medical advice. Clinical systems require extensive validation, domain expertise, regulatory review, and professional medical oversight.

---

## Author

**Afshaan Haider**

BS Computer Science Student  
Machine Learning and Artificial Intelligence Enthusiast

Areas of Interest:

- Artificial Intelligence
- Machine Learning
- Data Science
- Generative AI
- AI Automation

---

## Project Status

**Completed**

The project includes a complete SVM classification workflow from data exploration and preprocessing to model evaluation and hyperparameter tuning.