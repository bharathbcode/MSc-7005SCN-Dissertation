# Employee Attrition Prediction Using Machine Learning Techniques

## Project Overview

This project develops a machine learning-based employee attrition prediction system to identify employees who may be at risk of leaving an organisation. The study compares three supervised classification algorithms and applies Explainable Artificial Intelligence (XAI) to understand the factors influencing predictions.

The project was developed as part of the **7005SCN Individual Research Project**.

## Research Aim

To develop an employee attrition prediction system using machine learning techniques that can support data-driven Human Resource (HR) decision-making and employee retention strategies.

## Dataset

The project uses the **Employee Attrition** dataset available on Hugging Face:

**Dataset:** `eduvance/employee_attrition`  
**Source:** https://huggingface.co/datasets/eduvance/employee_attrition

### Dataset Summary

- Total records: **1,370**
- Training records: **959**
- Testing records: **411**
- Predictor variables: **17**
- Target variable: **`Attrition_Num`**
- Data type: Numerical/integer features
- Missing values: None identified
- Duplicate records: None identified

The dataset contains employee demographic, job-related and organisational attributes such as age, monthly income, job level, job satisfaction, years at the company and work experience.

## Objectives

- Analyse employee attrition patterns using HR data.
- Prepare and preprocess the dataset for machine learning.
- Handle class imbalance using SMOTE.
- Implement and compare Logistic Regression, Random Forest and XGBoost.
- Evaluate model performance using multiple classification metrics.
- Identify important factors influencing employee attrition.
- Apply SHAP-based Explainable AI to improve model interpretability.
- Select the most suitable model for employee attrition prediction.

## Methodology

The implemented workflow consists of the following stages:

1. Dataset loading
2. Data inspection
3. Missing-value and data-quality checking
4. Exploratory Data Analysis (EDA)
5. Feature scaling using `StandardScaler`
6. Class balancing using `SMOTE`
7. Model development
8. Stratified 5-fold cross-validation
9. Hyperparameter optimisation using `GridSearchCV`
10. Independent test-set evaluation
11. Confusion matrix and ROC analysis
12. Feature importance analysis
13. SHAP explainability analysis
14. Sample employee predictions
15. Final model selection

## Machine Learning Models

### 1. Logistic Regression

Used as the baseline linear classification model because it is computationally efficient and relatively easy to interpret.

### 2. Random Forest

Used to capture non-linear relationships between employee attributes and attrition while providing feature-importance information.

### 3. XGBoost

Used as a gradient-boosting model designed to provide strong predictive performance on structured data.

## Class Imbalance Handling

The original training data contained a substantially larger number of employees in the non-attrition class than in the attrition class.

SMOTE (**Synthetic Minority Over-sampling Technique**) was applied only to the training data to increase representation of the minority attrition class and improve the models' ability to identify potential attrition cases.

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrices
- ROC curves
- 5-fold stratified cross-validation

F1-score is particularly important because the dataset is imbalanced and correctly identifying attrition cases is more informative than relying on accuracy alone.

## Results

The final independent test-set results reported in the dissertation are:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 69.59% | 26.03% | 69.09% | 37.81% | 0.7773 |
| **Random Forest** | **87.83%** | **56.76%** | 38.18% | **45.65%** | 0.7498 |
| XGBoost | 85.40% | 43.59% | 30.91% | 36.17% | 0.7713 |

Random Forest achieved the highest overall test accuracy, precision and F1-score and was selected as the best-performing model for this study.

The 5-fold cross-validation results also showed strong performance for Random Forest:

| Model | Mean CV F1 |
|---|---:|
| Logistic Regression | 0.684 |
| **Random Forest** | **0.921** |
| XGBoost | 0.909 |

## Explainable AI

SHAP (**SHapley Additive exPlanations**) was used to interpret the predictions of the best-performing model.

The dissertation identifies important employee attributes including:

- Marital status
- Distance from home
- Years with current manager
- Monthly income
- Years at company
- Age
- Job level
- Environment satisfaction
- Job satisfaction

These insights can help HR teams understand potential drivers of employee attrition rather than relying only on black-box predictions.

## Project Notebook

The main implementation is provided in:

`Bharath_Program.ipynb`

The notebook contains the complete workflow, including:

- Dependency installation
- Dataset loading
- Data inspection
- Exploratory visualisations
- Preprocessing
- SMOTE balancing
- Model training
- Cross-validation
- Hyperparameter tuning
- Model evaluation
- Confusion matrices
- ROC curves
- Feature importance
- SHAP analysis
- Classification report
- Sample predictions
- Prediction probability analysis
- Final model summary

## Technologies Used

- **Python 3.x**
- **Google Colab**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **XGBoost**
- **imbalanced-learn**
- **SHAP**
- **PyArrow**
- **Hugging Face Datasets**

## Repository Structure

```text
Employee-Attrition-Prediction/
│
├── README.md
├── Bharath_Program.ipynb
└── data/
    └── README.md
```

> The original dataset should not be committed to GitHub unless its licence and repository size requirements permit redistribution. The notebook can download/use the dataset from its original Hugging Face source.

## How to Run

### Option 1: Google Colab

1. Upload `Bharath_Program.ipynb` to Google Colab.
2. Upload the required Parquet dataset files:
   - `train-00000-of-00001.parquet`
   - `test-00000-of-00001.parquet`
3. Run the notebook cells from top to bottom.
4. Review the generated EDA, model evaluation and XAI outputs.

### Option 2: Local Python Environment

Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap pyarrow
```

Then open:

```text
Bharath_Program.ipynb
```

using Jupyter Notebook, JupyterLab or VS Code.

## Key Findings

- Employee attrition is an imbalanced classification problem in the selected dataset.
- SMOTE improved representation of the minority attrition class during training.
- Ensemble models performed better than the baseline Logistic Regression in the main comparison.
- Random Forest achieved the strongest overall independent test-set performance.
- SHAP and feature-importance analysis improved the interpretability of the prediction system.
- The resulting framework can support proactive, evidence-based HR retention planning.

## Limitations

- The dataset contains only 1,370 employee records, limiting generalisability to larger and more diverse organisations.
- The dataset represents a particular workforce context and may not capture all real-world organisational factors.
- Model predictions should support HR decision-making rather than automatically determine employment decisions.
- Additional external validation would be required before deployment in a real organisational environment.

## Future Work

Potential future improvements include:

- Testing the framework on larger and more diverse HR datasets.
- Comparing additional algorithms such as LightGBM, CatBoost and neural networks.
- Applying threshold optimisation to improve attrition-case detection.
- Conducting fairness and bias analysis across employee groups.
- Performing external validation using real organisational data.
- Developing a web-based HR decision-support dashboard.
- Monitoring model drift after deployment.

## Ethical Considerations

Employee attrition prediction involves potentially sensitive workforce information. Any real-world deployment should consider:

- Employee privacy
- Data protection
- Fairness and bias
- Transparency of automated predictions
- Responsible use of employee risk scores
- Human oversight of HR decisions

The model should not be used as the sole basis for disciplinary, promotion, termination or recruitment decisions.

## Reproducibility

A fixed random seed of **42** is used in the notebook where applicable to improve reproducibility.

The main experimental workflow includes fixed train/test data, preprocessing, SMOTE, cross-validation, hyperparameter optimisation and independent test evaluation.

## Author

**Bharath**  
**Module:** 7005SCN Individual Research Project  
**Project Title:** Employee Attrition Prediction Using Machine Learning Techniques

## Acknowledgements

- Hugging Face for providing the public Employee Attrition dataset.
- The open-source Python machine learning ecosystem used to develop and evaluate the system.
