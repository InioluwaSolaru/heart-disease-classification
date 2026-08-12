# Heart Disease Classification

A machine learning classification project that predicts the presence of heart disease using patient health measurements and compares multiple classification algorithms.

## Project Overview

The goal of this project is to build and evaluate machine learning models for binary heart disease classification.

The project includes data cleaning, exploratory data analysis, feature scaling, model comparison, hyperparameter tuning, and final model evaluation.

After duplicate removal, the dataset contains 302 observations and 13 predictive features.

## Exploratory Data Analysis

Exploratory analysis was performed to better understand the dataset and relationships between features.

The analysis included:

- Target class distribution
- Patient age distribution
- Feature correlation analysis
- Maximum heart rate comparison by heart disease status

## Machine Learning Models

Four classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

### Baseline Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.803 | 0.800 | 0.848 | 0.824 | 0.871 |
| Random Forest | 0.754 | 0.765 | 0.788 | 0.776 | 0.861 |
| KNN | 0.787 | 0.778 | 0.848 | 0.812 | 0.838 |
| SVM | 0.770 | 0.771 | 0.818 | 0.794 | 0.842 |

Logistic Regression achieved the strongest overall baseline performance.

## Hyperparameter Tuning

The Logistic Regression model was tuned using `GridSearchCV` with 5-fold cross-validation.

The best regularization parameter was:

`C = 0.01`

The best cross-validation ROC-AUC was **0.911**.

### Final Model Performance

The tuned Logistic Regression model achieved:

- **Accuracy:** 80.3%
- **Precision:** 80.0%
- **Recall:** 84.8%
- **F1-Score:** 82.4%
- **ROC-AUC:** 88.1%

Hyperparameter tuning improved ROC-AUC from **87.1% to 88.1%** while maintaining the other classification metrics.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Structure

    heart-disease-classification/
    │
    ├── data/
    │   └── heart.csv
    │
    ├── notebooks/
    │   └── heart_disease_classification.ipynb
    │
    ├── .gitignore
    ├── README.md
    └── requirements.txt

## Limitations

The dataset is relatively small, containing 302 observations after duplicate removal. Performance was also evaluated using a single held-out test set, so results may vary across different splits.

This project is intended as a machine learning demonstration and should not be interpreted as a clinical diagnostic system.

## Conclusion

Among the evaluated models, Logistic Regression provided the strongest overall performance. After hyperparameter tuning, the final model achieved an ROC-AUC of **0.881**, demonstrating good class-separation performance on the test data.