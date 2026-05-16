# Student Result Prediction System

A Machine Learning project that predicts whether a student will PASS or FAIL based on:

- Study Hours
- Attendance
- Past Score
- Sleep Hours

This project uses **Logistic Regression** for binary classification.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

# Machine Learning Concepts Used

- Data Preprocessing
- Label Encoding
- Feature Scaling
- Train-Test Split
- Logistic Regression
- Classification Report
- Confusion Matrix

---

# Project Workflow

1. Load the dataset
2. Clean and preprocess data
3. Convert categorical labels into numeric values
4. Scale numerical features
5. Train Logistic Regression model
6. Predict student result
7. Evaluate model performance
8. Visualize confusion matrix

---

# Dataset Features

| Feature | Description |
|---|---|
| studyHours | Number of study hours |
| attendance | Attendance percentage |
| passcore | Previous/Past score |
| sleephours | Daily sleep hours |
| result | Pass or Fail |

---

# Installation

Install required libraries using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn