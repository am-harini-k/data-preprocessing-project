# Data Preprocessing Project (Easy – Live)

## Description
This project performs data preprocessing on a raw dataset for machine learning.
The preprocessing steps include handling missing values, encoding categorical
variables, feature scaling, outlier removal, and splitting the dataset into
training and testing sets.

## Dataset
File: `dataset.csv`

Columns:
- age (numeric)
- class (categorical)
- fare (numeric)
- survived_or_not (target variable)

## Preprocessing Steps
1. Removed outliers using the IQR method
2. Handled missing values using median (numeric) and mode (categorical)
3. Encoded categorical variables using One-Hot Encoding
4. Standardized numeric features using StandardScaler
5. Split data into training and testing sets
6. Displayed the cleaned dataset

## How to Run
```bash
pip install -r requirements.txt
python preprocess.py
