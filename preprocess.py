import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("dataset.csv")

print("Original dataset shape:", df.shape)

# -----------------------------
# Handle missing values
# -----------------------------
# (future-proof even if no missing now)

numeric_cols = ["age", "fare"]
categorical_cols = ["class"]

# -----------------------------
# Remove outliers using IQR
# -----------------------------
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("After outlier removal:", df.shape)

# -----------------------------
# Features & target
# -----------------------------
X = df.drop("survived_or_not", axis=1)
y = df["survived_or_not"]

# -----------------------------
# Preprocessing pipelines
# -----------------------------
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Apply preprocessing
# -----------------------------
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# -----------------------------
# Display cleaned dataset
# -----------------------------
feature_names = (
    numeric_cols +
    list(preprocessor.named_transformers_["cat"]
         .named_steps["encoder"]
         .get_feature_names_out(categorical_cols))
)

cleaned_df = pd.DataFrame(X_train_processed, columns=feature_names)

print("\nCleaned & processed training data:")
print(cleaned_df.head())

print("\nTrain shape:", X_train_processed.shape)
print("Test shape:", X_test_processed.shape)
