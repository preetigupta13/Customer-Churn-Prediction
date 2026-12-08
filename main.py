
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
import joblib

# Load Dataset
df = pd.read_excel(
    "dataset/Telco_customer_churn.xlsx",
    engine="openpyxl"
)
# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Column Names
print("\nColumn Names:")
print(df.columns.tolist())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())


# =====================================
# DATA CLEANING
# =====================================

print("\n========== DATA CLEANING ==========")

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Check Churn Distribution
print("\nChurn Value Distribution:")
print(df["Churn Value"].value_counts())

# Churn Percentage
print("\nChurn Percentage:")
print(df["Churn Value"].value_counts(normalize=True) * 100)

# Convert Total Charges into numeric
df["Total Charges"] = pd.to_numeric(
    df["Total Charges"],
    errors="coerce"
)

# Remove unnecessary columns
df.drop(
    columns=[
        "CustomerID",
        "Count",
        "Country",
        "State",
        "City",
        "Zip Code",
        "Lat Long",
        "Latitude",
        "Longitude",
        "Churn Label",
        "Churn Score",
        "Churn Reason",
        "CLTV"
    ],
    inplace=True
)

# Handle missing values
df["Total Charges"] = df["Total Charges"].fillna(
    df["Total Charges"].median()
)

# Final dataset information
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nCleaned Dataset:")
print(df.head())


# ==============================
# EXPLORATORY DATA ANALYSIS (EDA)
# ==============================

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Customer Churn Distribution

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn Value")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.savefig("churn_distribution.png")
plt.show()


# 2. Gender vs Churn

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender", hue="Churn Value")
plt.title("Gender vs Customer Churn")
plt.savefig("gender_churn.png")
plt.show()


# 3. Contract vs Churn

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn Value")
plt.title("Contract Type vs Customer Churn")
plt.xticks(rotation=15)
plt.savefig("contract_churn.png")
plt.show()


# 4. Monthly Charges vs Churn

plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Churn Value", y="Monthly Charges")
plt.title("Monthly Charges vs Customer Churn")
plt.savefig("monthly_charges_churn.png")
plt.show()


# 5. Tenure vs Churn

plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Churn Value", y="Tenure Months")
plt.title("Tenure vs Customer Churn")
plt.savefig("tenure_churn.png")
plt.show()


# 6. Payment Method vs Churn

plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="Payment Method", hue="Churn Value")
plt.title("Payment Method vs Customer Churn")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("payment_method_churn.png")
plt.show()


print("\nEDA Completed Successfully!")


# ==========================================
# MACHINE LEARNING MODEL TRAINING
# ==========================================

print("\n========== MODEL TRAINING ==========")

# Separate Features and Target
X = df.drop("Churn Value", axis=1)
y = df["Churn Value"]

# Identify Numerical and Categorical Columns
numerical_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nNumerical Columns:", numerical_cols)
print("\nCategorical Columns:", categorical_cols)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Create Machine Learning Pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Make Predictions
y_pred = model.predict(X_test)

# Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save Model
joblib.dump(model, "model/churn_model.pkl")

print("\nModel Saved Successfully!")
