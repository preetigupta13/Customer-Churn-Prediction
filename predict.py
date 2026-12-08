
import pandas as pd
import joblib

# Load Trained Model
model = joblib.load("model/churn_model.pkl")

print("\n========== CUSTOMER CHURN PREDICTION ==========")

# New Customer Data
customer = pd.DataFrame([{
    "Gender": "Female",
    "Senior Citizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
    "Tenure Months": 2,
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Monthly Charges": 85.50,
    "Total Charges": 171.00
}])

# Make Prediction
prediction = model.predict(customer)

# Prediction Probability
probability = model.predict_proba(customer)

print("\nCustomer Details:")
print(customer.to_string(index=False))

print("\n========== PREDICTION RESULT ==========")

if prediction[0] == 1:
    print("Customer is likely to CHURN.")
else:
    print("Customer is likely to STAY.")

print(
    "\nChurn Probability:",
    round(probability[0][1] * 100, 2),
    "%"
)

print(
    "Stay Probability:",
    round(probability[0][0] * 100, 2),
    "%"
)