
"""
Code-to-Cure: AI-Based Diabetes Risk Prediction
Using Public Dataset: Pima Indians Diabetes Database
Dataset:
https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

Requirements:
pip install pandas numpy scikit-learn matplotlib joblib requests
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# -------------------------------------------------------
# Step 1: Load Public Dataset
# -------------------------------------------------------
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

columns = [
    "Pregnancies","Glucose","BloodPressure","SkinThickness",
    "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"
]

print("Loading public healthcare dataset...")
df = pd.read_csv(url, names=columns)

print("\nFirst Five Records")
print(df.head())

print("\nDataset Shape:", df.shape)

# -------------------------------------------------------
# Step 2: Data Cleaning
# -------------------------------------------------------
print("\nMissing Values")
print(df.isnull().sum())

# Replace impossible zeros with median
for col in ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# -------------------------------------------------------
# Step 3: Split Features
# -------------------------------------------------------
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# -------------------------------------------------------
# Step 4: Feature Scaling
# -------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------------------------------
# Step 5: Train-Test Split
# -------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42
)

# -------------------------------------------------------
# Step 6: Train AI Model
# -------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------------------------------
# Step 7: Model Evaluation
# -------------------------------------------------------
pred = model.predict(X_test)

print("\nAccuracy")
print(round(accuracy_score(y_test, pred) * 100, 2), "%")

print("\nClassification Report")
print(classification_report(y_test, pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))

# -------------------------------------------------------
# Step 8: Save Model
# -------------------------------------------------------
joblib.dump(model, "diabetes_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel Saved Successfully")

# -------------------------------------------------------
# Step 9: Patient Prediction
# -------------------------------------------------------
print("\n==============================")
print("      CODE TO CURE")
print(" Diabetes Risk Prediction")
print("==============================")

try:
    pregnancies = int(input("Pregnancies: "))
    glucose = float(input("Glucose Level: "))
    bp = float(input("Blood Pressure: "))
    skin = float(input("Skin Thickness: "))
    insulin = float(input("Insulin: "))
    bmi = float(input("BMI: "))
    dpf = float(input("Diabetes Pedigree Function: "))
    age = int(input("Age: "))

    patient = [[
        pregnancies,
        glucose,
        bp,
        skin,
        insulin,
        bmi,
        dpf,
        age
    ]]

    patient = scaler.transform(patient)

    prediction = model.predict(patient)[0]
    probability = model.predict_proba(patient)[0][1]

    print("\n==============================")

    if prediction == 1:
        print("Prediction : DIABETES DETECTED")
    else:
        print("Prediction : LOW RISK")

    print("Risk Probability :", round(probability * 100,2), "%")

    if probability < 0.30:
        level = "LOW"
    elif probability < 0.70:
        level = "MODERATE"
    else:
        level = "HIGH"

    print("Risk Level :", level)

    print("\nRecommendations")

    if glucose > 140:
        print("- Reduce sugar intake")

    if bmi > 25:
        print("- Maintain healthy body weight")

    if bp > 130:
        print("- Monitor blood pressure")

    print("- Exercise 30 minutes daily")
    print("- Drink sufficient water")
    print("- Consult physician if symptoms persist")
    print("- Schedule HbA1c test if high risk")

except Exception as e:
    print("Invalid Input:", e)

# -------------------------------------------------------
# Step 10: Feature Importance
# -------------------------------------------------------
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()

plt.figure(figsize=(8,5))
importance.plot(kind="barh")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

print("\nFeature importance graph saved as feature_importance.png")
