
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load our dataset
data = pd.read_csv("dataset/vehicle_failure_data.csv")

# Separate input features
X = data[
    [
        "Vehicle_Age",
        "Total_Mileage",
        "Months_Since_Last_Service",
        "Engine_Temperature",
        "Battery_Voltage",
        "Engine_Vibration",
        "Previous_Repair_History"
    ]
]

# Separate target
y = data["Failure_Within_30_Days"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

print("Random Forest Model trained successfully!")

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Predict using testing data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Feature Importance

import matplotlib.pyplot as plt

# Get feature importance values
importance = model.feature_importances_

# Create a DataFrame
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Sort from highest to lowest importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Display feature importance
print("\nFeature Importance:")
print(feature_importance)

# Create graph
plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Vehicle Factors")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()
# Save the trained model

import joblib

joblib.dump(model, "models/random_forest_model.pkl")

print("\nModel saved successfully!")