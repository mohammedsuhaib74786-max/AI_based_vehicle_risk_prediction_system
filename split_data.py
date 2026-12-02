
import pandas as pd

# Import the function to split our dataset
from sklearn.model_selection import train_test_split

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

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display the results
print("Training input records:", X_train.shape)
print("Testing input records:", X_test.shape)

print("Training target records:", y_train.shape)
print("Testing target records:", y_test.shape)

print("\nDataset successfully split!")
