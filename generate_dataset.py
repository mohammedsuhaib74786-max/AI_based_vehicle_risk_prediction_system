print("RUNNING GENERATE_DATASET.PY")
import pandas as pd
import numpy as np

# Step 1: Set a fixed random seed
np.random.seed(42)

# Step 2: Generate 2000 car records
number_of_cars = 2000

# Step 3: Generate car age
vehicle_age = np.round(
    np.random.uniform(0.5, 15, number_of_cars), 1
)

# Step 4: Generate total mileage
mileage = (
    vehicle_age * 12000
    * np.random.uniform(0.65, 1.35, number_of_cars)
)

mileage = np.clip(mileage, 1000, 250000).astype(int)

# Step 5: Generate months since last service
months_since_service = np.random.randint(
    0, 19, number_of_cars
)

# Step 6: Generate engine temperature
engine_temperature = np.random.normal(
    85 + vehicle_age * 0.4 + months_since_service * 0.35,
    7,
    number_of_cars
)

engine_temperature = np.clip(engine_temperature, 65, 120)
engine_temperature = np.round(engine_temperature, 1)

# Step 7: Generate battery voltage
battery_voltage = np.random.normal(
    12.7 - vehicle_age * 0.025,
    0.25,
    number_of_cars
)

battery_voltage = np.clip(battery_voltage, 10.5, 13.2)
battery_voltage = np.round(battery_voltage, 2)

# Step 8: Generate engine vibration
engine_vibration = np.random.normal(
    0.8 + vehicle_age * 0.04 + mileage / 100000 * 0.3,
    0.3,
    number_of_cars
)

engine_vibration = np.clip(engine_vibration, 0.1, 4.0)
engine_vibration = np.round(engine_vibration, 2)

# Step 9: Generate previous repair history
repair_probability = (
    0.10 + vehicle_age * 0.025 + mileage / 250000 * 0.20
)

repair_probability = np.clip(repair_probability, 0.05, 0.80)

previous_repair_history = np.random.binomial(
    1, repair_probability
)

# Step 10: Calculate simulated failure risk

risk_score = -3.5

# Vehicle age contribution
risk_score += np.where(vehicle_age >= 10, 0.8,
              np.where(vehicle_age >= 5, 0.4, 0))

# Mileage contribution
risk_score += np.where(mileage >= 150000, 1.0,
              np.where(mileage >= 100000, 0.5, 0))

# Service history contribution
risk_score += np.where(months_since_service >= 12, 1.0,
              np.where(months_since_service >= 6, 0.4, 0))

# Engine temperature contribution
risk_score += np.where(engine_temperature >= 105, 1.2,
              np.where(engine_temperature >= 100, 0.6, 0))

# Battery voltage contribution
risk_score += np.where(battery_voltage < 11.8, 1.0,
              np.where(battery_voltage < 12.2, 0.5, 0))

# Engine vibration contribution
risk_score += np.where(engine_vibration >= 2.5, 1.0,
              np.where(engine_vibration >= 1.8, 0.5, 0))

# Previous repair history
risk_score += previous_repair_history * 0.5

# Combined risk: high mileage and overdue service
risk_score += np.where(
    (mileage >= 150000) & (months_since_service >= 12),
    0.7,
    0
)

# Combined risk: high temperature and high vibration
risk_score += np.where(
    (engine_temperature >= 100) & (engine_vibration >= 2.5),
    0.5,
    0
)

# Convert risk score into failure probability
failure_probability = 1 / (1 + np.exp(-risk_score))

# Step 11: Generate failure labels
failure_within_30_days = np.random.binomial(
    1, failure_probability
)

# Step 12: Create the dataset
data = pd.DataFrame({
    "Vehicle_Age": vehicle_age,
    "Total_Mileage": mileage,
    "Months_Since_Last_Service": months_since_service,
    "Engine_Temperature": engine_temperature,
    "Battery_Voltage": battery_voltage,
    "Engine_Vibration": engine_vibration,
    "Previous_Repair_History": previous_repair_history,
    "Failure_Within_30_Days": failure_within_30_days
})

# Step 13: Save the dataset
data.to_csv(
    "dataset/vehicle_failure_data.csv",
    index=False
)

# Step 14: Display the results
print("Car dataset created successfully!")

print("\nFirst 5 car records:")
print(data.head())

print("\nDataset size:")
print(data.shape)

print("\nFailure distribution:")
print(data["Failure_Within_30_Days"].value_counts()) 