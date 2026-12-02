
# Import the required libraries
import pandas as pd
import matplotlib.pyplot as plt

# Load our car dataset
data = pd.read_csv("dataset/vehicle_failure_data.csv")

# Create a histogram for vehicle age
plt.figure(figsize=(8, 5))

plt.hist(
    data["Vehicle_Age"],
    bins=10,
    edgecolor="black"
)

# Add graph title and labels
plt.title("Distribution of Car Ages")
plt.xlabel("Vehicle Age (Years)")
plt.ylabel("Number of Cars")

# Display the graph
plt.show()

# Graph 2: Car Age vs Failure History

import pandas as pd
import matplotlib.pyplot as plt

# Load our dataset
data = pd.read_csv("dataset/vehicle_failure_data.csv")

# Calculate the average failure rate for each car age
failure_rate = data.groupby("Vehicle_Age")["Failure_Within_30_Days"].mean() * 100

# Plot the graph
plt.figure(figsize=(8, 5))
plt.plot(failure_rate.index, failure_rate.values, marker="o")

plt.title("Car Age vs Failure Rate")
plt.xlabel("Vehicle Age (Years)")
plt.ylabel("Failure Rate (%)")
plt.grid(True)

plt.show()


# Graph 3: Mileage vs Failure Rate

# Divide cars into 10 mileage groups
data["Mileage_Group"] = pd.cut(
    data["Total_Mileage"],
    bins=10
)

# Calculate failure percentage in each group
mileage_failure = (
    data.groupby("Mileage_Group", observed=False)["Failure_Within_30_Days"]
    .mean() * 100
)

# Draw the graph
plt.figure(figsize=(10, 5))

plt.bar(
    mileage_failure.index.astype(str),
    mileage_failure.values,
    edgecolor="black"
)

plt.title("Mileage vs Failure Rate")
plt.xlabel("Total Mileage (km)")
plt.ylabel("Failure Rate (%)")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Graph 4: Service History vs Failure Rate

# Divide cars into 8 groups based on service interval
data["Service_Group"] = pd.cut(
    data["Months_Since_Last_Service"],
    bins=8
)

# Calculate failure rate for each group
service_failure = (
    data.groupby("Service_Group", observed=False)["Failure_Within_30_Days"]
    .mean() * 100
)

# Create the graph
plt.figure(figsize=(10, 5))

plt.bar(
    service_failure.index.astype(str),
    service_failure.values,
    edgecolor="black"
)

plt.title("Months Since Last Service vs Failure Rate")
plt.xlabel("Months Since Last Service")
plt.ylabel("Failure Rate (%)")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Graph 5: Engine Temperature vs Failure Rate

# Divide cars into 8 temperature groups
data["Temperature_Group"] = pd.cut(
    data["Engine_Temperature"],
    bins=8
)

# Calculate failure rate for each group
temperature_failure = (
    data.groupby("Temperature_Group", observed=False)["Failure_Within_30_Days"]
    .mean() * 100
)

# Create the graph
plt.figure(figsize=(10, 5))

plt.bar(
    temperature_failure.index.astype(str),
    temperature_failure.values,
    edgecolor="black"
)

plt.title("Engine Temperature vs Failure Rate")
plt.xlabel("Engine Temperature (°C)")
plt.ylabel("Failure Rate (%)")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Graph 6: Battery Voltage vs Failure Rate

# Divide cars into 8 voltage groups
data["Battery_Group"] = pd.cut(
    data["Battery_Voltage"],
    bins=8
)

# Calculate failure rate for each group
battery_failure = (
    data.groupby("Battery_Group", observed=False)["Failure_Within_30_Days"]
    .mean() * 100
)

# Create the graph
plt.figure(figsize=(10, 5))

plt.bar(
    battery_failure.index.astype(str),
    battery_failure.values,
    edgecolor="black"
)

plt.title("Battery Voltage vs Failure Rate")
plt.xlabel("Battery Voltage (V)")
plt.ylabel("Failure Rate (%)")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Graph 6: Battery Voltage vs Failure Rate

# Divide cars into 8 voltage groups
data["Battery_Group"] = pd.cut(
    data["Battery_Voltage"],
    bins=8
)

# Calculate failure rate for each group
battery_failure = (
    data.groupby("Battery_Group", observed=False)["Failure_Within_30_Days"]
    .mean() * 100
)

# Create the graph
plt.figure(figsize=(10, 5))

plt.bar(
    battery_failure.index.astype(str),
    battery_failure.values,
    edgecolor="black"
)

plt.title("Battery Voltage vs Failure Rate")
plt.xlabel("Battery Voltage (V)")
plt.ylabel("Failure Rate (%)")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Graph 8: Previous Repair History vs Failure Rate

# Calculate failure rate for cars with and without previous repairs
repair_failure = (
    data.groupby("Previous_Repair_History")["Failure_Within_30_Days"]
    .mean() * 100
)

# Create the graph
plt.figure(figsize=(8, 5))

plt.bar(
    ["No Previous Repair", "Previous Repair"],
    repair_failure.values,
    edgecolor="black"
)

plt.title("Previous Repair History vs Failure Rate")
plt.xlabel("Previous Repair History")
plt.ylabel("Failure Rate (%)")

plt.grid(axis="y")
plt.tight_layout()
plt.show()

# Graph 8: Previous Repair History vs Failure Rate

# Calculate failure rate for cars with and without previous repairs
repair_failure = (
    data.groupby("Previous_Repair_History")["Failure_Within_30_Days"]
    .mean() * 100
)

# Create the graph
plt.figure(figsize=(8, 5))

plt.bar(
    ["No Previous Repair", "Previous Repair"],
    repair_failure.values,
    edgecolor="black"
)

plt.title("Previous Repair History vs Failure Rate")
plt.xlabel("Previous Repair History")
plt.ylabel("Failure Rate (%)")

plt.grid(axis="y")
plt.tight_layout()
plt.show()
