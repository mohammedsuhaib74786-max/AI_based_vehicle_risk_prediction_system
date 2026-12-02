
import pandas as pd

# Read our generated CSV dataset
data = pd.read_csv("dataset/vehicle_failure_data.csv")

# Display the first 10 records
print("FIRST 10 CAR RECORDS")
print(data.head(10))

# Display the number of rows and columns
print("\nDATASET SHAPE")
print(data.shape)

# Display column names and data types
print("\nDATASET INFORMATION")
data.info()

# Check for missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Display statistical information
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# Display failure distribution
print("\nFAILURE DISTRIBUTION")
print(data["Failure_Within_30_Days"].value_counts())
