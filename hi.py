from sklearn.datasets import fetch_california_housing

import pandas as pd
import matplotlib
print(matplotlib.get_backend())
import matplotlib.pyplot as plt
housing = fetch_california_housing()
print("Printing the Descriptions of dataset")
print(housing.DESCR)
print("Printing the shape of data")
print(housing.data.shape)
print("Printing the shape of target data")
print(housing.target.shape)
print("Printing the feature names")
print(housing.feature_names)
print("Printing the target names")
print(housing.target_names)

df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['MedHouseVal'] = housing.target 
print("\nShape of Data:")
print(df.shape)

print("\nFirst 10 Rows:")
print(df.head(10))
print("\nFirst 10 Rows:")
print(df.head(10))

print("\nLast 10 Rows:")
print(df.tail(10))

print("\nColumns:")
print(df.columns)

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# 3. Scatter Plot (Rooms vs Price)
# -----------------------------
plt.figure()
plt.scatter(df['AveRooms'], df['MedHouseVal'])
plt.xlabel("Average Rooms")
plt.ylabel("House Value")
plt.title("Rooms vs House Value")
plt.show()