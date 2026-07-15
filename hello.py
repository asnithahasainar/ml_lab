# Experiment 1: Linear Regression on California Housing Dataset

# Step 1: Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Load Dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

# Step 3: Select Feature (AveRooms) and Target (MedHouseVal)
X = df[['AveRooms']]
y = df['MedHouseVal']

# Step 4: Create Linear Regression Model
model = LinearRegression()

# Step 5: Train the Model
model.fit(X, y)

# Step 6: Predict House Prices
y_pred = model.predict(X)

# Step 7: Evaluate Model
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)

# Step 8: Visualize Results
plt.figure(figsize=(8,5))
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("Average Number of Rooms")
plt.ylabel("Median House Value")
plt.title("Linear Regression - California Housing Dataset")
plt.legend()
plt.show()